from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import re
import secrets
import sqlite3
from urllib.parse import urlsplit
import threading
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
from time import monotonic_ns
from core.common.diagnostic_log import log_timing
from types import MappingProxyType
from typing import (
    Any,
    AsyncContextManager,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Mapping,
    Protocol,
    Sequence,
    cast,
)
from uuid import uuid4

from agent.plugin_composition import (
    Context,
    Effect,
    FiberState,
    ServiceKey,
)
from plugins.models.contract import (
    EmbeddingResult,
    LLMResponse,
    ModelRequest,
)
from plugins.models.contract import (
    BoundModelDescriptor,
    ChatModelSelection,
    MODEL_NEED_LABELS,
    ModelChoice,
    ModelUse,
    ConnectionDescriptor,
    CredentialHandle,
    DiscoveredModel,
    DriverChatModel,
    DriverConnection,
    DriverConnectionDescriptor,
    DriverEmbeddingModel,
    EmbeddingSpaceDescriptor,
    ModelAvailability,
    ModelCatalogSnapshot,
    ModelDescriptor,
    DriverQuota,
    QuotaReading,
)
from plugins.models.contract import (
    EMBEDDINGS,
    BoundEmbeddingModel,
    DriverUnavailableError,
    ModelError,
    RevisionConflictError,
    ModelUnavailableError,
    ModelTimeoutError,
    GenerationTimeoutError,
    SavedEmbedding,
)
from plugins.models.contract import (
    CHAT_MODELS,
    MODEL_CATALOG,
    MODEL_DRIVERS,
    BoundChatModel,
    ModelDriverDefinition,
    ModelExecution,
)
from plugins.ledger.contract import Bindings
from plugins.models.contract import (
    ModelContinuation,
    ModelUsage,
    ToolCall,
)
from plugins.models.contract import RetryWaitInterrupted
from plugins.models.contract import EmptyResponseError, InputReductionRequired, ModelAttemptStatus
from agent.plugin_composition.tasks import register_task_bound_context
from core.common.file_io import run_file_io

from .settings import (
    MODEL_SETTINGS,
    AddConnection,
    AddModel,
    CancelConnectionAuth,
    CreateConnectionWithModel,
    DisableConnection,
    EnableConnection,
    FinishConnectionAuth,
    ModelChange,
    SetDefaultModel,
    RemoveModel,
    SetCatalogMode,
    SettingsReceipt,
    StartConnectionAuth,
    SyncModels,
    UpdateConnection,
    UpdateModel,
    VerifyModel,
)
from .composition import measure
from .quota import ConnectionQuota, QuotaCache
from .store import (
    ModelsStore,
    StoredConnection,
    StoredModel,
    StoredSnapshot,
    _request_digest,
    adoptable_chat_model,
)

logger = logging.getLogger(__name__)
_PROCESS_INSTANCE = secrets.token_hex(8)
_LOCAL_ROOT = secrets.token_hex(8)
# 本进程存活的 attempt 登记先于 started 记录返回，Task 退出时注销；
# 同 key 的 started 记录只有不属于任何活 attempt 才算孤儿。
_LIVE_CALLS: set[str] = set()
_RUN_ADMISSION = threading.Lock()
_AUTH_ATTEMPT_TTL_SECONDS = 15 * 60
_SETTINGS_MAX_MODEL_PROBES = 16
_SETTINGS_MODEL_PROBE_SECONDS = 60
_SETTINGS_MODEL_PROBE_CONCURRENCY = 4
_DEFAULT_ROLE = "default"
# 主模型的调用出处名；插件经 use() 取的模型记为各自的 use_id。
_MAIN_ROLE = "chat"


class _CapabilityCatalog(Protocol):
    async def enrich(
        self,
        discovered: tuple[DiscoveredModel, ...],
        *,
        provider_id: str,
        endpoint: str = "",
    ) -> tuple[DiscoveredModel, ...]: ...


def _decode_response(payload: object) -> LLMResponse:
    """从调用账重建可重放响应；损坏的持久正文在边界明确失败。"""
    if not isinstance(payload, Mapping):
        raise ValueError("Model 响应记录损坏")
    data = cast(Mapping[str, Any], payload)
    continuation = data.get("continuation")
    if continuation is not None and not isinstance(continuation, Mapping):
        raise ValueError("Model continuation 记录损坏")
    calls = data.get("tool_calls") or ()
    if not isinstance(calls, Sequence) or isinstance(calls, str):
        raise ValueError("Model tool_calls 记录损坏")
    return LLMResponse(
        cast(str | None, data.get("content")),
        tool_calls=[
            ToolCall(
                cast(str, item["id"]), cast(str, item["name"]),
                cast(Mapping[str, Any] | str, item["arguments"]),
            )
            for item in cast(Sequence[Mapping[str, Any]], calls)
        ],
        thinking=cast(str | None, data.get("thinking")),
        finish_reason=cast(str | None, data.get("finish_reason")),
        provider_metadata=data.get("provider_metadata"),
        continuation=(
            None
            if continuation is None
            else ModelContinuation(
                cast(str, continuation["binding_id"]),
                cast(Mapping[str, Any], continuation["payload"]),
            )
        ),
    )


class _BoundChat:
    def __init__(
        self,
        descriptor: BoundModelDescriptor,
        driver: DriverChatModel,
        store: ModelsStore,
        *,
        root_instance: str = _LOCAL_ROOT,
        max_attempts: int | None = 1,
        generation_timeout: float = 3600.0,
    ) -> None:
        self._descriptor = descriptor
        self._driver = driver
        self._store = store
        self._root_instance = root_instance
        self._max_attempts = None if max_attempts is None else max(1, max_attempts)
        self._generation_timeout = generation_timeout
        self._request_encodings: dict[int, tuple[object, bytes]] = {}
        self._compositions: set[asyncio.Task[None]] = set()

    @property
    def descriptor(self) -> BoundModelDescriptor:
        return self._descriptor

    async def complete(self, request: ModelRequest) -> LLMResponse:
        """先登记真实调用，再计时并按实际响应结算。"""
        continuation = request.continuation
        if (
            continuation is not None
            and continuation.binding_id != self._descriptor.binding_id
        ):
            raise ModelUnavailableError("continuation 不属于当前 model binding").exception()
        digest = _request_digest(request, self._request_encodings)
        if request.request_key is None:
            # 无 key 调用是独立效果身份：单次尝试记账，不共享回执也不占用重试预算。
            return self._composed(request, await self._attempts(
                request, f"anonymous:{secrets.token_hex(8)}", digest, budget=1
            ))
        request_key = request.request_key
        # 同一 Store 合并活等待者；不同 Store 仍由共同账本的事务核对准入。
        live_runs = cast(
            "dict[tuple[str, str], tuple[asyncio.Future[LLMResponse], str]]",
            self._store.live_runs,
        )
        run_key = (request_key, self._descriptor.binding_id)
        owner = False
        shared: asyncio.Future[LLMResponse]
        with _RUN_ADMISSION:
            entry = live_runs.get(run_key)
            if entry is not None and not entry[0].done():
                if entry[1] != digest:
                    raise ValueError("同一模型请求 key 的请求内容不一致")
                shared = entry[0]
            else:
                # attempt owner 内联执行 provider 调用，取消如实送达当前 await；
                # 并发同 key 等待者只分享同一个记账结果，不杀死真实 attempt。
                shared = asyncio.get_running_loop().create_future()
                shared.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                live_runs[run_key] = (shared, digest)
                owner = True
        if not owner:
            return await asyncio.shield(shared)
        try:
            result = await self._attempts(request, request_key, digest)
        except BaseException as error:
            if not shared.done():
                shared.set_exception(error)
            raise
        else:
            if not shared.done():
                shared.set_result(result)
            return self._composed(request, result)
        finally:
            live_runs.pop(run_key, None)

    # 构成只供用量面板回看：估算与落盘放到后台，不占模型输出到工具执行之间的关键路径。
    def _composed(self, request: ModelRequest, response: LLMResponse) -> LLMResponse:
        log, call_id = self._store.composition, response.call_record_id
        if log is None or call_id is None:
            return response
        task = asyncio.create_task(run_file_io(lambda: log.put(call_id, measure(request))))
        self._compositions.add(task)
        task.add_done_callback(self._composition_done)
        return response

    # 写失败只少一轮构成，记日志即可；取消发生在进程退出时。
    def _composition_done(self, task: asyncio.Task[None]) -> None:
        self._compositions.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if isinstance(error, (sqlite3.Error, OSError, ValueError, TypeError)):
            logger.warning("context composition record failed", exc_info=error)
        elif error is not None:
            logger.error("context composition record crashed", exc_info=error)

    def key_recovery(self, request_key: str) -> str:
        """同 key 最近耐久记录的恢复裁决，Models 独占分类、调用方只消费决定：

        - "open"：无终结结算（无记录、成功、在途或仍有耐久退避额度）；
        - "rejected"：provider 明确容量拒绝（ContextLengthError），可证明
          该请求未被处理——本代可续跑有界缩减，真实 resume 也可开新准备；
        - "answered"：其他可证明失败——provider 明确应答或请求可证明
          未发出，真实 resume 后允许新准备如实付费；
        - "uncertain"：没有恢复安排的取消、旧孤儿与未知名目——远端效果
          不可证；自动重入不重发，显式 resume 或新 Input 可授权新模型准备。

        可恢复的模型故障由 next_attempt_at 继续原请求；终结 key 不因重启重获预算。
        send_evidence 是发送边界的正面证据：provider 明确 HTTP 拒绝应答
        记 "rejected"，连接未建立/发送前校验失败记 "unsent"；缺失（含
        旧记录）一律按远端效果不确定处理——异常名与"未见 delta"都不能
        充当未处理证明。"""
        records = self._store.calls_for_key(request_key)
        if not records:
            return "open"
        last = records[-1]
        if last["state"] != "error":
            return "open"
        if (last.get("next_attempt_at") is not None
                and (self._max_attempts is None or len(records) < self._max_attempts)):
            return "open"
        evidence = last.get("send_evidence")
        failure = last.get("failure")
        if evidence == "rejected":
            # provider 明确拒绝应答是可证明失败；容量拒绝额外保留有界缩减。
            return "rejected" if str(failure).split(":", 1)[0] == "ContextLengthError" else "answered"
        if evidence == "unsent":
            # 连接未建立/发送前校验失败：可证明请求从未到达 provider。
            return "answered"
        return "uncertain"

    async def _scan(
        self, request_key: str, digest: str, *, budget: int | None,
    ) -> tuple[LLMResponse | None, tuple[Mapping[str, Any], ...]]:
        """同 key 账目核对：成功重放；孤儿结算；存活或身份不明的 attempt 阻断。"""
        records = await run_file_io(partial(self._store.calls_for_key, request_key))
        settled = False
        for record in records:
            if record["request_digest"] != digest:
                raise ValueError("同一模型请求 key 的请求内容不一致")
            binding = record["binding"]
            if not isinstance(binding, Mapping) or (
                binding.get("binding_id") != self._descriptor.binding_id
            ):
                raise ValueError("同一模型请求 key 的 binding 不一致")
            if record["state"] == "success" and record.get("response") is not None:
                replayed = replace(
                    _decode_response(record["response"]),
                    call_record_id=cast(str, record["id"]),
                    usage=None if record.get("usage") is None else ModelUsage(**record["usage"]),
                )
                return replayed, records
            if record["state"] != "started":
                continue
            call_id = cast(str, record["id"])
            if call_id in _LIVE_CALLS:
                raise ModelUnavailableError("同一请求的活 attempt 正在结算，请稍后显式重试").exception()
            if not self._owner_dead(record):
                raise ModelUnavailableError("无法确认先前调用的执行 owner 已死亡，结果不确定").exception()
            # 确认旧 owner 已退出后，只恢复模型生成；本地工具尚未由该响应提交。
            await self._finish_call(partial(self._store.finish_call,
                call_id, usage=None,
                failure="orphaned: 原模型生成 owner 已退出，响应及 usage 未知",
                next_attempt_at=(time.time() if budget is None or len(records) < budget else None),
            ))
            settled = True
        if settled:
            records = await run_file_io(partial(self._store.calls_for_key, request_key))
        return None, records

    def _owner_dead(self, record: Mapping[str, Any]) -> bool:
        """owner 身份为 epoch:进程:Root:attempt；只凭真实死亡证据结算。

        更早 host_epoch 的 owner 在本 store 持有独占宿主锁时可证明死亡；
        同纪元内只有本进程签发且 attempt 无活登记者仍属不明，异构或
        其他进程 token 一律不当作死亡证据。
        """
        owner = record.get("owner_id")
        if not isinstance(owner, str):
            return False
        parts = owner.split(":")
        if len(parts) != 4:
            return False
        try:
            record_epoch = int(parts[0])
        except ValueError:
            return False
        host_epoch = self._store.host_epoch
        if host_epoch is not None and record_epoch < host_epoch:
            # 独占宿主锁成立时，旧纪元的写方已经退出，started 永不再结算。
            return self._store.holds_host_lock
        return False

    async def _finish_call(
        self, finish: Callable[[], None],
        cancelled: asyncio.CancelledError | None = None,
    ) -> None:
        """保留真实终态；重复取消不能放弃仍在排队的结算回执。"""
        # 1. 结算独立等待磁盘名额；当前 caller 的 scope 保留到它实际结束。
        settlement = asyncio.create_task(run_file_io(finish))
        while not settlement.done():
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError as error:
                cancelled = error
            except Exception:
                break
        # 2. 取消和真实写入失败均向上报告，不能把未结算事实当作成功。
        try:
            settlement.result()
        except Exception as error:
            if cancelled is not None:
                raise BaseExceptionGroup("模型调用取消且回执结算失败", [cancelled, error]) from None
            raise
        if cancelled is not None:
            raise cancelled

    async def _attempts(
        self, request: ModelRequest, request_key: str, digest: str, *,
        budget: int | None = None,
    ) -> LLMResponse:
        """Models 独占重试预算：一次 complete 内按预算恢复（默认最多 11 次）；每个真实
        attempt 先记账再结算，失败写耐久 next_attempt_at，重试前重新核对准入与孤儿。"""
        budget = self._max_attempts if budget is None else max(1, budget)
        if request.max_attempts is not None:
            budget = request.max_attempts if budget is None else min(budget, request.max_attempts)
        while True:
            # 1. 读取原请求回执和退避；成功只回放，终态不重新领取额度。
            replayed, records = await self._scan(request_key, digest, budget=budget)
            if replayed is not None:
                return replayed
            # 预算是耐久事实：连续 complete、关闭重开、进程重启都不刷新；
            # 同 key 读取原退避和尝试序号；显式上限耗尽后不另领额度。
            if budget is not None and len(records) >= budget:
                raise ModelUnavailableError(f"模型调用重试预算耗尽。上次失败：{records[-1]['failure']}").exception()
            last = records[-1] if records else None
            if (
                last is not None
                and last["state"] == "error"
                and last.get("next_attempt_at") is None
            ):
                # 不可重试/取消的失败是终结裁决：取消只证明本地等待被取消，
                # 不能证明 provider 未接收或未计费；同 key 重调不得再发送，
                # 恢复只能由调用方以新请求身份（新业务边界）显式进入。
                raise ModelUnavailableError(
                    f"该请求已终结失败，同一请求不会自动重发。上次失败：{last['failure']}"
                ).exception()
            limit = "" if budget is None else f"/{budget}"
            # 调用方续接同一步时预算只是剩余额度，序号不是本步的总次数。
            attempts_note = "" if request.max_attempts is None else "（本步剩余额度，此前的尝试另计）"
            next_at = None if last is None else last.get("next_attempt_at")
            # 已有失败时，退避与随后整次尝试都携带可见进度，直到这次尝试结束。
            attempt_status = _attempt_status(records, budget)
            if isinstance(next_at, (int, float)) and not isinstance(next_at, bool):
                delay = float(next_at) - time.time()
                if request.max_retry_wait is not None and delay > request.max_retry_wait:
                    raise ModelUnavailableError(
                        f"剩余重试等待 {math.ceil(delay)} 秒超过本请求的 {request.max_retry_wait:g} 秒上限；已停止，请稍后重新发起任务。"
                    ).exception()
                if delay > 0:
                    if request.on_delta is not None and attempt_status is not None and last is not None:
                        # 首行是状态标题，其后是原始失败原因；前端按行分开排版。
                        await request.on_delta({"retry_status": (
                            f"模型暂时不可用，约 {math.ceil(delay)} 秒后进行第 {len(records) + 1}{limit} 次尝试{attempts_note}\n"
                            f"{last['failure']}"
                        ), "attempt_status": replace(attempt_status, next_attempt_at=float(next_at)).encode()})
                    # 等待可取消；已结算的失败与允许时间保留，恢复按剩余额度继续。
                    log_timing("model.retry.wait", request_id=request_key, counts={"attempt": len(records) + 1})
                    await _wait_retry(delay, request.retry_wake, None if budget is None else budget - len(records))
            # 2. 先原子登记新的物理尝试，再调用单次 driver。
            owner_id = (
                f"{self._store.host_epoch or 0}:{_PROCESS_INSTANCE}"
                f":{self._root_instance}:{secrets.token_hex(8)}"
            )
            store, descriptor = self._store, self._descriptor
            call_id: str | None = None

            def start_call() -> None:
                nonlocal call_id
                call_id = store.resume_call(
                    descriptor, digest, request_key=request_key,
                    owner_id=owner_id, max_attempts=budget,
                )

            try:
                await run_file_io(start_call)
            except asyncio.CancelledError as cancelled:
                # 线程已排空；已提交的 ID 必须结算，provider 此时尚未调用。
                if call_id is not None:
                    await self._finish_call(partial(
                        self._store.finish_call, call_id, usage=None,
                        failure="CancelledError", send_evidence="unsent",
                    ), cancelled)
                raise
            except (RuntimeError, TimeoutError) as _model_error:
                if not (ModelError.matches(_model_error, ModelUnavailableError)):
                    raise
                replayed, _ = await self._scan(request_key, digest, budget=budget)
                if replayed is not None:
                    return replayed
                raise
            assert call_id is not None
            log_timing("model.attempt.recorded", operation_id=call_id, request_id=request_key, counts={"attempt": len(records) + 1})
            started_call_id = call_id
            _LIVE_CALLS.add(call_id)
            started: int | None = None
            first_token = False
            first_token_ms: float | None = None
            response: LLMResponse | None = None
            callback_failed = False
            content_parts: list[str] = []
            thinking_parts: list[str] = []

            async def publish(value: dict[str, str]) -> None:
                nonlocal callback_failed
                if request.on_delta is not None:
                    try:
                        await request.on_delta(value)
                    except BaseException:
                        callback_failed = True
                        raise

            async def delta(value: dict[str, str]) -> None:
                nonlocal first_token, first_token_ms
                assert started is not None
                if value.get("content_delta"):
                    content_parts.append(value["content_delta"])
                if value.get("thinking_delta"):
                    thinking_parts.append(value["thinking_delta"])
                if not first_token and (
                    value.get("content_delta") or value.get("thinking_delta")
                ):
                    # 首字耗时随结算同事务落盘，不再单独提交一次。
                    first_token_ms = (monotonic_ns() - started) / 1_000_000
                    first_token = True
                    log_timing("model.first_delta", operation_id=started_call_id, request_id=request_key)
                    # 首字耗时随首段增量一起推给预览：与稍后落盘的统计同源，界面不必等结算或轮询。
                    value = {**value, "first_token_ms": f"{first_token_ms:.1f}"}
                await publish(value)

            try:
                try:
                    # driver 恒单次尝试：accounted 调用统一置 key，重试预算只由 Models 持有。
                    driver_request = replace(
                        request, on_delta=delta,
                        request_key=request_key,
                    )
                    if request.on_delta is not None:
                        await publish({"call_record_id": call_id, "retry_status": "", "attempt_status": (
                            "" if attempt_status is None else attempt_status.encode()
                        )})
                    started = monotonic_ns()
                    log_timing("model.driver.begin", operation_id=call_id, request_id=request_key)
                    deadline = asyncio.timeout(self._generation_timeout)
                    try:
                        async with deadline:
                            response = await self._driver.complete(driver_request)
                    except TimeoutError:
                        if not deadline.expired():
                            raise
                    if deadline.expired():
                        response = LLMResponse(
                            "".join(content_parts) or None,
                            thinking="".join(thinking_parts) or None,
                            finish_reason="timeout",
                        )
                        raise GenerationTimeoutError(
                            f"本次模型生成已达到 {self._generation_timeout:g} 秒总期限，已停止且不会自动重试；"
                            "已接收的部分输出保存在调用记录中，未执行其中的工具。请调整模型或任务后重新发起。"
                        ).exception()
                    log_timing("model.driver.end", operation_id=call_id, request_id=request_key)
                    # 空生成没有可交付输出；使用同一请求恢复，不能把它提交为 quiet。
                    if (response.finish_reason not in {"length", "malformed_function_call"}
                            and not (response.content and response.content.strip())
                            and not response.tool_calls):
                        raise EmptyResponseError("模型没有产生正文或工具调用，正在重新生成").exception()
                except BaseException as failure:
                    log_timing("model.driver.failed", operation_id=call_id, request_id=request_key)
                    # 3. 失败先结算发送事实、usage 和下次允许时间，再决定是否继续。
                    # 模型生成与本地工具效果分开：暂时故障允许重发生成，
                    # 保留真实发送证据和未知 usage，不声称第一次请求没有计费。
                    original_failure = failure
                    # Count settled consecutive empties, including a reopened key.
                    if request.reduce_on_empty and ModelError.matches(failure, EmptyResponseError):
                        empty_count = 1
                        for record in reversed(records):
                            if not str(record.get("failure", "")).startswith("EmptyResponseError:"):
                                break
                            empty_count += 1
                        remaining = None if budget is None else budget - len(records) - 1
                        if empty_count >= 3 and (remaining is None or remaining > 0):
                            failure = InputReductionRequired(
                                "模型连续 3 次返回空响应；先尝试缩减输入，随后只使用本步剩余尝试额度。",
                                remaining_attempts=remaining,
                            ).exception()
                    model_failure = ModelError.read(failure)
                    partial_response = first_token or bool(getattr(failure, "response_delta_seen", False)) or (
                        model_failure is not None and model_failure.response_delta_seen
                    )
                    evidence = None if model_failure is None else model_failure.send_evidence
                    retryable = model_failure is not None and not callback_failed and (
                        model_failure.retryable or model_failure.retry_safe
                    )
                    retry_at = None
                    stop_reason = ""
                    exhausted = False
                    if model_failure is not None and retryable and (budget is None or len(records) + 1 < budget):
                        # Retry-After 优先于本地退避，且随失败记录耐久保存。
                        allowed_at = model_failure.retry_at
                        hint = model_failure.retry_after
                        now = time.time()
                        if allowed_at is not None:
                            candidate = float(allowed_at)
                        elif isinstance(hint, (int, float)) and not isinstance(hint, bool):
                            candidate = now + float(hint)
                        else:
                            candidate = now + _backoff_seconds(len(records) + 1)
                        if request.max_retry_wait is not None and candidate - now > request.max_retry_wait:
                            stop_reason = (
                                f"上游要求等待 {math.ceil(candidate - now)} 秒，超过本请求的 {request.max_retry_wait:g} 秒上限；"
                                "已停止自动重试，请在上游允许后重新发起任务"
                            )
                            failure = ModelError.change(failure, retryable=False, retry_safe=False, retry_at=None, retry_after=None)
                        else:
                            retry_at = candidate
                            stop_reason = "将自动恢复当前模型请求；此前生成的 usage 可能未知"
                    elif retryable:
                        stop_reason = "自动重试次数已用完；已完成的工具结果仍保留"
                        exhausted = budget is not None and budget > 1
                    elif isinstance(model_failure, InputReductionRequired):
                        stop_reason = "已将缩减选择交回调用方；本步未使用的尝试额度仍保留"
                    else:
                        stop_reason = "当前错误无法自动恢复；已完成的工具结果仍保留"
                    if isinstance(failure, asyncio.CancelledError) and (
                        budget is None or len(records) + 1 < budget
                    ):
                        # 取消结束当前 Task；下一次仍须由来源授权，才能恢复原模型步。
                        retry_at = time.time()
                    if model_failure is not None:
                        # 预算用完时先说结论和下一步，最后一次失败原因放在后面。
                        failure = ModelError.change(failure, response_delta_seen=partial_response, message=(
                            f"上游连续失败 {len(records) + 1} 次，已停止重试；已完成的工具结果仍保留，"
                            f"可以发「继续」重试。\n最后一次失败：模型 {descriptor.model} 调用失败：{failure}"
                        ) if exhausted else (
                            f"模型 {descriptor.model} 调用失败：{failure}\n"
                            f"已尝试 {len(records) + 1}{limit} 次{attempts_note}。{stop_reason}"
                        ))
                    try:
                        await self._finish_call(partial(self._store.finish_call,
                            call_id, usage=None if response is None else response.usage, failure=(
                                f"{type(model_failure).__name__}: {failure}"
                                if model_failure is not None else type(failure).__name__
                            ),
                            duration_ms=None if started is None else (monotonic_ns() - started) / 1_000_000,
                            next_attempt_at=retry_at,
                            partial_response=partial_response,
                            response=response if ModelError.matches(failure, GenerationTimeoutError) else None,
                            send_evidence=evidence,
                            first_token_ms=first_token_ms,
                        ), failure if isinstance(failure, asyncio.CancelledError) else None)
                    except asyncio.CancelledError:
                        # 回执已落盘，原错误在调用账本里；调用方已被取消，只传播取消。
                        # 包成异常组会绕过各 owner 的 except Exception 和取消结算。
                        if not isinstance(failure, asyncio.CancelledError):
                            logger.info("模型请求失败后调用方被取消: %s", failure)
                        raise
                    except BaseExceptionGroup as record_failure:
                        if isinstance(failure, asyncio.CancelledError):
                            raise
                        # 回执没写成：真实 provider 错误不能被取消或回执拒写覆盖。
                        raise BaseExceptionGroup(
                            f"模型请求失败且回执结算被取消。原请求错误：{failure}", [failure, record_failure]
                        ) from None
                    except Exception as record_failure:
                        if model_failure is not None:
                            failure = ModelError.change(failure, message=(
                                f"{failure}\n调用回执保存失败（{type(record_failure).__name__}），"
                                "自动重试已停止。请检查服务日志。"
                            ))
                        raise failure from record_failure
                    if retry_at is None:
                        if failure is original_failure:
                            raise
                        raise failure from original_failure
                    continue
                assert response is not None
                await self._finish_call(partial(self._store.finish_call,
                    call_id, usage=response.usage, failure=None,
                    duration_ms=(monotonic_ns() - started) / 1_000_000,
                    response=response,
                    first_token_ms=first_token_ms,
                    estimated_input_tokens=max(1, self.estimate_context_tokens(
                        request.messages, request.tools,
                    )) if not request.system_prompt else None,
                ))
                log_timing("model.response.committed", operation_id=call_id, request_id=request_key)
                response = replace(response, call_record_id=call_id)
                return response
            finally:
                _LIVE_CALLS.discard(call_id)

    def estimate_context_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> int:
        return self._driver.estimate_context_tokens(messages, tools)

    def estimate_appended_message_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> int:
        return self._driver.estimate_appended_message_tokens(messages)

    @property
    def max_tool_schemas(self) -> int | None:
        return self._driver.max_tool_schemas


class _BoundEmbedding:
    def __init__(
        self,
        descriptor: EmbeddingSpaceDescriptor,
        driver: DriverEmbeddingModel,
    ) -> None:
        self._descriptor = descriptor
        self._driver = driver

    @property
    def descriptor(self) -> EmbeddingSpaceDescriptor:
        return self._descriptor

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        result = await self._driver.embed(texts)
        if any(len(vector) != self._descriptor.dimensions for vector in result.vectors):
            actual = sorted({len(vector) for vector in result.vectors})
            raise ModelUnavailableError(f"服务返回向量维度 {actual}，已保存空间需要 {self._descriptor.dimensions}。请重新试算并添加正确的向量模型；已有记忆不会被修改。").exception()
        return result


@dataclass
class _DriverRegistration:
    """Keep one provider Context, definition, and lifecycle identity together."""

    context: Context
    definition: ModelDriverDefinition
    registration_id: str


@dataclass(frozen=True, slots=True)
class _SelectedDriver:
    connection_id: str
    registration: _DriverRegistration


@dataclass
class _AuthAttempt:
    connection_id: str
    registration: _DriverRegistration
    state: Mapping[str, Any] | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cancelled: bool = False
    expiry_task: asyncio.Task[None] | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _SelectedChat:
    role: str
    model_id: str
    effort: str | None


@dataclass(slots=True)
class _ConnectionHolder:
    driver: DriverConnection | None = None


async def _close_connection(holder: _ConnectionHolder) -> None:
    """Close one driver connection inside its owning Fiber Effect."""

    driver = holder.driver
    if driver is not None and driver.close is not None:
        await driver.close()


class _DriverScope:
    """Hold selected driver scopes and pre-registered connection Effects."""

    def __init__(
        self,
        selected: tuple[_SelectedDriver, ...],
    ) -> None:
        self.selected = {
            item.connection_id: item for item in selected
        }
        self.opened: dict[str, DriverConnection] = {}
        self._holders = {
            connection_id: _ConnectionHolder()
            for connection_id in self.selected
        }
        self._effects: list[Effect] = []
        self._runtime_scopes: list[AsyncContextManager[None]] = []

    async def enter(self) -> None:
        """Acquire every selected owner before any driver I/O can suspend."""

        try:
            contexts: list[Context] = []
            for item in self.selected.values():
                context = item.registration.context
                if not any(existing is context for existing in contexts):
                    contexts.append(context)
            for context in contexts:
                scope = context.runtime_scope()
                await scope.__aenter__()
                self._runtime_scopes.append(scope)
            for connection_id, item in self.selected.items():
                holder = self._holders[connection_id]
                effect = await item.registration.context.effect(
                    lambda holder=holder: lambda: _close_connection(holder),
                    label=f"model-connection:{connection_id}",
                )
                self._effects.append(effect)
        except BaseException as error:
            try:
                await self.close()
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    "model driver scope 准备和清理均失败",
                    [error, cleanup_error],
                ) from None
            raise

    async def close(self) -> None:
        """Close every registered connection and then release driver scopes."""

        errors: list[BaseException] = []
        for effect in reversed(self._effects):
            try:
                await effect.aclose()
            except BaseException as error:
                errors.append(error)
        self._effects.clear()
        for scope in reversed(self._runtime_scopes):
            try:
                await scope.__aexit__(None, None, None)
            except BaseException as error:
                errors.append(error)
        self._runtime_scopes.clear()
        if not errors:
            return
        if len(errors) == 1:
            raise errors[0]
        raise BaseExceptionGroup("model driver scope 清理失败", errors)

    # 执行中途追加一个连接：同样先进入 owner 作用域并登记关闭 Effect，再允许打开。
    async def add(self, item: _SelectedDriver) -> None:
        if item.connection_id in self.selected:
            return
        context = item.registration.context
        if not any(existing.registration.context is context for existing in self.selected.values()):
            scope = context.runtime_scope()
            await scope.__aenter__()
            self._runtime_scopes.append(scope)
        holder = _ConnectionHolder()
        effect = await context.effect(
            lambda holder=holder: lambda: _close_connection(holder),
            label=f"model-connection:{item.connection_id}",
        )
        self._effects.append(effect)
        self.selected[item.connection_id] = item
        self._holders[item.connection_id] = holder

    def holder(self, connection_id: str) -> _ConnectionHolder:
        """Return the pre-registered holder for one selected connection."""

        return self._holders[connection_id]


@asynccontextmanager
async def _driver_scope(
    state: ModelsState,
    connections: Sequence[StoredConnection],
    *,
    selected: tuple[_SelectedDriver, ...] | None = None,
) -> AsyncGenerator[_DriverScope]:
    """Protect selected driver owners and register their connection cleanup first."""

    fixed = (
        state._select_driver_records(connections)
        if selected is None
        else selected
    )
    scope = _DriverScope(fixed)
    await scope.enter()
    try:
        yield scope
    finally:
        await scope.close()


class _Execution:
    def __init__(
        self,
        state: ModelsState,
        plugin_snapshot_id: str,
        snapshot: StoredSnapshot,
        model_id: str | None,
        reasoning_effort: str | None,
        main: BoundChatModel,
        scope: _DriverScope,
    ) -> None:
        self.owner_task = asyncio.current_task()
        self.state = state
        self.plugin_snapshot_id = plugin_snapshot_id
        self.snapshot = snapshot
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self._main = main
        self._scope = scope
        self._uses: dict[tuple[str, str, str | None], BoundChatModel] = {}
        self._lock = asyncio.Lock()

    def chat(self) -> BoundChatModel:
        return self._main

    # 插件按自己的配置取模型：同一冻结目录里解析，按 use_id 记出处，同一选择只绑定一次。
    async def use(self, use: ModelUse, choice: ModelChoice) -> BoundChatModel:
        if self.owner_task is not asyncio.current_task():
            raise RuntimeError("model execution 不能由子 task 继承")
        main = self._main.descriptor
        requested = (
            (main.model_id, main.reasoning_effort)
            if use.check(choice).follow == "session"
            else None if choice.model_id is None else (choice.model_id, choice.reasoning_effort)
        )
        model_id, effort = self.state.pick_chat(self.snapshot, use, requested)
        key = (use.use_id, model_id, effort)
        async with self._lock:
            bound = self._uses.get(key)
            if bound is None:
                bound = await self.state.bind_use(self, model_id, use.use_id, effort, self._scope)
                self._uses[key] = bound
            return bound


_CURRENT_EXECUTION: ContextVar[_Execution | None] = ContextVar(
    "models_current_execution",
    default=None,
)


@dataclass(frozen=True, slots=True)
class _ModelSelection:
    """Frozen request choices; no bound models, connections, or runtime permits."""

    state: ModelsState
    snapshot: StoredSnapshot
    model_id: str | None
    reasoning_effort: str | None


_CURRENT_MODEL_SELECTION: ContextVar[_ModelSelection | None] = ContextVar(
    "models_current_selection", default=None,
)


def _copy_model_selection(selection: _ModelSelection) -> None:
    _ = _CURRENT_MODEL_SELECTION.set(selection)


def _copy_execution_selection(execution: _Execution) -> None:
    """Transfer only choices from the parent task's admitted execution."""
    if execution.owner_task is not asyncio.current_task():
        raise RuntimeError("model execution 不能由子 task 继承")
    _copy_model_selection(_ModelSelection(
        execution.state, execution.snapshot, execution.model_id, execution.reasoning_effort,
    ))


# Joined children keep frozen choices and open their own bindings. Independent
# Tasks clear both values; raw children still cannot use a parent's execution.
register_task_bound_context(_CURRENT_MODEL_SELECTION, copy_to_child=_copy_model_selection)
register_task_bound_context(_CURRENT_EXECUTION, copy_to_child=_copy_execution_selection)


class _DriversView:
    def __init__(self, state: ModelsState) -> None:
        self._state = state

    async def register(
        self,
        ctx: Context,
        definition: ModelDriverDefinition,
    ) -> Effect:
        return await self._state.register_driver(ctx, definition)


class _ChatModelsView:
    def __init__(self, state: ModelsState) -> None:
        self._state = state

    def execution(
        self,
        *,
        model_id: str | None = None,
        reasoning_effort: str | None = None,
    ):
        return self._state.execution(model_id, reasoning_effort)

    def independent_execution(
        self,
        *,
        model_id: str | None = None,
        reasoning_effort: str | None = None,
    ):
        return self._state.independent_execution(model_id, reasoning_effort)

    async def resolve(
        self, use: ModelUse, choice: ModelChoice, session: ChatModelSelection = ChatModelSelection(),
    ) -> ChatModelSelection:
        async with self._state.context.runtime_scope():
            return await self._state.resolve(use, choice, session)


class _EmbeddingsView:
    def __init__(self, state: ModelsState) -> None:
        self._state = state

    def save_binding(self, bindings: Bindings, *, model_id: str | None = None) -> str:
        return self._state.save_embedding_binding(bindings, model_id)

    def describe(self, *, model_id: str | None = None) -> EmbeddingSpaceDescriptor:
        return self._state.describe_embedding(model_id)

    def bind(self, *, model_id: str | None = None):
        return self._state.embedding_scope(model_id)


class _CatalogView:
    def __init__(self, state: ModelsState) -> None:
        self._state = state

    def snapshot(self) -> ModelCatalogSnapshot:
        return self._state.catalog_snapshot()

    def validate_chat_selection(
        self,
        selection: ChatModelSelection,
    ) -> ChatModelSelection:
        return self._state.validate_chat_selection(selection)


class _SettingsView:
    def __init__(self, state: ModelsState) -> None:
        self._state = state

    async def discover(self, connection: AddConnection) -> tuple[DiscoveredModel, ...]:
        return await self._state.discover_models(connection)

    async def discover_saved(self, connection_id: str, expected_revision: int) -> tuple[DiscoveredModel, ...]:
        return await self._state.discover_saved_models(connection_id, expected_revision)

    async def probe_embedding(self, model: str, expected_revision: int, *, connection: AddConnection | None = None, connection_id: str | None = None) -> DiscoveredModel:
        return await self._state.probe_embedding_model(model, expected_revision, connection=connection, connection_id=connection_id)

    async def apply(self, command: ModelChange) -> SettingsReceipt:
        return await self._state.apply_change(command)

    async def quotas(self, *, fresh: bool, connection_id: str | None = None) -> tuple[ConnectionQuota, ...]:
        return await self._state.read_quotas(fresh=fresh, connection_id=connection_id)


class _MemoryCredential:
    def __init__(
        self,
        connection_id: str,
        auth_identity: str,
        payload: Mapping[str, str],
    ) -> None:
        self.connection_id = connection_id
        self.auth_identity = auth_identity
        self._payload = dict(payload)

    async def read(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self._payload))

    async def refresh(self, payload: Mapping[str, str]) -> None:
        self._payload = dict(payload)

    @asynccontextmanager
    async def exclusive(self) -> AsyncIterator[None]:
        yield


class ModelsState:
    """Own one model store and the current driver registrations for this Root."""

    def __init__(
        self,
        store: ModelsStore,
        *,
        context: Context,
        capability_catalog: _CapabilityCatalog | None = None,
    ) -> None:
        self.store = store
        self._instance_id = uuid4().hex
        self.context = context
        self.capability_catalog = capability_catalog
        self._registrations: dict[str, _DriverRegistration] = {}
        self.drivers = _DriversView(self)
        self.chat_models = _ChatModelsView(self)
        self.embeddings = _EmbeddingsView(self)
        self.catalog = _CatalogView(self)
        self.settings = _SettingsView(self)
        self.quotas = QuotaCache(self.read_quota)
        self._auth_attempts: dict[str, _AuthAttempt] = {}
        # Root 实例身份进入每次真实 attempt 的 owner_id，进程重启后不再继承。
        self._root_instance = secrets.token_hex(8)

    async def register_driver(
        self,
        ctx: Context,
        definition: ModelDriverDefinition,
    ) -> Effect:
        """Register one driver as an Effect of its provider Fiber."""

        if (ctx.root_instance_token is not self.context.root_instance_token
                or ctx.require(MODEL_DRIVERS) is not self.drivers):
            raise RuntimeError("model driver 与 MODEL_DRIVERS 不属于同一个 Root")
        if not definition.driver_id.strip() or not definition.contract_version.strip():
            raise ValueError("model driver identity 不能为空")

        def setup():
            if definition.driver_id in self._registrations:
                raise ValueError(f"model driver 重复注册: {definition.driver_id}")
            record = _DriverRegistration(ctx, definition, uuid4().hex)
            self._registrations[definition.driver_id] = record

            async def cleanup() -> None:
                await self._cleanup_registration(record)

            return cleanup

        return await ctx.effect(setup, label=f"model-driver:{definition.driver_id}")

    def _registration_required(self, driver_id: str) -> _DriverRegistration:
        record = self._registrations.get(driver_id)
        if record is None or record.context.fiber.state is not FiberState.ACTIVE:
            raise DriverUnavailableError(f"model driver 不可用: {driver_id}").exception()
        return record

    def _select_driver_records(
        self,
        connections: Sequence[StoredConnection],
    ) -> tuple[_SelectedDriver, ...]:
        """Freeze current registrations before any selected driver can await."""

        selected: list[_SelectedDriver] = []
        seen: set[str] = set()
        for connection in connections:
            if connection.connection_id in seen:
                continue
            seen.add(connection.connection_id)
            selected.append(
                _SelectedDriver(
                    connection_id=connection.connection_id,
                    registration=self._registration_required(connection.driver_id),
                )
            )
        return tuple(selected)

    def _runtime_namespace(self, selected: Sequence[_SelectedDriver]) -> str:
        """Derive a stable identity from this Models instance and selected registrations."""

        identities = sorted(
            {
                (item.registration.definition.driver_id, item.registration.registration_id)
                for item in selected
            }
        )
        payload = "\0".join(
            (self._instance_id, *(f"{driver}\0{registration}" for driver, registration in identities))
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def _cleanup_registration(self, record: _DriverRegistration) -> None:
        """Retire one registration and retry its auth cleanup under its Effect binder."""

        if self._registrations.get(record.definition.driver_id) is record:
            del self._registrations[record.definition.driver_id]
        attempts = [
            (attempt_id, attempt)
            for attempt_id, attempt in tuple(self._auth_attempts.items())
            if attempt.registration is record
        ]
        for _attempt_id, attempt in attempts:
            attempt.cancelled = True
        current = asyncio.current_task()
        for _attempt_id, attempt in attempts:
            task = attempt.expiry_task
            attempt.expiry_task = None
            if task is not None and task is not current:
                task.cancel()
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    pass
        failures: list[BaseException] = []
        for attempt_id, attempt in attempts:
            async with attempt.lock:
                if self._auth_attempts.get(attempt_id) is not attempt:
                    continue
                if attempt.state is None:
                    self._auth_attempts.pop(attempt_id, None)
                    continue
                cancel = record.definition.cancel_auth
                if cancel is None:
                    self._auth_attempts.pop(attempt_id, None)
                    continue
                try:
                    await cancel(attempt.state)
                except BaseException as error:
                    failures.append(error)
                    continue
                self._auth_attempts.pop(attempt_id, None)
        if failures:
            raise BaseExceptionGroup("model auth attempt 清理失败", failures)

    # 全部连接的驱动图标只读一次目录；逐连接读取在几十个连接时会把聊天模型列表拖到数百毫秒。
    async def connection_icons(self) -> dict[str, str | None]:
        snapshot = await run_file_io(self._snapshot_or_empty)
        return {connection_id: await self._connection_icon(connection)
                for connection_id, connection in snapshot.connections.items()}

    # 驱动为连接声明的图标；驱动缺席、未声明、出错或内容不像 SVG 时没有图标。
    async def _connection_icon(self, connection: StoredConnection) -> str | None:
        record = self._registrations.get(connection.driver_id)
        if record is None or record.definition.icon is None:
            return None
        try:
            async with record.context.runtime_scope():
                icon = record.definition.icon(_driver_connection_descriptor(connection))
        except Exception:
            logger.exception("model driver icon failed: %s", connection.driver_id)
            return None
        if not isinstance(icon, str) or not icon.lstrip().startswith("<svg") or len(icon.encode()) > 16 * 1024:
            return None
        return icon

    def catalog_snapshot(self) -> ModelCatalogSnapshot:
        self._check_snapshot_service(MODEL_CATALOG, self.catalog)
        return self._catalog_snapshot(self._snapshot_or_empty())

    async def read_catalog(self) -> ModelCatalogSnapshot:
        """Read storage in a worker, then project live driver state on the loop."""
        self._check_snapshot_service(MODEL_CATALOG, self.catalog)
        snapshot = await run_file_io(self._snapshot_or_empty)
        return self._catalog_snapshot(snapshot)

    def _catalog_snapshot(self, snapshot: StoredSnapshot) -> ModelCatalogSnapshot:
        """Project a saved catalog with the current driver availability."""
        connections = tuple(
            ConnectionDescriptor(
                connection_id=item.connection_id,
                name=item.name,
                driver_id=item.driver_id,
                auth_identity=item.auth_identity,
                availability=self._availability(item),
                endpoint_host=urlsplit(item.endpoint).hostname or "",
                catalog_mode=item.catalog_mode,
                endpoint=item.endpoint,
            )
            for item in snapshot.connections.values()
        )
        models = tuple(
            self._model_descriptor(snapshot, item) for item in snapshot.models.values()
        )
        return ModelCatalogSnapshot(
            revision=snapshot.revision,
            connections=connections,
            models=models,
            role_bindings=dict(snapshot.role_bindings),
            default_embedding_model_id=snapshot.default_embedding_model_id,
        )

    def validate_chat_selection(
        self,
        selection: ChatModelSelection,
    ) -> ChatModelSelection:
        self._check_snapshot_service(CHAT_MODELS, self.chat_models)
        snapshot = self._snapshot_required() if selection.model_id is not None else None
        return self._validate_chat_selection(selection, snapshot)

    async def read_chat_selection(self, selection: ChatModelSelection) -> ChatModelSelection:
        """Validate a chat preference after its storage read has drained."""
        self._check_snapshot_service(CHAT_MODELS, self.chat_models)
        snapshot = await run_file_io(self._snapshot_required) if selection.model_id is not None else None
        return self._validate_chat_selection(selection, snapshot)

    def _validate_chat_selection(
        self, selection: ChatModelSelection, snapshot: StoredSnapshot | None,
    ) -> ChatModelSelection:
        """Check the saved model and live driver without doing storage work."""
        if selection.reasoning_effort and selection.model_id is None:
            raise ValueError("推理强度必须绑定显式模型")
        if selection.model_id is None:
            return ChatModelSelection()
        assert snapshot is not None
        model = snapshot.models.get(selection.model_id)
        if model is None:
            # 已移除的会话偏好跟随 default，旧型号的推理强度不能带到替代模型。
            return ChatModelSelection(snapshot.role_bindings.get(_DEFAULT_ROLE), None)
        if model.kind != 'chat' or not model.enabled:
            raise ModelUnavailableError(f"聊天模型不可用: {selection.model_id}").exception()
        connection = snapshot.connections[model.connection_id]
        if self._availability(connection) != 'available':
            raise ModelUnavailableError(f"聊天模型连接不可用: {selection.model_id}").exception()
        efforts = model.capabilities.supported_reasoning_efforts
        if (
            selection.reasoning_effort
            and efforts
            and selection.reasoning_effort not in efforts
        ):
            raise ValueError(f"模型不支持推理强度: {selection.reasoning_effort}")
        return selection

    def _select_main(
        self,
        snapshot: StoredSnapshot,
        explicit_model_id: str | None,
        reasoning_effort: str | None,
    ) -> _SelectedChat:
        """Freeze the execution's main model before any driver connection can await."""

        if explicit_model_id is not None:
            return _SelectedChat(_MAIN_ROLE, explicit_model_id, reasoning_effort)
        model_id, effort = self._default_chat(snapshot)
        return _SelectedChat(_MAIN_ROLE, model_id, effort)

    def _default_chat(self, snapshot: StoredSnapshot) -> tuple[str, str | None]:
        model_id = snapshot.role_bindings.get(_DEFAULT_ROLE)
        if model_id is None:
            raise ModelUnavailableError("尚未配置 default 聊天模型").exception()
        return model_id, (snapshot.role_reasoning_efforts.get(_DEFAULT_ROLE)
                          or snapshot.models[model_id].default_reasoning_effort)

    # 插件选择落到冻结目录：请求的模型可用且满足能力门槛时用它，否则回到默认模型；默认也不满足则明确失败。
    def pick_chat(
        self, snapshot: StoredSnapshot, use: ModelUse, requested: tuple[str, str | None] | None,
    ) -> tuple[str, str | None]:
        if requested is not None:
            model = snapshot.models.get(requested[0])
            connection = None if model is None else snapshot.connections.get(model.connection_id)
            if (model is not None and connection is not None and model.kind == 'chat' and model.enabled
                    and self._availability(connection) == 'available' and use.accepts(model.capabilities)):
                effort = requested[1]
                if effort is None or effort not in model.capabilities.supported_reasoning_efforts:
                    effort = model.default_reasoning_effort
                return model.model_id, effort
            logger.warning("模型用途 %s 请求的 %s 不可用，改用默认模型", use.use_id, requested[0])
        model_id, effort = self._default_chat(snapshot)
        if not use.accepts(snapshot.models[model_id].capabilities):
            raise ModelUnavailableError(
                f"默认模型不满足「{use.label}」的要求（需要{'、'.join(MODEL_NEED_LABELS[need] for need in sorted(use.needs))}），"
                "请在该插件设置里指定模型"
            ).exception()
        return model_id, effort

    # 执行中途绑定另一个模型：连接按需追加进本次执行的驱动作用域，随执行一起关闭。
    async def bind_use(
        self, execution: _Execution, model_id: str, role: str, effort: str | None, scope: _DriverScope,
    ) -> BoundChatModel:
        connection = execution.snapshot.connections[execution.snapshot.models[model_id].connection_id]
        (selected,) = self._select_driver_records((connection,))
        await scope.add(selected)
        return await self._bind_chat(
            self._runtime_namespace((selected,)), execution.snapshot, model_id, role, effort, scope,
        )

    # 交给另一回合的选择：跟随对话用调用方读到的会话选择；回到默认时给空选择，让那一回合自己冻结默认模型。
    async def resolve(
        self, use: ModelUse, choice: ModelChoice, session: ChatModelSelection,
    ) -> ChatModelSelection:
        if use.check(choice).follow == "session":
            requested = None if session.model_id is None else (session.model_id, session.reasoning_effort)
        else:
            requested = None if choice.model_id is None else (choice.model_id, choice.reasoning_effort)
        if requested is None and not use.needs:
            return ChatModelSelection()
        snapshot = await run_file_io(self._snapshot_required)
        model_id, effort = self.pick_chat(snapshot, use, requested)
        if choice.follow == "session" and model_id == session.model_id:
            return session
        if (model_id, effort) == self._default_chat(snapshot):
            return ChatModelSelection()
        return ChatModelSelection(model_id, effort)

    @asynccontextmanager
    async def execution(
        self,
        model_id: str | None,
        reasoning_effort: str | None,
    ) -> AsyncIterator[ModelExecution]:
        inherited = _CURRENT_EXECUTION.get()
        if inherited is not None and inherited.owner_task is not asyncio.current_task():
            raise RuntimeError("model execution 不能由子 task 继承")
        async with self.context.runtime_scope():
            self._check_snapshot_service(CHAT_MODELS, self.chat_models)
            existing = inherited
            if existing is not None:
                if existing.state is not self:
                    raise RuntimeError("同一执行不能绑定两个 models Service")
                if model_id is None and reasoning_effort is None:
                    yield existing
                    return
                if (
                    existing.model_id != model_id
                    or existing.reasoning_effort != reasoning_effort
                ):
                    raise RuntimeError("嵌套 model execution 选择冲突")
                yield existing
                return
            frozen = _CURRENT_MODEL_SELECTION.get()
            if frozen is not None:
                if frozen.state is not self:
                    raise RuntimeError("同一执行不能绑定两个 models Service")
                if (model_id is not None or reasoning_effort is not None) and (
                    model_id != frozen.model_id or reasoning_effort != frozen.reasoning_effort
                ):
                    raise RuntimeError("嵌套 model execution 选择冲突")
                selection = ChatModelSelection(frozen.model_id, frozen.reasoning_effort)
                snapshot = frozen.snapshot
            else:
                selection = self.validate_chat_selection(
                    ChatModelSelection(model_id, reasoning_effort)
                )
                snapshot = self._snapshot_required()
            main = self._select_main(
                snapshot,
                selection.model_id,
                selection.reasoning_effort,
            )
            connection = snapshot.connections[snapshot.models[main.model_id].connection_id]
            selected_drivers = self._select_driver_records((connection,))
            namespace = self._runtime_namespace(selected_drivers)
            async with _driver_scope(
                self, (connection,), selected=selected_drivers
            ) as opened:
                bound = await self._bind_chat(
                    namespace, snapshot, main.model_id, main.role, main.effort, opened,
                )
                execution = _Execution(
                    self, namespace, snapshot, selection.model_id, selection.reasoning_effort, bound, opened,
                )
                token = _CURRENT_EXECUTION.set(execution)
                try:
                    yield execution
                finally:
                    _CURRENT_EXECUTION.reset(token)

    @asynccontextmanager
    async def independent_execution(
        self,
        model_id: str | None,
        reasoning_effort: str | None,
    ) -> AsyncIterator[ModelExecution]:
        """Open an execution without a parent task's inherited binding."""

        inherited = _CURRENT_EXECUTION.get()
        if inherited is not None and inherited.owner_task is asyncio.current_task():
            raise RuntimeError("当前 task 已绑定 model execution")
        token = _CURRENT_EXECUTION.set(None)
        selection_token = _CURRENT_MODEL_SELECTION.set(None)
        try:
            async with self.execution(model_id, reasoning_effort) as execution:
                yield execution
        finally:
            _CURRENT_MODEL_SELECTION.reset(selection_token)
            _CURRENT_EXECUTION.reset(token)

    @asynccontextmanager
    async def embedding_scope(
        self,
        model_id: str | None,
    ) -> AsyncIterator[BoundEmbeddingModel]:
        inherited = _CURRENT_EXECUTION.get()
        if inherited is not None and inherited.owner_task is not asyncio.current_task():
            raise RuntimeError("model execution 不能由子 task 继承")
        async with self.context.runtime_scope():
            self._check_snapshot_service(EMBEDDINGS, self.embeddings)
            existing = inherited
            if existing is not None:
                if existing.state is not self:
                    raise RuntimeError("同一执行不能绑定两个 models Service")
                selected = model_id or existing.snapshot.default_embedding_model_id
                if selected is None:
                    raise ModelUnavailableError("尚未配置默认 embedding 模型").exception()
                snapshot = existing.snapshot
            else:
                frozen = _CURRENT_MODEL_SELECTION.get()
                if frozen is not None and frozen.state is not self:
                    raise RuntimeError("同一执行不能绑定两个 models Service")
                snapshot = self._snapshot_required() if frozen is None else frozen.snapshot
                selected = model_id or snapshot.default_embedding_model_id
                if selected is None:
                    raise ModelUnavailableError("尚未配置默认 embedding 模型").exception()
            connection = self._embedding_connection(snapshot, selected)
            selected_drivers = self._select_driver_records((connection,))
            plugin_snapshot_id = self._runtime_namespace(selected_drivers)
            async with _driver_scope(
                self, (connection,), selected=selected_drivers
            ) as opened:
                bound = await self._bind_embedding(
                    plugin_snapshot_id,
                    snapshot,
                    selected,
                    opened,
                )
                yield bound

    def chat_contributors(self) -> tuple[Context, ...]:
        """只归档可选聊天模型所需的实际 driver，不夹带独立 embedding 或未配置的 driver。"""
        self._check_snapshot_service(CHAT_MODELS, self.chat_models)
        snapshot = self._snapshot_or_empty()
        drivers = {
            snapshot.connections[model.connection_id].driver_id
            for model in snapshot.models.values()
            if model.kind == 'chat'
            and model.enabled
            and snapshot.connections[model.connection_id].enabled
        }
        return tuple(
            record.context
            for driver_id, record in self._registrations.items()
            if driver_id in drivers
            and record.context.fiber.state is FiberState.ACTIVE
        )

    def save_embedding_binding(self, bindings: Bindings, model_id: str | None) -> str:
        """由实际注册表选择 driver owner，调用者不能自己拼归档闭包。"""
        descriptor = self.describe_embedding(model_id)
        saved = SavedEmbedding(model_id=descriptor.model_id, space_identity=descriptor.identity,
                               dimensions=descriptor.dimensions)
        registration = self._registration_required(descriptor.driver_id)
        return bindings.bind(EMBEDDINGS, asdict(saved),
            contributors=(registration.context,))

    def describe_embedding(self, model_id: str | None) -> EmbeddingSpaceDescriptor:
        """描述已配置空间，不读取凭据或执行外部 I/O。"""

        self._check_snapshot_service(EMBEDDINGS, self.embeddings)
        snapshot = self._snapshot_required()
        selected = model_id or snapshot.default_embedding_model_id
        if selected is None:
            raise ModelUnavailableError("尚未配置默认 embedding 模型").exception()
        model = snapshot.models.get(selected)
        if model is None or model.kind != 'embedding' or not model.enabled:
            raise ModelUnavailableError(f"embedding 模型不可用: {selected}").exception()
        connection = snapshot.connections[model.connection_id]
        if not connection.enabled:
            raise ModelUnavailableError(f"模型连接已禁用: {connection.connection_id}").exception()
        registration = self._registration_required(connection.driver_id)
        namespace = self._runtime_namespace(
            (_SelectedDriver(connection.connection_id, registration),)
        )
        return _embedding_descriptor(
            namespace,
            snapshot,
            connection,
            model,
            registration.definition,
        )

    def _embedding_connection(
        self,
        snapshot: StoredSnapshot,
        model_id: str,
    ) -> StoredConnection:
        """Resolve the one embedding connection before entering its owner scope."""

        model = snapshot.models.get(model_id)
        if model is None or model.kind != 'embedding' or not model.enabled:
            raise ModelUnavailableError(f"embedding 模型不可用: {model_id}").exception()
        dimensions = model.capabilities.embedding_dimensions
        if dimensions is None or dimensions <= 0:
            raise ModelUnavailableError(f"embedding 模型缺少 dimensions: {model_id}").exception()
        connection = snapshot.connections[model.connection_id]
        if not connection.enabled:
            raise ModelUnavailableError(f"模型连接已禁用: {connection.connection_id}").exception()
        return connection

    async def _bind_chat(
        self,
        plugin_snapshot_id: str,
        snapshot: StoredSnapshot,
        model_id: str,
        role: str,
        effort: str | None,
        opened: _DriverScope,
    ) -> BoundChatModel:
        model = snapshot.models.get(model_id)
        if model is None or model.kind != 'chat' or not model.enabled:
            raise ModelUnavailableError(f"聊天模型不可用: {model_id}").exception()
        connection = snapshot.connections[model.connection_id]
        definition, driver = await self._open_driver(connection, opened)
        capability_digest = _capability_digest(model)
        descriptor = BoundModelDescriptor(
            binding_id=_binding_id(
                plugin_snapshot_id,
                snapshot.revision,
                definition.contract_version,
                connection,
                model,
                effort,
                capability_digest,
            ),
            plugin_snapshot_id=plugin_snapshot_id,
            model_revision=snapshot.revision,
            model_id=model.model_id,
            connection_id=connection.connection_id,
            driver_id=connection.driver_id,
            driver_contract_version=definition.contract_version,
            auth_identity=connection.auth_identity,
            model=model.model,
            role=role,
            reasoning_effort=effort,
            capabilities=model.capabilities,
            capability_sources=model.capability_sources,
            capability_digest=capability_digest,
        )
        # Models 重试预算集中在连接配置边界解析：显式 max_attempts 优先；
        # 旧 max_retries 迁移为 N+1 次 attempt；非法值 fail-loud，不静默回 1。
        max_attempts = _retry_budget(connection.driver_config)
        return _BoundChat(
            descriptor,
            driver.bind_chat(descriptor, model.driver_config),
            self.store,
            root_instance=self._root_instance,
            max_attempts=max_attempts,
            generation_timeout=_generation_timeout(connection.driver_config),
        )

    async def _bind_embedding(
        self,
        plugin_snapshot_id: str,
        snapshot: StoredSnapshot,
        model_id: str,
        opened: _DriverScope,
    ) -> BoundEmbeddingModel:
        model = snapshot.models.get(model_id)
        if model is None or model.kind != 'embedding' or not model.enabled:
            raise ModelUnavailableError(f"embedding 模型不可用: {model_id}").exception()
        dimensions = model.capabilities.embedding_dimensions
        if dimensions is None or dimensions <= 0:
            raise ModelUnavailableError(f"embedding 模型缺少 dimensions: {model_id}").exception()
        connection = snapshot.connections[model.connection_id]
        definition, driver = await self._open_driver(connection, opened)
        descriptor = _embedding_descriptor(
            plugin_snapshot_id,
            snapshot,
            connection,
            model,
            definition,
        )
        return _BoundEmbedding(
            descriptor,
            driver.bind_embedding(descriptor, model.driver_config),
        )

    async def _open_driver(
        self,
        connection: StoredConnection,
        scope: _DriverScope,
        *,
        credential: Any | None = None,
    ) -> tuple[ModelDriverDefinition, DriverConnection]:
        if not connection.enabled:
            raise ModelUnavailableError(f"模型连接已禁用: {connection.connection_id}").exception()
        selected = scope.selected.get(connection.connection_id)
        if selected is None:
            raise DriverUnavailableError(f"model driver 不可用: {connection.driver_id}").exception()
        if selected.registration.definition.driver_id != connection.driver_id:
            raise DriverUnavailableError(f"model driver 不可用: {connection.driver_id}").exception()
        definition = selected.registration.definition
        driver = scope.opened.get(connection.connection_id)
        if driver is None:
            driver = await definition.open(
                _driver_connection_descriptor(connection),
                credential
                if credential is not None
                else self.store.credential_handle(
                    connection.connection_id, connection.auth_identity
                ),
            )
            scope.holder(connection.connection_id).driver = driver
            scope.opened[connection.connection_id] = driver
        return definition, driver

    async def apply_change(self, command: ModelChange) -> SettingsReceipt:
        """Validate driver I/O under Models ownership before one store CAS."""

        async with self.context.runtime_scope():
            self._check_snapshot_service(MODEL_SETTINGS, self.settings)
            return await self._apply_change(command)

    async def discover_models(
        self,
        connection: AddConnection,
    ) -> tuple[DiscoveredModel, ...]:
        """Discover one unsaved connection without publishing durable state."""

        async with self.context.runtime_scope():
            self._check_snapshot_service(MODEL_SETTINGS, self.settings)
            return await self._discover_new_connection(connection)

    def _check_snapshot_service(
        self,
        key: ServiceKey[Any],
        expected: object,
    ) -> None:
        """Reject a service object that is not provided by this Models Context."""

        if self.context.require(key) is not expected:
            raise RuntimeError("models Service 不属于当前 Context")

    async def _apply_change(self, command: ModelChange) -> SettingsReceipt:
        if isinstance(command, AddConnection):
            await self._probe_new_connection(command)
            revision = self.store.add_connection(command, await self._initial_models(command))
        elif isinstance(command, CreateConnectionWithModel):
            self._check_initial_model_identity(command)
            await self._check_new_connection_model(command)
            revision = self.store.create_connection_with_model(command)
        elif isinstance(command, UpdateConnection):
            await self._probe_updated_connection(command)
            snapshot = self._snapshot_required()
            candidates = sorted(
                model.model_id for model in snapshot.models.values()
                if model.model_id not in command.remove_model_ids and model.kind == "chat"
                and model.enabled and self._availability(snapshot.connections[model.connection_id]) == "available"
            )
            revision = self.store.update_connection(command, fallback_model_id=next(iter(candidates), None))
        elif isinstance(command, DisableConnection):
            revision = self.store.disable_connection(command)
        elif isinstance(command, EnableConnection):
            revision = self.store.enable_connection(command)
        elif isinstance(command, AddModel):
            await self._check_model(command)
            revision = self.store.add_model(command)
        elif isinstance(command, VerifyModel):
            snapshot = self._snapshot_required()
            model = snapshot.models.get(command.model_id)
            if model is None or not model.enabled:
                raise ModelUnavailableError("模型不存在或已停用。").exception()
            await self._check_model(AddModel(
                expected_revision=command.expected_revision, model_id=model.model_id,
                connection_id=model.connection_id, kind=model.kind, model=model.model,
                default_reasoning_effort=model.default_reasoning_effort,
                capabilities=model.capabilities, capability_sources=model.capability_sources,
                driver_config=model.driver_config,
            ))
            if self._snapshot_required().revision != command.expected_revision:
                raise RevisionConflictError("配置已改变，请重新验证当前模型。").exception()
            return SettingsReceipt(revision=command.expected_revision, status="verified")
        elif isinstance(command, RemoveModel):
            snapshot = self._snapshot_required()
            candidates = sorted(
                model.model_id for model in snapshot.models.values()
                if model.model_id != command.model_id and model.kind == 'chat'
                and model.enabled and self._availability(snapshot.connections[model.connection_id])
                == 'available'
            )
            revision = self.store.remove_model(
                command, fallback_model_id=next(iter(candidates), None),
            )
        elif isinstance(command, UpdateModel):
            snapshot = self._snapshot_required()
            model = snapshot.models.get(command.model_id)
            if model is None:
                raise ModelUnavailableError(f"模型不存在: {command.model_id}").exception()
            if model.kind != 'chat':
                raise ModelUnavailableError("向量模型的参数由试算维度决定，不支持手动编辑。").exception()
            revision = self.store.update_model(command)
        elif isinstance(command, SetDefaultModel):
            if command.verify_embedding:
                if command.role is not None:
                    raise ValueError("向量重验只能用于默认向量模型。")
                snapshot = self._snapshot_required()
                model = snapshot.models.get(command.model_id)
                if model is None or not model.enabled or model.kind != 'embedding':
                    raise ModelUnavailableError("请选择已启用的向量模型。").exception()
                await self._check_model(AddModel(
                    expected_revision=command.expected_revision, model_id=model.model_id,
                    connection_id=model.connection_id, kind=model.kind, model=model.model,
                    capabilities=model.capabilities, capability_sources=model.capability_sources,
                    driver_config=model.driver_config,
                ))
            revision = self.store.set_default(command)
        elif isinstance(command, SyncModels):
            revision = await self._sync_models(command)
        elif isinstance(command, SetCatalogMode):
            adopted = await self._discover_saved(command.connection_id) if command.mode == "all" else ()
            revision = self.store.set_catalog_mode(
                command.expected_revision, command.connection_id, command.mode, adopted,
            )
        elif isinstance(command, StartConnectionAuth):
            return await self._start_auth(command)
        elif isinstance(command, FinishConnectionAuth):
            return await self._finish_auth(command)
        elif isinstance(command, CancelConnectionAuth):
            return await self._cancel_auth(command)
        else:
            raise TypeError(f"不支持的 ModelChange: {type(command).__name__}")
        return SettingsReceipt(revision=revision, status="committed")

    async def _sync_models(self, command: SyncModels) -> int:
        """Discover outside SQLite, then publish one catalog revision with CAS."""

        discovered = await self._discover_saved(command.connection_id)
        return self.store.sync_models(
            command.expected_revision,
            command.connection_id,
            discovered,
        )

    # 用保存的凭据读取并补全目录；不写库。
    async def _discover_saved(self, connection_id: str) -> tuple[DiscoveredModel, ...]:
        snapshot = self._snapshot_required()
        connection = snapshot.connections.get(connection_id)
        if connection is None or not connection.enabled:
            raise ModelUnavailableError(f"模型连接不可用: {connection_id}").exception()
        registration = self._registration_required(connection.driver_id)
        definition = registration.definition
        if definition.discover is None:
            raise ValueError(f"driver 不支持模型发现: {connection.driver_id}")
        async with registration.context.runtime_scope():
            discovered = await definition.discover(
                _driver_connection_descriptor(connection),
                self.store.credential_handle(
                    connection.connection_id,
                    connection.auth_identity,
                ),
            )
        if self.capability_catalog is not None:
            discovered = await self.capability_catalog.enrich(
                discovered,
                provider_id=_capability_provider_id(
                    connection.driver_config,
                    connection.driver_id,
                ),
                endpoint=connection.endpoint,
            )
        return discovered

    async def probe_embedding_model(
        self, model: str, expected_revision: int, *,
        connection: AddConnection | None = None, connection_id: str | None = None,
    ) -> DiscoveredModel:
        """在 Models 的短期作用域试算；结果不写入凭据、空间或默认设置。"""
        async with self.context.runtime_scope():
            self._check_snapshot_service(MODEL_SETTINGS, self.settings)
            # 1. 使用当前保存的凭据或明确的新连接草稿，禁止两者混用。
            if (connection is None) == (connection_id is None):
                raise ValueError("请选择已有连接或新连接草稿，两者不能同时使用。")
            snapshot = self._snapshot_or_empty()
            if snapshot.revision != expected_revision:
                raise RevisionConflictError("配置已改变，请重新试算。").exception()
            if connection is not None:
                descriptor = DriverConnectionDescriptor(
                    connection_id=connection.connection_id, name=connection.name,
                    driver_id=connection.driver_id, endpoint=connection.endpoint,
                    auth_identity=connection.auth_identity, config=_driver_config(connection.driver_config),
                )
                credential = _MemoryCredential(connection.connection_id, connection.auth_identity, connection.credential)
            else:
                saved = snapshot.connections.get(connection_id or "")
                if saved is None or not saved.enabled:
                    raise ModelUnavailableError("连接不存在或已停用。").exception()
                descriptor = _driver_connection_descriptor(saved)
                credential = self.store.credential_handle(saved.connection_id, saved.auth_identity)
            # 2. 驱动只拥有外部协议与实际维度；Models 仍拥有提交。
            registration = self._registration_required(descriptor.driver_id)
            probe = registration.definition.probe_embedding
            if probe is None:
                raise ModelUnavailableError("此连接不支持自动试算维度，请选择支持向量试算的服务。").exception()
            async with registration.context.runtime_scope():
                result = await probe(descriptor, credential, model)
                _check_embedding_probe_result(result, model)
            if self._snapshot_or_empty().revision != expected_revision:
                raise RevisionConflictError("配置已改变，请重新试算。").exception()
            return result

    async def discover_saved_models(self, connection_id: str, expected_revision: int) -> tuple[DiscoveredModel, ...]:
        """用 owner 保存的凭证读取候选，不发布或修改现有模型。"""
        snapshot = self._snapshot_required()
        if snapshot.revision != expected_revision:
            raise RevisionConflictError("配置已改变，请重新读取目录。").exception()
        connection = snapshot.connections.get(connection_id)
        if connection is None or not connection.enabled:
            raise ModelUnavailableError("连接不存在或已停用。").exception()
        registration = self._registration_required(connection.driver_id)
        discover = registration.definition.discover
        if discover is None:
            raise ModelUnavailableError("该连接不支持读取模型目录。").exception()
        async with registration.context.runtime_scope():
            models = await discover(_driver_connection_descriptor(connection),
                self.store.credential_handle(connection_id, connection.auth_identity))
        if self.capability_catalog is not None:
            models = await self.capability_catalog.enrich(models,
                provider_id=_capability_provider_id(connection.driver_config, connection.driver_id),
                endpoint=connection.endpoint)
        if self._snapshot_required().revision != expected_revision:
            raise RevisionConflictError("配置已改变，请重新读取目录。").exception()
        return models

    # 只读启用中、驱动声明了额度读取的连接；停用或删除的连接一并清出缓存。
    async def read_quotas(self, *, fresh: bool, connection_id: str | None) -> tuple[ConnectionQuota, ...]:
        snapshot = self._snapshot_required()
        readable = [
            connection.connection_id for connection in snapshot.connections.values()
            if connection.enabled and self._quota_reader(connection.driver_id) is not None
        ]
        self.quotas.forget(readable)
        if connection_id is not None:
            readable = [item for item in readable if item == connection_id]
        return tuple(item for item in await self.quotas.read(readable, fresh=fresh) if item.shown)

    async def read_quota(self, connection_id: str) -> QuotaReading | None:
        connection = self._snapshot_required().connections.get(connection_id)
        if connection is None or not connection.enabled:
            raise ModelUnavailableError("连接不存在或已停用。").exception()
        registration = self._registration_required(connection.driver_id)
        read = registration.definition.read_quota
        if read is None:
            raise ModelUnavailableError("该连接不提供额度。").exception()
        async with registration.context.runtime_scope():
            return await read(_driver_connection_descriptor(connection),
                self.store.credential_handle(connection_id, connection.auth_identity))

    def _quota_reader(self, driver_id: str) -> DriverQuota | None:
        record = self._registrations.get(driver_id)
        if record is None or record.context.fiber.state is not FiberState.ACTIVE:
            return None
        return record.definition.read_quota

    async def _discover_new_connection(
        self,
        connection: AddConnection,
    ) -> tuple[DiscoveredModel, ...]:
        """Read and enrich a provider catalog using an in-memory credential."""

        registration = self._registration_required(connection.driver_id)
        definition = registration.definition
        if definition.discover is None:
            raise ValueError(f"driver 不支持模型发现: {connection.driver_id}")
        descriptor = DriverConnectionDescriptor(
            connection_id=connection.connection_id,
            name=connection.name,
            driver_id=connection.driver_id,
            endpoint=connection.endpoint,
            auth_identity=connection.auth_identity,
            config=_driver_config(connection.driver_config),
        )
        credential = _MemoryCredential(
            connection.connection_id,
            connection.auth_identity,
            connection.credential,
        )
        async with registration.context.runtime_scope():
            discovered = await definition.discover(descriptor, credential)
        if self.capability_catalog is not None:
            discovered = await self.capability_catalog.enrich(
                discovered,
                provider_id=_capability_provider_id(
                    connection.driver_config,
                    connection.driver_id,
                ),
                endpoint=connection.endpoint,
            )
        return discovered

    # 新连接要带上的模型：all 收目录里全部对话模型，picked 只收用户在目录里勾的。
    async def _initial_models(self, command: AddConnection) -> tuple[DiscoveredModel, ...]:
        # 1. 没要求模型时不读目录，保持原来的只建连接。
        if command.catalog_mode == "picked" and not command.adopt_models:
            return ()
        discovered = await self._discover_new_connection(command)
        # 2. 与写入时同一条规则过滤，过滤后为空就不建连接。
        chat = tuple(item for item in discovered if adoptable_chat_model(item))
        if command.catalog_mode == "all":
            if not chat:
                raise ModelUnavailableError("服务商的模型列表里没有可用的对话模型。").exception()
            return chat
        # 3. 勾选的必须都是目录里的对话模型；目录外的型号走手动添加。
        wanted = set(command.adopt_models)
        picked = tuple(item for item in chat if item.model in wanted)
        missing = wanted - {item.model for item in picked}
        if missing:
            raise ModelUnavailableError(f"服务商目录里没有这些对话模型：{', '.join(sorted(missing))}").exception()
        return picked

    async def _probe_new_connection(self, command: AddConnection) -> None:
        connection = StoredConnection(
            connection_id=command.connection_id,
            name=command.name,
            driver_id=command.driver_id,
            endpoint=command.endpoint,
            auth_identity=command.auth_identity,
            driver_config=command.driver_config,
            enabled=True,
        )
        credential = _MemoryCredential(
            command.connection_id, command.auth_identity, command.credential
        )
        selected = self._select_driver_records((connection,))
        async with _driver_scope(self, (connection,), selected=selected) as opened:
            await self._probe_connection(connection, credential, opened)

    async def _probe_updated_connection(self, command: UpdateConnection) -> None:
        snapshot = self._snapshot_required()
        existing = snapshot.connections.get(command.connection_id)
        if existing is None:
            raise ModelUnavailableError(f"模型连接不存在: {command.connection_id}").exception()
        if not existing.enabled:
            raise ModelUnavailableError("连接已停用；请新建连接，历史配置保留。").exception()
        # 取消的型号只属于本连接；验证和提交使用同一份明确的移除清单。
        for model_id in command.remove_model_ids:
            model = snapshot.models.get(model_id)
            if model is None or model.connection_id != command.connection_id:
                raise ValueError(f"待移除模型不属于此连接: {model_id}")
        connection = replace(
            existing,
            name=command.name,
            endpoint=command.endpoint or existing.endpoint,
            auth_identity=command.auth_identity,
            driver_config=(
                command.driver_config
                if command.driver_config is not None
                else existing.driver_config
            ),
        )
        credential = (
            _MemoryCredential(
                connection.connection_id, command.auth_identity, command.credential
            )
            if command.credential is not None
            else self.store.credential_handle(
                connection.connection_id, command.auth_identity
            )
        )
        # 1. 用途证据绑定地址、凭证和协议；仅改名称不启动模型调用。
        changed = (connection.endpoint != existing.endpoint
                   or command.credential is not None
                   or connection.auth_identity != existing.auth_identity
                   or connection.driver_config != existing.driver_config)
        models = tuple(model for model in snapshot.models.values()
                       if changed and model.connection_id == connection.connection_id and model.enabled
                       and model.model_id not in command.remove_model_ids)
        if len(models) > _SETTINGS_MAX_MODEL_PROBES:
            raise ValueError(f"连接有 {len(models)} 个已启用模型，超出一次验证上限 {_SETTINGS_MAX_MODEL_PROBES}。请新建连接选择需要的型号，再显式停用旧连接。")
        selected = self._select_driver_records((connection,))
        async with _driver_scope(self, (connection,), selected=selected) as opened:
            await self._probe_connection(connection, credential, opened)
            if not models:
                return
            # 2. 所有候选调用成功才允许原事务更新；失败不改写旧凭证或用途。
            # 各模型的验证互不依赖，限量并发：总耗时约等于最慢的一个，而不是逐个相加。
            definition, driver = await self._open_driver(connection, opened, credential=credential)
            gate = asyncio.Semaphore(_SETTINGS_MODEL_PROBE_CONCURRENCY)

            async def check(model: StoredModel) -> None:
                async with gate:
                    await self._check_bound_model(snapshot, connection, model, definition, driver, credential)

            try:
                async with asyncio.timeout(_SETTINGS_MODEL_PROBE_SECONDS), asyncio.TaskGroup() as group:
                    for model in models:
                        _ = group.create_task(check(model))
            except TimeoutError as error:
                raise ModelTimeoutError("模型验证超过一分钟；连接未更新，请稍后重试。").exception() from error
            except BaseExceptionGroup as failures:
                # 3. 报第一个失败的模型，其余验证已被取消；错误形状与逐个验证时相同。
                raise failures.exceptions[0] from None

    async def _probe_connection(
        self,
        connection: StoredConnection,
        credential: Any,
        scope: _DriverScope,
    ) -> None:
        """Probe or open one connection using the already selected registration."""

        selected = scope.selected.get(connection.connection_id)
        if selected is None:
            raise DriverUnavailableError(f"model driver 不可用: {connection.driver_id}").exception()
        definition = selected.registration.definition
        descriptor = _driver_connection_descriptor(connection)
        if definition.probe is not None:
            await definition.probe(descriptor, credential)
        else:
            await self._open_driver(connection, scope, credential=credential)

    async def _check_model(self, command: AddModel) -> None:
        snapshot = self._snapshot_required()
        connection = snapshot.connections.get(command.connection_id)
        if connection is None:
            raise ModelUnavailableError(f"模型连接不存在: {command.connection_id}").exception()
        selected = self._select_driver_records((connection,))
        async with _driver_scope(self, (connection,), selected=selected) as opened:
            definition, driver = await self._open_driver(connection, opened)
            await self._check_bound_model(
                snapshot,
                connection,
                StoredModel.from_command(command),
                definition,
                driver,
                self.store.credential_handle(connection.connection_id, connection.auth_identity),
            )

    async def _check_new_connection_model(
        self,
        command: CreateConnectionWithModel,
    ) -> None:
        """Validate the first model against the uncommitted connection draft."""

        connection_change = command.connection
        connection = StoredConnection(
            connection_id=connection_change.connection_id,
            name=connection_change.name,
            driver_id=connection_change.driver_id,
            endpoint=connection_change.endpoint,
            auth_identity=connection_change.auth_identity,
            driver_config=connection_change.driver_config,
            enabled=True,
        )
        credential = _MemoryCredential(
            connection.connection_id,
            connection.auth_identity,
            connection_change.credential,
        )
        selected = self._select_driver_records((connection,))
        async with _driver_scope(self, (connection,), selected=selected) as opened:
            definition = selected[0].registration.definition
            if definition.probe is not None:
                await definition.probe(
                    _driver_connection_descriptor(connection), credential
                )
            definition, driver = await self._open_driver(
                connection, opened, credential=credential
            )
            await self._check_bound_model(
                self._snapshot_or_empty(),
                connection,
                StoredModel.from_command(command.model),
                definition,
                driver,
                credential,
            )

    async def _check_bound_model(
        self,
        snapshot: StoredSnapshot,
        connection: StoredConnection,
        model: StoredModel,
        definition: ModelDriverDefinition,
        driver: DriverConnection,
        driver_credential: CredentialHandle,
    ) -> None:
        """验证所选用途后才允许写入模型与连接。"""

        if model.kind == 'chat':
            descriptor = self._temporary_chat_descriptor(
                snapshot, connection, model, definition
            )
            bound = driver.bind_chat(descriptor, model.driver_config)
            response = await bound.complete(ModelRequest(
                messages=({"role": "user", "content": "Reply OK."},),
                max_output_tokens=256,
                disable_reasoning=True,
            ))
            if not response.content or not response.content.strip():
                raise ModelUnavailableError("对话验证没有返回文字；请选择支持对话的模型。").exception()
        elif model.kind == 'embedding':
            descriptor = self._temporary_embedding_descriptor(
                snapshot, connection, model, definition
            )
            if definition.probe_embedding is not None:
                result = await definition.probe_embedding(_driver_connection_descriptor(connection), driver_credential, model.model)
                _check_embedding_probe_result(result, model.model)
                if result.capabilities.embedding_dimensions != descriptor.dimensions:
                    raise ModelUnavailableError(f"服务实际返回 {result.capabilities.embedding_dimensions} 维，当前选择为 {descriptor.dimensions} 维。请重新试算后保存；已有记忆保持不变。").exception()
                return
            bound = _BoundEmbedding(
                descriptor,
                driver.bind_embedding(descriptor, model.driver_config),
            )
            _ = await bound.embed(("Akashic embedding setup check",))
        else:
            raise ModelUnavailableError("模型用途尚未验证，不能保存。").exception()

    @staticmethod
    def _check_initial_model_identity(command: CreateConnectionWithModel) -> None:
        if command.connection.expected_revision != command.model.expected_revision:
            raise ValueError("connection and initial model revisions differ")
        if command.connection.connection_id != command.model.connection_id:
            raise ValueError("initial model belongs to a different connection")

    async def _start_auth(self, command: StartConnectionAuth) -> SettingsReceipt:
        registration = self._registration_required(command.driver_id)
        definition = registration.definition
        if definition.start_auth is None:
            raise ValueError(f"driver 不支持登录: {command.driver_id}")
        attempt_id = secrets.token_urlsafe(18)
        attempt = _AuthAttempt(
            connection_id=command.connection_id,
            registration=registration,
            state=None,
        )
        self._auth_attempts[attempt_id] = attempt
        try:
            async with attempt.lock:
                async with registration.context.runtime_scope():
                    result = await definition.start_auth(dict(command.input))
                    state, challenge = _auth_state_and_challenge(result)
                    attempt.state = state
                    self._require_live_attempt(attempt_id, attempt)
                    attempt.expiry_task = asyncio.create_task(
                        self._expire_auth_attempt(attempt_id, attempt),
                        name=f"model-auth-expiry:{attempt_id}",
                    )
            return SettingsReceipt(
                revision=self._snapshot_or_empty().revision,
                status="pending",
                attempt_id=attempt_id,
                challenge=cast(Mapping[str, Any] | None, challenge),
            )
        except BaseException:
            if (
                self._auth_attempts.get(attempt_id) is attempt
                and attempt.state is None
            ):
                self._auth_attempts.pop(attempt_id, None)
            raise

    async def _finish_auth(self, command: FinishConnectionAuth) -> SettingsReceipt:
        attempt = self._auth_attempts.get(command.attempt_id)
        if attempt is None:
            raise ValueError(f"auth attempt 不存在: {command.attempt_id}")
        async with attempt.lock:
            self._require_live_attempt(command.attempt_id, attempt)
            registration = attempt.registration
            definition = registration.definition
            if definition.finish_auth is None:
                raise ValueError(f"driver 不支持完成登录: {definition.driver_id}")
            if attempt.state is None:
                raise RuntimeError("driver auth 尚未返回可完成的 state")
            selected = (_SelectedDriver(attempt.connection_id, registration),)
            async with _driver_scope(self, (), selected=selected) as opened:
                result = await definition.finish_auth(attempt.state)
                if str(result.get("status") or "") != "complete":
                    next_state, challenge = _auth_state_and_challenge(result)
                    attempt.state = next_state
                    self._require_live_attempt(command.attempt_id, attempt)
                    return SettingsReceipt(
                        revision=self._snapshot_or_empty().revision,
                        status="pending",
                        attempt_id=command.attempt_id,
                        challenge=cast(Mapping[str, Any] | None, challenge),
                    )
                self._require_live_attempt(command.attempt_id, attempt)
                fields = _auth_connection_fields(result)
                current = self.store.read_snapshot()
                existing = (
                    None
                    if current is None
                    else current.connections.get(attempt.connection_id)
                )
                if existing is not None and existing.driver_id != definition.driver_id:
                    raise ValueError("auth driver 与已有 connection 不一致")
                connection = StoredConnection(
                    connection_id=attempt.connection_id,
                    name=fields["name"],
                    driver_id=definition.driver_id,
                    endpoint=fields["endpoint"],
                    auth_identity=fields["auth_identity"],
                    driver_config=fields["driver_config"],
                    enabled=True,
                )
                credential: Any = _MemoryCredential(
                    connection.connection_id,
                    connection.auth_identity,
                    fields["credential"],
                )
                await self._probe_connection(connection, credential, opened)
                self._require_live_attempt(command.attempt_id, attempt)
            self._require_live_attempt(command.attempt_id, attempt)
            if existing is None:
                change: AddConnection | UpdateConnection = AddConnection(
                    expected_revision=command.expected_revision,
                    connection_id=connection.connection_id,
                    name=connection.name,
                    driver_id=connection.driver_id,
                    endpoint=connection.endpoint,
                    auth_identity=connection.auth_identity,
                    credential=fields["credential"],
                    driver_config=connection.driver_config,
                )
                self._require_live_attempt(command.attempt_id, attempt)
                revision = self.store.add_connection(change)
            else:
                change = UpdateConnection(
                    expected_revision=command.expected_revision,
                    connection_id=connection.connection_id,
                    name=connection.name,
                    endpoint=connection.endpoint,
                    auth_identity=connection.auth_identity,
                    credential=fields["credential"],
                    driver_config=connection.driver_config,
                )
                self._require_live_attempt(command.attempt_id, attempt)
                revision = self.store.update_connection(change)
            self._stop_auth_expiry(attempt)
            self._auth_attempts.pop(command.attempt_id, None)
            return SettingsReceipt(revision=revision, status="committed")

    async def _cancel_auth(self, command: CancelConnectionAuth) -> SettingsReceipt:
        attempt = self._auth_attempts.get(command.attempt_id)
        if attempt is None:
            raise ValueError(f"auth attempt 不存在: {command.attempt_id}")
        attempt.cancelled = True
        async with attempt.lock:
            if self._auth_attempts.get(command.attempt_id) is not attempt:
                return SettingsReceipt(
                    revision=self._snapshot_or_empty().revision,
                    status="cancelled",
                    attempt_id=command.attempt_id,
                )
            if attempt.state is None:
                self._stop_auth_expiry(attempt)
                self._auth_attempts.pop(command.attempt_id, None)
            else:
                registration = attempt.registration
                if self._registrations.get(registration.definition.driver_id) is not registration:
                    raise DriverUnavailableError(
                        f"model driver 不可用: {registration.definition.driver_id}"
                    ).exception()
                if registration.context.fiber.state is not FiberState.ACTIVE:
                    raise DriverUnavailableError(
                        f"model driver 不可用: {registration.definition.driver_id}"
                    ).exception()
                async with registration.context.runtime_scope():
                    cancel = registration.definition.cancel_auth
                    if cancel is not None:
                        await cancel(attempt.state)
                self._stop_auth_expiry(attempt)
                self._auth_attempts.pop(command.attempt_id, None)
        return SettingsReceipt(
            revision=self._snapshot_or_empty().revision,
            status="cancelled",
            attempt_id=command.attempt_id,
        )

    async def _expire_auth_attempt(
        self,
        attempt_id: str,
        attempt: _AuthAttempt,
    ) -> None:
        """Cancel one abandoned provider login after its bounded lifetime."""

        try:
            await asyncio.sleep(_AUTH_ATTEMPT_TTL_SECONDS)
            if self._auth_attempts.get(attempt_id) is not attempt:
                return
            await self._cancel_auth(CancelConnectionAuth(attempt_id))
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("expired model auth attempt cleanup failed: %s", attempt_id)

    @staticmethod
    def _stop_auth_expiry(attempt: _AuthAttempt) -> None:
        task = attempt.expiry_task
        attempt.expiry_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    def _require_live_attempt(
        self,
        attempt_id: str,
        attempt: _AuthAttempt,
    ) -> None:
        if (
            attempt.cancelled
            or self._auth_attempts.get(attempt_id) is not attempt
            or self._registrations.get(attempt.registration.definition.driver_id)
            is not attempt.registration
            or attempt.registration.context.fiber.state is not FiberState.ACTIVE
        ):
            raise ValueError(f"auth attempt 已取消: {attempt_id}")

    def _snapshot_required(self) -> StoredSnapshot:
        snapshot = self.store.read_snapshot()
        if snapshot is None:
            raise ModelUnavailableError("尚未配置任何模型").exception()
        return snapshot

    def _snapshot_or_empty(self) -> StoredSnapshot:
        return self.store.read_snapshot() or StoredSnapshot.empty()

    def _availability(self, connection: StoredConnection) -> ModelAvailability:
        if not connection.enabled:
            return 'disabled'
        record = self._registrations.get(connection.driver_id)
        if record is None or record.context.fiber.state is not FiberState.ACTIVE:
            return 'driver_unavailable'
        return 'available'

    def _model_descriptor(
        self, snapshot: StoredSnapshot, model: StoredModel
    ) -> ModelDescriptor:
        connection = snapshot.connections[model.connection_id]
        availability = self._availability(connection)
        if not model.enabled:
            availability = 'disabled'
        return ModelDescriptor(
            model_id=model.model_id,
            connection_id=model.connection_id,
            kind=model.kind,
            model=model.model,
            default_reasoning_effort=model.default_reasoning_effort,
            capabilities=model.capabilities,
            capability_sources=model.capability_sources,
            availability=availability,
        )

    def _temporary_chat_descriptor(
        self,
        snapshot: StoredSnapshot,
        connection: StoredConnection,
        model: StoredModel,
        definition: ModelDriverDefinition,
    ) -> BoundModelDescriptor:
        digest = _capability_digest(model)
        return BoundModelDescriptor(
            binding_id="settings-probe",
            plugin_snapshot_id="settings-probe",
            model_revision=snapshot.revision,
            model_id=model.model_id,
            connection_id=connection.connection_id,
            driver_id=connection.driver_id,
            driver_contract_version=definition.contract_version,
            auth_identity=connection.auth_identity,
            model=model.model,
            role=_DEFAULT_ROLE,
            reasoning_effort=None,
            capabilities=model.capabilities,
            capability_sources=model.capability_sources,
            capability_digest=digest,
        )

    def _temporary_embedding_descriptor(
        self,
        snapshot: StoredSnapshot,
        connection: StoredConnection,
        model: StoredModel,
        definition: ModelDriverDefinition,
    ) -> EmbeddingSpaceDescriptor:
        return _embedding_descriptor(
            "settings-probe",
            snapshot,
            connection,
            model,
            definition,
        )


def _check_embedding_probe_result(result: DiscoveredModel, requested_model: str) -> None:
    """驱动事实在唯一扩展边界核对，不能把候选用途或其他型号保存成向量。"""
    dimensions = result.capabilities.embedding_dimensions
    if (result.kind != 'embedding' or result.model != requested_model
            or type(dimensions) is not int or dimensions <= 0
            or result.capability_sources.embedding_dimensions != "probe"):
        raise RuntimeError("向量驱动违反试算合同：用途、型号或实测维度无效；配置未保存。")


def _driver_connection_descriptor(
    connection: StoredConnection,
) -> DriverConnectionDescriptor:
    return DriverConnectionDescriptor(
        connection_id=connection.connection_id,
        name=connection.name,
        driver_id=connection.driver_id,
        endpoint=connection.endpoint,
        auth_identity=connection.auth_identity,
        config=_driver_config(connection.driver_config),
    )


# Backoff stays cancellable; a wake ends this key and hands back only its unused attempts.
async def _wait_retry(delay: float, wake: asyncio.Event | None, remaining: int | None) -> None:
    if wake is None:
        await asyncio.sleep(delay)
        return
    try:
        async with asyncio.timeout(delay):
            _ = await wake.wait()
    except TimeoutError:
        return
    raise RetryWaitInterrupted("调用方结束了本次退避等待", remaining_attempts=remaining).exception()


# Models consumes its own deadline before passing provider config to a driver.
def _driver_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    _generation_timeout(config)
    return {key: value for key, value in config.items() if key != "generation_timeout"}


# A finite per-generation deadline is separate from idle time and retry waiting.
def _generation_timeout(config: Mapping[str, Any]) -> float:
    value = config.get("generation_timeout", 3600.0)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("generation_timeout must be a finite positive number of seconds")
    return float(value)


# 未配置时与 Claude Code DEFAULT_MAX_RETRIES 一致：首次加 10 次重试。
_DEFAULT_MAX_RETRIES = 10


def _retry_budget(config: Mapping[str, Any]) -> int:
    """连接配置中的 Models 重试预算：max_attempts 显式优先，旧 max_retries
    迁移为 N+1 次 attempt（N 次重试 = 首次 + N 次重试）；
    都未配置时按 max_retries=10 处理，即最多 11 次；非法值直接报错。"""
    configured = config.get("max_attempts")
    if configured is not None:
        if not isinstance(configured, int) or isinstance(configured, bool) or configured < 1:
            raise ValueError("max_attempts must be a positive integer")
        return configured
    legacy = config.get("max_retries")
    if legacy is None:
        return _DEFAULT_MAX_RETRIES + 1
    if not isinstance(legacy, int) or isinstance(legacy, bool) or legacy < 0:
        raise ValueError("max_retries must be a non-negative integer")
    return legacy + 1


# 对齐 Claude Code getRetryDelay：第 n 次重试等待 min(0.5*2^(n-1), 32) 秒，再加 0-25% 抖动。
def _backoff_seconds(retry: int) -> float:
    base = min(0.5 * 2 ** min(max(retry, 1) - 1, 7), 32.0)
    return base + random.uniform(0.0, 0.25 * base)


# 把耐久失败记录压成一句面向用户的短原因；原文另行折叠展示。
def _short_failure(failure: object) -> str:
    text = str(failure or "")
    kind = text.split(":", 1)[0]
    status = re.search(r"HTTP (\d{3})", text)
    if "ReadTimeout" in text:
        return "读取超时"
    if kind == "ModelTimeoutError":
        return "响应超时"
    if kind == "RateLimitError":
        return "被限流"
    if status is not None:
        return f"上游返回 {status.group(1)}"
    if "ConnectError" in text:
        return "无法连接"
    if kind == "TransportError":
        return "连接中断"
    if kind == "EmptyResponseError":
        return "模型没有输出"
    return "服务重启中断" if text.startswith("orphaned") else "请求失败"


# 首次失败的结算时间（UTC 秒）；账本只有秒级文本，读不到时退回当前时间。
def _failing_since(records: Sequence[Mapping[str, Any]]) -> float:
    stamp = next((record.get("finished_at") for record in records if record.get("state") == "error"), None)
    if isinstance(stamp, str):
        try:
            return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    return time.time()


# 已有失败时构造下一次尝试的可见进度；首次尝试没有可展示的内容。
def _attempt_status(records: Sequence[Mapping[str, Any]], budget: int | None) -> ModelAttemptStatus | None:
    if not records:
        return None
    failure = str(records[-1].get("failure") or "")
    return ModelAttemptStatus(
        attempt=len(records) + 1, limit=budget, failing_since=_failing_since(records),
        last_failure=_short_failure(failure), detail=failure,
    )


def _capability_provider_id(
    config: Mapping[str, Any],
    driver_id: str,
) -> str:
    """Use the optional catalog identity without accepting malformed config."""

    value = config.get("catalog_provider_id")
    if value is None or value == "":
        return driver_id
    if not isinstance(value, str):
        raise ValueError("driver_config.catalog_provider_id 必须是字符串")
    if value != value.strip():
        raise ValueError("driver_config.catalog_provider_id 不能包含首尾空白")
    return value


def _embedding_descriptor(
    plugin_snapshot_id: str,
    snapshot: StoredSnapshot,
    connection: StoredConnection,
    model: StoredModel,
    definition: ModelDriverDefinition,
) -> EmbeddingSpaceDescriptor:
    """为已配置向量空间生成唯一公开身份。"""

    dimensions = model.capabilities.embedding_dimensions
    if dimensions is None or dimensions <= 0:
        raise ModelUnavailableError(f"embedding 模型缺少 dimensions: {model.model_id}").exception()
    return EmbeddingSpaceDescriptor(
        plugin_snapshot_id=plugin_snapshot_id,
        model_revision=snapshot.revision,
        model_id=model.model_id,
        connection_id=connection.connection_id,
        driver_id=connection.driver_id,
        driver_contract_version=definition.contract_version,
        auth_identity=connection.auth_identity,
        connection_fingerprint=_connection_fingerprint(connection),
        model=model.model,
        dimensions=dimensions,
        normalization=model.capabilities.embedding_normalization or "none",
        capability_digest=_capability_digest(model),
    )


def _capability_digest(model: StoredModel) -> str:
    payload = {
        "capabilities": asdict(model.capabilities),
        "sources": asdict(model.capability_sources),
        "driver_config": _plain_json(model.driver_config),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]


def _connection_fingerprint(connection: StoredConnection) -> str:
    payload = {
        "endpoint": connection.endpoint,
        "config": _plain_json(connection.driver_config),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:20]


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _binding_id(
    plugin_snapshot_id: str,
    revision: int,
    contract_version: str,
    connection: StoredConnection,
    model: StoredModel,
    effort: str | None,
    capability_digest: str,
) -> str:
    value = "\0".join(
        (
            plugin_snapshot_id,
            str(revision),
            connection.driver_id,
            contract_version,
            connection.connection_id,
            connection.auth_identity,
            model.model_id,
            effort or "",
            capability_digest,
        )
    )
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def _auth_connection_fields(result: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the provider-neutral fields returned by a completed login."""

    fields: dict[str, Any] = {}
    for name in ("name", "endpoint", "auth_identity"):
        value = result.get(name)
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"driver auth 缺少 {name}")
        fields[name] = value.strip()
    credential = result.get("credential")
    if not isinstance(credential, Mapping) or not credential:
        raise RuntimeError("driver auth 缺少 credential")
    if not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in credential.items()
    ):
        raise RuntimeError("driver auth credential 必须只含 string")
    driver_config = result.get("driver_config", {})
    if not isinstance(driver_config, Mapping):
        raise RuntimeError("driver auth driver_config 必须是 object")
    fields["credential"] = cast(Mapping[str, str], credential)
    fields["driver_config"] = cast(Mapping[str, Any], driver_config)
    return fields


def _auth_state_and_challenge(
    result: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
    state = result.get("state")
    if not isinstance(state, Mapping):
        raise RuntimeError("driver auth 必须返回 private state object")
    challenge = result.get("challenge")
    if challenge is not None and not isinstance(challenge, Mapping):
        raise RuntimeError("driver auth challenge 必须是 object")
    return (
        cast(Mapping[str, Any], _freeze_json(state)),
        (
            None
            if challenge is None
            else cast(Mapping[str, Any], _freeze_json(challenge))
        ),
    )


def _freeze_json(value: Any) -> Any:
    active: set[int] = set()

    def freeze(item: Any) -> Any:
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in active:
                raise ValueError("auth state 不允许循环引用")
            active.add(identity)
            try:
                frozen: dict[str, Any] = {}
                for key, nested in item.items():
                    if not isinstance(key, str):
                        raise TypeError("auth state key 必须是 string")
                    frozen[key] = freeze(nested)
                return MappingProxyType(frozen)
            finally:
                active.remove(identity)
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in active:
                raise ValueError("auth state 不允许循环引用")
            active.add(identity)
            try:
                return tuple(freeze(nested) for nested in item)
            finally:
                active.remove(identity)
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("auth state number 必须是有限值")
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        raise TypeError(f"auth state 不是 JSON value: {type(item).__name__}")

    return freeze(value)
