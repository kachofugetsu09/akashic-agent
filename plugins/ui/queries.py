from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
from collections.abc import Awaitable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, suppress
from contextvars import copy_context
from typing import Any, Literal, cast

from core.error_context import running_turn_id
from agent.plugin_composition import (
    CompositionError,
    Context,
    FiberState,
    RuntimeScope,
)
from plugins.ui.contract import (
    PLUGIN_UI_BASIC_SLOTS,
    PLUGIN_UI_V1_SLOTS,
    UI_SLOTS,
    PluginUiAsset,
    PluginUiBinding,
    PluginUiEmit,
    PluginUiFollowHandler,
    PluginUiPluginUnavailable,
    PluginUiQueryOverloaded,
    PluginUiQueryTimeout,
    PluginUiRpcExecutionError,
    PluginUiRpcInvalidRequest,
    PluginUiStaleRevision,
    UiSlots,
)
from agent.plugin_composition.diagnostics import plugin_entrypoint
from plugins.ui.contract import (
    PluginUiProvider as PluginUiProvider,
)
from core.error_context import current_session_key

PLUGIN_UI_QUERY_TIMEOUT_SECONDS = 20.0
PLUGIN_UI_QUERY_WORKERS = 8
PLUGIN_UI_QUERY_QUEUE_LIMIT = 16
PLUGIN_UI_QUERY_WORKERS_PER_PLUGIN = 4
PLUGIN_UI_QUERY_LIMIT_PER_PLUGIN = 12
PLUGIN_UI_FINAL_FRAME_SECONDS = 2.0
PLUGIN_UI_AVAILABLE_RETRY_MIN_SECONDS = 1.0
PLUGIN_UI_AVAILABLE_RETRY_MAX_SECONDS = 30.0
logger = logging.getLogger(__name__)


class LivePluginUiProvider:
    """在 UI owner 的作用域内投影登记并排空物理查询。"""

    def __init__(self, ctx: Context, slots: UiSlots) -> None:
        if ctx.require(UI_SLOTS) is not slots or slots.root_instance_token is not ctx.root_instance_token:
            raise ValueError("查询目录必须属于当前 UI owner")
        self._ctx = ctx
        self._slots = slots
        self._executor = ThreadPoolExecutor(
            max_workers=PLUGIN_UI_QUERY_WORKERS,
            thread_name_prefix="plugin-ui",
        )
        self._draining_queries: set[asyncio.Task[dict[str, object]]] = set()
        self._admission_lock = asyncio.Lock()
        self._queries_idle = asyncio.Event()
        self._queries_idle.set()
        self._admitted_queries = 0
        self._plugin_queries: dict[str, int] = {}
        self._plugin_workers: dict[str, asyncio.Semaphore] = {}
        self._accepting = True
        self._executor_closed = False
        self._closed = asyncio.Event()

    async def aclose(self) -> None:
        """Close admission, settle physical queries, then shut down workers."""

        async with self._admission_lock:
            self._accepting = False
        # owner 关闭也唤醒跟随方，让它们结束并去借新的 owner。
        self._closed.set()
        cancelled = False
        _result, phase_cancelled = await _finish_work(self._wait_for_queries())
        cancelled |= phase_cancelled
        if not self._executor_closed:
            try:
                _result, phase_cancelled = await _finish_work(
                    asyncio.to_thread(
                        self._executor.shutdown,
                        wait=True,
                        cancel_futures=True,
                    )
                )
            except BaseException as error:
                if cancelled and not (
                    isinstance(error, BaseExceptionGroup)
                    and error.subgroup(asyncio.CancelledError) is not None
                ):
                    raise BaseExceptionGroup(
                        "插件 UI 关闭被取消且 executor shutdown 失败",
                        [asyncio.CancelledError(), error],
                    ) from None
                raise
            cancelled |= phase_cancelled
            self._executor_closed = True
        if cancelled:
            raise asyncio.CancelledError

    async def catalog(self, *, protocol: int = 1) -> dict[str, object]:
        """Read each current ACTIVE registration inside its exact Context scope."""

        if protocol not in (1, 2, 3, 4):
            raise PluginUiRpcInvalidRequest(f"不支持的 Plugin UI 协议版本: {protocol}")
        items: list[dict[str, object]] = []
        ui_context, slots = self._ctx, self._slots
        ui_scope = ui_context.runtime_scope()
        try:
            await ui_scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                raise PluginUiPluginUnavailable("当前 Root 没有 Plugin UI provider") from error
            raise
        try:
            for binding in slots.bindings():
                if self._binding_is_active(binding) and await self._available(binding):
                    entry = self._catalog_item(binding, protocol=protocol)
                    if entry is not None:
                        items.append(entry)
        finally:
            await ui_scope.__aexit__(None, None, None)
        encoded = json.dumps(
            {"protocol": protocol, "items": items},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        return {
            "catalog_revision": hashlib.sha256(encoded).hexdigest(),
            "items": items,
        }

    async def file_asset(
        self,
        plugin_id: str,
        plugin_revision: str,
        bundle_sha256: str,
        rel_path: str,
    ) -> dict[str, object]:
        """Read one frozen file from a plugin UI bundle inside its exact registration scope."""

        binding = await self._select_binding(plugin_id, plugin_revision)
        scope = binding.context.runtime_scope()
        try:
            await scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                raise PluginUiPluginUnavailable(plugin_id) from error
            raise
        try:
            with plugin_entrypoint(
                plugin_id=binding.descriptor.owner,
                generation_id=binding.context.runtime.generation_id,
                fiber=binding.context.fiber.name,
                operation="plugin_ui.available",
            ):
                if not binding.available():
                    raise PluginUiPluginUnavailable(plugin_id)
            if not binding.asset.bundle_sha256 or binding.asset.bundle_sha256 != bundle_sha256:
                raise PluginUiStaleRevision(plugin_id)
            entry = binding.asset.files.get(rel_path)
            if entry is None:
                raise PluginUiPluginUnavailable(f"plugin UI file 不存在: {rel_path}")
            return {
                "plugin_id": plugin_id,
                "plugin_revision": plugin_revision,
                "bundle_sha256": binding.asset.bundle_sha256,
                "rel_path": entry.rel_path,
                "sha256": entry.sha256,
                "media_type": entry.media_type,
                "content": entry.content,
            }
        finally:
            await scope.__aexit__(None, None, None)

    async def asset(
        self,
        plugin_id: str,
        plugin_revision: str,
        kind: str,
        sha256: str,
    ) -> dict[str, object]:
        """Read one fixed asset while holding its target registration scope."""

        binding = await self._select_binding(plugin_id, plugin_revision)
        scope = binding.context.runtime_scope()
        try:
            await scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                raise PluginUiPluginUnavailable(plugin_id) from error
            raise
        try:
            with plugin_entrypoint(
                plugin_id=binding.descriptor.owner,
                generation_id=binding.context.runtime.generation_id,
                fiber=binding.context.fiber.name,
                operation="plugin_ui.available",
            ):
                if not binding.available():
                    raise PluginUiPluginUnavailable(plugin_id)
            content, expected_sha256 = _asset_content(binding.asset, kind)
            if expected_sha256 != sha256:
                raise PluginUiStaleRevision(plugin_id)
            return {
                "plugin_id": plugin_id,
                "plugin_revision": plugin_revision,
                "kind": kind,
                "sha256": expected_sha256,
                "content": content,
            }
        finally:
            await scope.__aexit__(None, None, None)

    async def query(
        self,
        plugin_id: str,
        plugin_revision: str,
        method: str,
        payload: dict[str, object],
        *,
        session_id: str | None,
        turn_id: str | None,
    ) -> dict[str, object]:
        """Admit a fixed target, then drain its physical thread independently."""

        await self._reserve_query_slot(plugin_id)
        captured_scope: RuntimeScope | None = None
        task: asyncio.Task[dict[str, object]] | None = None
        try:
            binding, captured_scope = await self._capture_query_scope(
                plugin_id, plugin_revision,
            )
            coroutine = self._run_query(
                binding,
                method,
                payload,
                captured_scope=captured_scope,
                session_id=session_id,
                turn_id=turn_id,
            )
            task = await self._publish_query(coroutine)
            task.add_done_callback(
                lambda completed: self._query_done(completed, captured_scope, plugin_id)
            )
            try:
                async with asyncio.timeout(PLUGIN_UI_QUERY_TIMEOUT_SECONDS):
                    return await asyncio.shield(task)
            except TimeoutError as error:
                task.cancel()
                raise PluginUiQueryTimeout(
                    f"插件 UI query 超时: {plugin_id}.{method}"
                ) from error
        except BaseException:
            if task is None:
                if captured_scope is not None:
                    captured_scope.discard()
                await self._release_query_slot(plugin_id)
            raise

    async def _wait_for_queries(self) -> None:
        """Wait for reservations and physical child tasks to settle."""

        while True:
            async with self._admission_lock:
                if self._admitted_queries == 0:
                    if self._draining_queries:
                        raise RuntimeError("plugin UI query admission 计数失衡")
                    return
            # The done callback owns the count. Await its signal even when the
            # child is done, so the callback gets a turn before shutdown.
            await self._queries_idle.wait()

    async def _reserve_query_slot(self, plugin_id: str) -> None:
        """Reserve bounded admission before selecting or capturing a target."""

        async with self._admission_lock:
            if not self._accepting:
                raise PluginUiPluginUnavailable("plugin UI provider 已关闭")
            limit = PLUGIN_UI_QUERY_WORKERS + PLUGIN_UI_QUERY_QUEUE_LIMIT
            if self._admitted_queries >= limit:
                raise PluginUiQueryOverloaded("插件 UI query 队列已满")
            count = self._plugin_queries.get(plugin_id, 0)
            if count >= PLUGIN_UI_QUERY_LIMIT_PER_PLUGIN:
                raise PluginUiQueryOverloaded(f"插件 UI query 队列已满: {plugin_id}")
            if count == 0:
                self._plugin_workers[plugin_id] = asyncio.Semaphore(PLUGIN_UI_QUERY_WORKERS_PER_PLUGIN)
            self._plugin_queries[plugin_id] = count + 1
            self._admitted_queries += 1
            self._queries_idle.clear()

    def _settle_query_slot(self, plugin_id: str) -> None:
        """Release admission only after the physical worker and scope settle."""
        count = self._plugin_queries[plugin_id] - 1
        if count:
            self._plugin_queries[plugin_id] = count
        else:
            del self._plugin_queries[plugin_id]
            del self._plugin_workers[plugin_id]
        self._admitted_queries -= 1
        if self._admitted_queries < 0:
            raise RuntimeError("插件 UI query admission 计数失衡")
        if self._admitted_queries == 0:
            self._queries_idle.set()

    async def _release_query_slot(self, plugin_id: str) -> None:
        async with self._admission_lock:
            self._settle_query_slot(plugin_id)

    async def _publish_query(
        self,
        coroutine: Coroutine[Any, Any, dict[str, object]],
    ) -> asyncio.Task[dict[str, object]]:
        """Publish a child only while the provider admission lock is held."""

        async with self._admission_lock:
            if not self._accepting:
                coroutine.close()
                raise PluginUiPluginUnavailable("plugin UI provider 正在关闭")
            try:
                task = asyncio.create_task(coroutine)
            except BaseException:
                coroutine.close()
                raise
            self._draining_queries.add(task)
            return task

    def _query_done(
        self,
        completed: asyncio.Task[dict[str, object]],
        captured_scope: RuntimeScope,
        plugin_id: str,
    ) -> None:
        """Settle one child, including a child cancelled before its first line."""

        self._draining_queries.discard(completed)
        captured_scope.discard()
        self._settle_query_slot(plugin_id)
        if not completed.cancelled():
            _ = completed.exception()

    async def _capture_query_scope(
        self,
        plugin_id: str,
        plugin_revision: str,
    ) -> tuple[PluginUiBinding, RuntimeScope]:
        """Freeze one binding and capture its permit before creating a child."""

        ui_context, slots = self._ctx, self._slots
        ui_scope = ui_context.runtime_scope()
        try:
            await ui_scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                raise PluginUiPluginUnavailable("当前 Root 没有 Plugin UI provider") from error
            raise
        try:
            binding = self._find_binding(slots, plugin_id)
            self._check_revision(binding, plugin_revision)
            target_scope = binding.context.runtime_scope()
            try:
                await target_scope.__aenter__()
            except CompositionError as error:
                if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                    raise PluginUiPluginUnavailable(plugin_id) from error
                raise
            try:
                with plugin_entrypoint(
                    plugin_id=binding.descriptor.owner,
                    generation_id=binding.context.runtime.generation_id,
                    fiber=binding.context.fiber.name,
                    operation="plugin_ui.available",
                ):
                    if not binding.available():
                        raise PluginUiPluginUnavailable(plugin_id)
                    captured = binding.context.capture_runtime_scope()
                return binding, captured
            finally:
                await target_scope.__aexit__(None, None, None)
        finally:
            await ui_scope.__aexit__(None, None, None)

    async def _select_binding(
        self,
        plugin_id: str,
        plugin_revision: str,
    ) -> PluginUiBinding:
        """Select one active binding without consulting a later generation."""

        ui_context, slots = self._ctx, self._slots
        ui_scope = ui_context.runtime_scope()
        try:
            await ui_scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                raise PluginUiPluginUnavailable("当前 Root 没有 Plugin UI provider") from error
            raise
        try:
            binding = self._find_binding(slots, plugin_id)
            self._check_revision(binding, plugin_revision)
            return binding
        finally:
            await ui_scope.__aexit__(None, None, None)

    async def follow(self, session_id: str, emit: PluginUiEmit) -> None:
        """One stream per visible registration; realign whenever the registrations change."""

        streams: dict[str, tuple[PluginUiBinding, asyncio.Task[None]]] = {}
        # 撤下的流仍归这里所有，直到它真正结束，退出时一并排空。
        retiring: set[asyncio.Task[None]] = set()
        closed = asyncio.ensure_future(self._closed.wait())
        changed: asyncio.Task[Literal[True]] | None = None
        retry = PLUGIN_UI_AVAILABLE_RETRY_MIN_SECONDS
        try:
            while not self._closed.is_set():
                changed = asyncio.ensure_future(self._slots.changed().wait())
                waiting = changed
                found = await self._follow_bindings()
                if found is None:
                    return
                current, failed = found
                for key in [key for key in streams if key not in current]:
                    old_binding, task = streams.pop(key)
                    if old_binding.context.fiber.state is FiberState.ACTIVE:
                        _ = task.cancel()
                    retiring.add(task)
                    task.add_done_callback(retiring.discard)
                for key, binding in current.items():
                    if key not in streams:
                        streams[key] = (binding, asyncio.create_task(self._pump(binding, session_id, emit)))
                # available 回调出错的插件没有变化通知可等，按退避重新检查，恢复后重开它的流。
                _ = await asyncio.wait((waiting, closed), timeout=retry if failed else None,
                                       return_when=asyncio.FIRST_COMPLETED)
                _ = waiting.cancel()
                retry = min(retry * 2, PLUGIN_UI_AVAILABLE_RETRY_MAX_SECONDS) if failed else PLUGIN_UI_AVAILABLE_RETRY_MIN_SECONDS
        finally:
            # 任何出口（取消、枚举出错）都收掉等待者与流。
            for waiter in (closed, changed):
                if waiter is not None:
                    _ = waiter.cancel()
            tasks = (*(task for _, task in streams.values()), *retiring)
            for task in tasks:
                _ = task.cancel()
            _ = await asyncio.gather(*tasks, return_exceptions=True)

    async def follow_slots(self, emit: PluginUiEmit) -> None:
        """Forward slot-level invalidations until cancelled or the UI owner closes."""

        closed = asyncio.ensure_future(self._closed.wait())
        changed: asyncio.Task[Literal[True]] | None = None
        seen = dict(self._slots.slot_epochs())
        try:
            while not self._closed.is_set():
                changed = asyncio.ensure_future(self._slots.slot_changed().wait())
                current = dict(self._slots.slot_epochs())
                for slot, epoch in sorted(current.items()):
                    if seen.get(slot, 0) < epoch:
                        seen[slot] = epoch
                        await emit({"slot": slot, "epoch": epoch})
                _ = await asyncio.wait((changed, closed), return_when=asyncio.FIRST_COMPLETED)
                _ = changed.cancel()
                changed = None
        finally:
            for waiter in (closed, changed):
                if waiter is not None:
                    _ = waiter.cancel()

    # 当前 Root 下注册了 follow、已 ACTIVE 且 available 的插件，与目录可见条件一致，并报告是否有 available 回调出错；
    # UI owner 已失效时返回 None。
    async def _follow_bindings(self) -> tuple[dict[str, PluginUiBinding], bool] | None:
        ui_scope = self._ctx.runtime_scope()
        try:
            await ui_scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                return None
            raise
        try:
            visible: dict[str, PluginUiBinding] = {}
            failed = False
            for binding in self._slots.bindings():
                if binding.follow is None or not self._binding_is_active(binding):
                    continue
                available = await self._available(binding)
                failed |= available is None
                if available:
                    visible[binding.registration_uuid] = binding
            return visible, failed
        finally:
            await ui_scope.__aexit__(None, None, None)

    # 在注册者自己的作用域里问它当前是否可见；作用域已失效算不可见，回调抛错返回 None（同样不可见），
    # 坏插件不拖累目录和其他插件的流。
    async def _available(self, binding: PluginUiBinding) -> bool | None:
        target_scope = binding.context.runtime_scope()
        try:
            await target_scope.__aenter__()
        except CompositionError as error:
            if error.code in {"STALE_ACTIVATION", "OWNER_UNAVAILABLE"}:
                return False
            raise
        try:
            with plugin_entrypoint(plugin_id=binding.descriptor.owner, generation_id=binding.context.runtime.generation_id,
                                   fiber=binding.context.fiber.name, operation="plugin_ui.available"):
                return binding.available()
        except Exception:
            logger.exception("plugin ui available failed: %s", binding.descriptor.owner)
            return None
        finally:
            await target_scope.__aexit__(None, None, None)

    # 转发一个插件的会话流；结束、出错或被撤下时补一帧 None，让界面丢弃旧状态。
    # 发送本身失败（连接已断）就不再补发；补发有期限，慢连接不会拖住撤下与会话切换。
    async def _pump(self, binding: PluginUiBinding, session_id: str, emit: PluginUiEmit) -> None:
        owner = binding.descriptor.owner
        frame: dict[str, object] = {"plugin_id": owner, "plugin_revision": self._plugin_revision(binding)}
        follow = cast(PluginUiFollowHandler, binding.follow)
        broken = False
        read_scope: RuntimeScope | None = None
        try:
            async with binding.context.read_scope() as entered:
                read_scope = entered
                with plugin_entrypoint(plugin_id=owner, generation_id=binding.context.runtime.generation_id,
                                       fiber=binding.context.fiber.name, operation="plugin_ui.follow"):
                    stream = follow(session_id)
                async with aclosing(stream) as values:
                    async for value in values:
                        try:
                            await emit({**frame, "value": dict(value)})
                        except Exception:
                            broken = True
                            raise
        except CompositionError as error:
            if error.code not in {"OWNER_UNAVAILABLE", "STALE_ACTIVATION"}:
                logger.exception("plugin ui follow failed: %s", owner)
        except asyncio.CancelledError:
            if read_scope is None or not read_scope.consume_unload_cancel():
                raise
        except Exception:
            if not broken:
                logger.exception("plugin ui follow failed: %s", owner)
        finally:
            if not broken:
                with suppress(Exception):
                    await asyncio.wait_for(emit({**frame, "value": None}), PLUGIN_UI_FINAL_FRAME_SECONDS)

    @staticmethod
    def _find_binding(slots: UiSlots, plugin_id: str) -> PluginUiBinding:
        for binding in slots.bindings():
            if binding.descriptor.owner == plugin_id:
                return binding
        raise PluginUiPluginUnavailable(plugin_id)

    def _binding_is_active(self, binding: PluginUiBinding) -> bool:
        if binding.context.root_instance_token is not self._ctx.root_instance_token:
            raise PluginUiPluginUnavailable("Plugin UI registration 不属于当前 Root")
        return binding.context.fiber.state is FiberState.ACTIVE

    def _check_revision(self, binding: PluginUiBinding, revision: str) -> None:
        if self._plugin_revision(binding) != revision:
            raise PluginUiStaleRevision(binding.descriptor.owner)

    def _plugin_revision(self, binding: PluginUiBinding) -> str:
        encoded = json.dumps(
            (
                "plugin-ui",
                self._ctx.generation_id,
                binding.descriptor.owner,
                binding.registration_uuid,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _catalog_item(self, binding: PluginUiBinding, *, protocol: int = 1) -> dict[str, object] | None:
        asset = binding.asset
        # 纯微内核插件（client_kernel=True 且未声明旧槽）：v1 与 v2 客户端均不可见，避免旧端加载/校验失败。
        if asset.client_kernel and not asset.slots and protocol < 3:
            return None
        # 毛坯页只认叠加包，完整聊天页不认叠加包：各自只看到自己能加载的条目。
        basic = [slot for slot in asset.slots if slot in PLUGIN_UI_BASIC_SLOTS]
        if (protocol == 4) != bool(basic):
            return None
        if protocol == 1:
            # 含额外相对分块文件的插件无法通过旧 /asset 单文件 URL 解析相对 import，v1 视图统一隐藏。
            entry_count = 1 + (1 if asset.stylesheet_sha256 is not None else 0)
            if len(asset.files) > entry_count:
                return None
            v1_slots = [slot for slot in asset.slots if slot in PLUGIN_UI_V1_SLOTS]
            # 仅对声明了槽但全为 v2 新增槽的插件在 v1 视图中隐藏，保留原本无旗标空 slots 的登记。
            if asset.slots and not v1_slots:
                return None
            return {
                "id": binding.descriptor.owner,
                "revision": self._plugin_revision(binding),
                "module_sha256": asset.module_sha256,
                "module_bytes": asset.module_bytes,
                "stylesheet_sha256": asset.stylesheet_sha256,
                "stylesheet_bytes": asset.stylesheet_bytes,
                "slots": v1_slots,
            }
        item: dict[str, object] = {
            "id": binding.descriptor.owner,
            "revision": self._plugin_revision(binding),
            "module_sha256": asset.module_sha256,
            "module_bytes": asset.module_bytes,
            "stylesheet_sha256": asset.stylesheet_sha256,
            "stylesheet_bytes": asset.stylesheet_bytes,
            "bundle_sha256": asset.bundle_sha256,
            "module_path": asset.module_path,
            "stylesheet_path": asset.stylesheet_path,
            "has_files": len(asset.files) > 0,
            "slots": list(asset.slots),
        }
        if protocol >= 3:
            item["client_kernel"] = asset.client_kernel
        return item

    async def _run_query(
        self,
        binding: PluginUiBinding,
        method: str,
        payload: dict[str, object],
        *,
        captured_scope: RuntimeScope,
        session_id: str | None,
        turn_id: str | None,
    ) -> dict[str, object]:
        """Run one fixed handler inside its captured scope and physical worker."""

        async with captured_scope, self._plugin_workers[binding.descriptor.owner]:
            plugin_id = binding.descriptor.owner
            session_token = current_session_key.set(session_id)
            turn_token = running_turn_id.set(turn_id or "")
            failure = "执行失败"
            try:
                loop = asyncio.get_running_loop()
                with plugin_entrypoint(
                    plugin_id=plugin_id,
                    generation_id=binding.context.runtime.generation_id,
                    fiber=binding.context.fiber.name,
                    operation="plugin_ui.query",
                    client_errors=(PluginUiRpcInvalidRequest,),
                ):
                    handler = binding.query
                    if inspect.iscoroutinefunction(handler) or inspect.iscoroutinefunction(
                        getattr(handler, "__call__", None)
                    ):
                        # Async I/O keeps its actual owner scope and the same quota.
                        result = await cast(Awaitable[object], handler(
                            method, payload, session_id=session_id, turn_id=turn_id,
                        ))
                    else:
                        diagnostic_context = copy_context()
                        job = self._executor.submit(
                            lambda: diagnostic_context.run(
                                handler, method, payload,
                                session_id=session_id, turn_id=turn_id,
                            ),
                        )
                        future = asyncio.wrap_future(job, loop=loop)
                        try:
                            result = await asyncio.shield(future)
                        except asyncio.CancelledError:
                            # Running threads keep scope and quota until completion.
                            job.cancel()
                            await _finish_work(future)
                            raise
                    failure = "返回无效"
                    normalized = _normalize_rpc_result(
                        result,
                        plugin_id=plugin_id,
                        method=method,
                    )
            except PluginUiRpcInvalidRequest:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.exception(
                    "插件 UI query %s: %s.%s",
                    failure,
                    plugin_id,
                    method,
                )
                raise PluginUiRpcExecutionError(
                    f"插件 UI query {failure}: {plugin_id}.{method}"
                ) from error
            finally:
                running_turn_id.reset(turn_token)
                current_session_key.reset(session_token)
            return normalized

def _asset_content(asset: PluginUiAsset, kind: str) -> tuple[str, str]:
    if kind == "module":
        return asset.module, asset.module_sha256
    if kind == "stylesheet" and asset.stylesheet_sha256 is not None:
        return asset.stylesheet, asset.stylesheet_sha256
    raise PluginUiPluginUnavailable(f"plugin UI asset 不存在: {kind}")


def _normalize_rpc_result(
    result: object,
    *,
    plugin_id: str,
    method: str,
) -> dict[str, object]:
    """Validate and normalize one strict JSON RPC result."""

    if not isinstance(result, Mapping):
        raise TypeError(f"插件 UI RPC 必须返回对象: {plugin_id}.{method}")
    mapping = cast(Mapping[object, object], result)
    normalized: dict[str, object] = {}
    active_containers: set[int] = set()
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(
                f"插件 UI RPC 返回键必须是字符串: {plugin_id}.{method}"
            )
        _validate_json_value(
            value,
            plugin_id=plugin_id,
            method=method,
            active_containers=active_containers,
        )
        normalized[key] = value
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(encoded.encode("utf-8")) > 192 * 1024:
        raise ValueError(f"插件 UI RPC 返回超过 192 KiB: {plugin_id}.{method}")
    return normalized


def _validate_json_value(
    value: object,
    *,
    plugin_id: str,
    method: str,
    active_containers: set[int],
) -> None:
    """Reject values outside the finite, recursively JSON-compatible ABI."""

    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if math.isfinite(value):
            return
        raise TypeError(
            f"插件 UI RPC 返回浮点数必须有限: {plugin_id}.{method}"
        )
    if not isinstance(value, (list, dict)):
        raise TypeError(
            f"插件 UI RPC 返回值不是严格 JSON 类型: {plugin_id}.{method}"
        )
    container_id = id(value)
    if container_id in active_containers:
        raise TypeError(f"插件 UI RPC 返回值存在循环: {plugin_id}.{method}")
    active_containers.add(container_id)
    try:
        if isinstance(value, list):
            for item in value:
                _validate_json_value(
                    item,
                    plugin_id=plugin_id,
                    method=method,
                    active_containers=active_containers,
                )
            return
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    "插件 UI RPC 嵌套对象键必须是字符串: "
                    f"{plugin_id}.{method}"
                )
            _validate_json_value(
                item,
                plugin_id=plugin_id,
                method=method,
                active_containers=active_containers,
            )
    finally:
        active_containers.remove(container_id)


async def _finish_work(work: Awaitable[Any]) -> tuple[Any, bool]:
    """取消观察者仍等待物理工作，并保留清理错误。"""
    task = asyncio.ensure_future(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            cancelled = True
    try:
        return task.result(), cancelled
    except Exception as error:
        if cancelled:
            raise BaseExceptionGroup("查询取消且物理工作失败", [asyncio.CancelledError(), error]) from None
        raise
