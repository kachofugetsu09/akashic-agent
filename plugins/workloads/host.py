from __future__ import annotations

import asyncio
from agent.plugin_composition.effect import _join_cleanup
from functools import cache
import inspect
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol

import httpx

from core.common.file_io import shield_until_done
from .definitions import (
    WorkloadBinding,
    WorkloadDescriptor,
)
from plugins.host_execution.contract import (
    WorkloadEffectUnknown,
    WorkloadStartRejected,
    WorkloadLease,
    WorkloadMode,
    WorkloadStartRequest,
    WorkloadStartReceipt,
    WorkloadStopReceipt,
)
HealthCallback = Callable[[str, str, bool, str], Awaitable[None] | None]
IncidentCallback = Callable[[str, str, str, str], Awaitable[None] | None]
_BORROW_DRAIN_TIMEOUT = 300.0


@dataclass(frozen=True, slots=True)
class WorkloadCleanupTombstone:
    generation_id: str
    state: Literal["cleanup_failed", "degraded"]
    action: Literal["retry_generation_cleanup", "retry_runtime_recovery"]
    resource_names: tuple[str, ...]
    error: str
    attempt_count: int


FailureCallback = Callable[[WorkloadCleanupTombstone], None]
HealthProbe = Callable[[str, float], Awaitable[tuple[bool, str]]]


@dataclass(slots=True)
class _Entry:
    binding: WorkloadBinding
    receipt: WorkloadStartReceipt
    endpoints: Mapping[str, str]
    watcher: asyncio.Task[None] | None = None


@dataclass(slots=True)
class _Generation:
    generation_id: str
    plugin_id: str
    mode: WorkloadMode
    entries: dict[str, _Entry]
    pending: dict[str, tuple[WorkloadBinding, WorkloadStartRequest]] = field(
        default_factory=dict
    )
    state: Literal["starting", "ready", "stopping", "degraded"] = "starting"
    cleanup_attempts: int = 0
    borrowers: set[object] = field(default_factory=set[object])
    drained: asyncio.Event = field(default_factory=asyncio.Event)


class WorkloadGeneration:
    """Read-only endpoints owned by one exact plugin generation."""

    def __init__(self, generation: _Generation) -> None:
        self.generation_id = generation.generation_id
        self.plugin_id = generation.plugin_id
        self.mode = generation.mode
        self.endpoints = {
            (name, port): url
            for name, entry in generation.entries.items()
            for port, url in entry.endpoints.items()
        }


class LeaseController(Protocol):
    async def start(self, request: WorkloadStartRequest) -> WorkloadStartReceipt: ...
    async def stop(self, lease: WorkloadLease) -> WorkloadStopReceipt: ...


class WorkloadGenerationHost:
    """Own Controller leases until each workload is strongly stopped."""

    def __init__(
        self,
        controller: LeaseController,
        *,
        workspace_id: str,
        health_probe: HealthProbe | None = None,
        watch_interval_seconds: float = 5.0,
        on_health: HealthCallback | None = None,
        on_incident: IncidentCallback | None = None,
        on_failure: FailureCallback | None = None,
    ) -> None:
        if not workspace_id:
            raise ValueError("Workload workspace_id 不能为空")
        if watch_interval_seconds <= 0:
            raise ValueError("Workload watch interval 必须大于零")
        self._controller = controller
        self._workspace_id = workspace_id
        self._health_probe = health_probe or _http_health
        self._watch_interval_seconds = watch_interval_seconds
        self._on_health = on_health
        self._on_incident = on_incident
        self._on_failure = on_failure
        self._generations: dict[str, _Generation] = {}
        self._tombstones: dict[str, WorkloadCleanupTombstone] = {}
        self._lock = asyncio.Lock()

    async def start_generation(
        self,
        generation_id: str,
        plugin_id: str,
        bindings: Mapping[str, WorkloadBinding],
        *,
        mode: WorkloadMode,
    ) -> WorkloadGeneration:
        """Start or adopt every workload and publish only after health."""

        async with self._lock:
            return await self._start_generation(
                generation_id, plugin_id, bindings, mode=mode
            )

    async def _start_generation(
        self,
        generation_id: str,
        plugin_id: str,
        bindings: Mapping[str, WorkloadBinding],
        *,
        mode: WorkloadMode,
    ) -> WorkloadGeneration:
        """Run one serialized generation start transaction."""

        if not generation_id or not plugin_id:
            raise ValueError("Workload generation identity 不能为空")
        if mode not in {"candidate", "formal"}:
            raise ValueError(f"Workload mode 无效: {mode}")
        if generation_id in self._generations or generation_id in self._tombstones:
            raise RuntimeError(f"Workload generation 已存在: {generation_id}")
        owned = self._validate_bindings(plugin_id, bindings)
        generation = _Generation(generation_id, plugin_id, mode, {})
        self._generations[generation_id] = generation
        try:
            # 1. Controller returns an exact lease before Core trusts endpoints.
            for name, binding in owned.items():
                request = _start_request(
                    self._workspace_id,
                    generation_id,
                    plugin_id,
                    mode,
                    binding.descriptor,
                )
                generation.pending[name] = (binding, request)
                # 普通错误也可能出现在 Controller 已创建容器之后；只有有效回执
                # 才能把 pending 请求转为可执行 stop 的 lease，不能按异常类型丢弃责任。
                try:
                    receipt = await self._controller.start(request)
                except WorkloadStartRejected:
                    # Controller 已核实没有容器也没有 lease：这次请求没有副作用，不保留 pending。
                    generation.pending.pop(name, None)
                    raise
                endpoints = _check_start_receipt(request, receipt)
                entry = _Entry(binding, receipt, endpoints)
                generation.entries[name] = entry
                generation.pending.pop(name, None)
                health_url = endpoints[binding.descriptor.health.port]
                healthy, reason = await self._health_probe(
                    health_url + binding.descriptor.health.path,
                    binding.descriptor.health.timeout_seconds,
                )
                if not healthy:
                    raise RuntimeError(f"Workload health 失败: {name}: {reason}")
            # 2. The Root health owner becomes ready only after all entries settle.
            generation.state = "ready"
            for name, entry in generation.entries.items():
                await self._emit_health(generation_id, name, True, "ready")
                entry.watcher = asyncio.create_task(
                    self._watch(generation, name, entry),
                    name=f"workload-watch:{generation_id}:{name}",
                )
            return WorkloadGeneration(generation)
        except BaseException as start_error:
            cleanup_task = asyncio.create_task(self._cleanup(generation))
            try:
                await _join_cleanup(cleanup_task)
            except asyncio.CancelledError:
                if cleanup_task.done() and not cleanup_task.cancelled() and cleanup_task.exception() is None:
                    self._generations.pop(generation_id, None)
                else:
                    self._retain(generation, start_error, state="cleanup_failed")
                raise
            except BaseException as cleanup_error:
                self._retain(generation, cleanup_error, state="cleanup_failed")
                raise RuntimeError(
                    "Workload start 失败且 cleanup 未完成"
                ) from cleanup_error
            self._generations.pop(generation_id, None)
            raise start_error

    async def stop_generation(self, generation_id: str) -> None:
        """Strongly stop one generation or retain its cleanup owner."""

        async with self._lock:
            await self._stop_generation(generation_id)

    async def _stop_generation(self, generation_id: str) -> None:
        """Run one serialized generation stop transaction."""

        generation = self._generations.get(generation_id)
        if generation is None:
            if generation_id in self._tombstones:
                raise RuntimeError(
                    f"Workload generation cleanup 未完成: {generation_id}"
                )
            return
        cleanup_task = asyncio.create_task(self._cleanup(generation))
        try:
            await _join_cleanup(cleanup_task)
        except asyncio.CancelledError:
            if cleanup_task.done() and not cleanup_task.cancelled() and cleanup_task.exception() is None:
                self._generations.pop(generation_id, None)
                self._tombstones.pop(generation_id, None)
            else:
                self._retain(
                    generation, asyncio.CancelledError(), state="cleanup_failed"
                )
            raise
        except BaseException as error:
            self._retain(generation, error, state="cleanup_failed")
            raise
        self._generations.pop(generation_id, None)
        self._tombstones.pop(generation_id, None)

    def get(self, generation_id: str) -> WorkloadGeneration | None:
        generation = self._generations.get(generation_id)
        return None if generation is None else WorkloadGeneration(generation)

    @asynccontextmanager
    async def borrow(
        self, descriptor: WorkloadDescriptor
    ) -> AsyncIterator[Mapping[str, str]]:
        """借用完全匹配的正式资源；不创建桌面，也不转移停止权。"""
        # 1. 从资源 owner 的实际回执选择，不读取当前插件或 stable endpoint。
        matches = [
            (generation, entry)
            for generation in self._generations.values()
            if generation.state == "ready"
            for entry in generation.entries.values()
            if entry.binding.descriptor == descriptor
        ]
        if len(matches) != 1:
            raise RuntimeError("没有唯一且就绪的相同 Workload")
        generation, entry = matches[0]
        token = object()
        generation.borrowers.add(token)
        generation.drained.clear()
        try:
            yield MappingProxyType(dict(entry.endpoints))
        finally:
            # 2. 无 await 的释放不会被取消截断，也不等待 stop 持有的锁。
            generation.borrowers.remove(token)
            if not generation.borrowers:
                generation.drained.set()

    def tombstone(self, generation_id: str) -> WorkloadCleanupTombstone | None:
        return self._tombstones.get(generation_id)

    async def retry_generation_cleanup(self, generation_id: str) -> None:
        async with self._lock:
            tombstone = self._require_tombstone(generation_id, "cleanup_failed")
            _ = tombstone
            await self._retry_cleanup(generation_id)

    async def retry_runtime_recovery(self, generation_id: str) -> None:
        async with self._lock:
            tombstone = self._require_tombstone(generation_id, "degraded")
            _ = tombstone
            await self._retry_cleanup(generation_id)

    async def _retry_cleanup(self, generation_id: str) -> None:
        generation = self._generations[generation_id]
        try:
            await self._cleanup(generation)
        except BaseException as error:
            state = self._tombstones[generation_id].state
            self._retain(generation, error, state=state)
            raise
        self._generations.pop(generation_id, None)
        self._tombstones.pop(generation_id, None)

    async def _cleanup(self, generation: _Generation) -> None:
        generation.state = "stopping"
        if generation.borrowers:
            try:
                _ = await asyncio.wait_for(generation.drained.wait(), _BORROW_DRAIN_TIMEOUT)
            except TimeoutError as error:
                raise TimeoutError(
                    f"Workload {generation.generation_id} 借用超过 {_BORROW_DRAIN_TIMEOUT:g} 秒仍未归还；"
                    "资源和 lease 保留，请在借用归还后显式重试清理"
                ) from error
        errors: list[BaseException] = []
        # 缺少有效 lease 时，现有 Controller 没有核实或取消 start 的接口。
        # 保留原请求并阻断关闭；重发 start 可能创建新资源，不是清理操作。
        for name, (_binding, request) in tuple(generation.pending.items()):
            errors.append(WorkloadEffectUnknown(
                "Workload start 结果未确认，保留 pending owner，未重发请求: "
                f"{request.workspace_id}:{request.plugin_id}:{name}:"
                f"{request.mode}:{request.transaction_id}:{request.generation_id}"
            ))
        for name, entry in reversed(tuple(generation.entries.items())):
            watcher = entry.watcher
            if watcher is not None and watcher is not asyncio.current_task():
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
                entry.watcher = None
            try:
                receipt = await self._controller.stop(entry.receipt.lease)
                _check_stop_receipt(entry.receipt.lease, receipt)
                await self._emit_health(
                    generation.generation_id, name, False, "stopped"
                )
                generation.entries.pop(name)
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup("Workload cleanup 失败", errors)

    async def _watch(
        self,
        generation: _Generation,
        name: str,
        entry: _Entry,
    ) -> None:
        health = entry.binding.descriptor.health
        url = entry.endpoints[health.port] + health.path
        try:
            while True:
                await asyncio.sleep(self._watch_interval_seconds)
                healthy, reason = await self._health_probe(
                    url, self._watch_interval_seconds
                )
                if (
                    generation.state != "ready"
                    or self._generations.get(generation.generation_id) is not generation
                    or generation.entries.get(name) is not entry
                ):
                    return
                if healthy:
                    continue
                generation.state = "degraded"
                await self._emit_health(generation.generation_id, name, False, reason)
                await self._emit_incident(
                    generation.generation_id,
                    name,
                    "workload_unhealthy",
                    reason,
                )
                if (
                    generation.state == "degraded"
                    and self._generations.get(generation.generation_id) is generation
                    and generation.generation_id not in self._tombstones
                ):
                    self._retain(generation, RuntimeError(reason), state="degraded")
                return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if generation.state != "ready":
                return
            generation.state = "degraded"
            await self._emit_health(
                generation.generation_id, name, False, _error_text(error)
            )
            await self._emit_incident(
                generation.generation_id,
                name,
                "workload_watch_failed",
                _error_text(error),
            )
            if (
                generation.state == "degraded"
                and self._generations.get(generation.generation_id) is generation
                and generation.generation_id not in self._tombstones
            ):
                self._retain(generation, error, state="degraded")

    def _retain(
        self,
        generation: _Generation,
        error: BaseException,
        *,
        state: Literal["cleanup_failed", "degraded"],
    ) -> None:
        generation.cleanup_attempts += 1
        tombstone = WorkloadCleanupTombstone(
            generation_id=generation.generation_id,
            state=state,
            action=(
                "retry_runtime_recovery"
                if state == "degraded"
                else "retry_generation_cleanup"
            ),
            resource_names=tuple(
                dict.fromkeys((*generation.entries, *generation.pending))
            ),
            error=_error_text(error),
            attempt_count=generation.cleanup_attempts,
        )
        self._tombstones[generation.generation_id] = tombstone
        if self._on_failure is not None:
            self._on_failure(tombstone)

    @staticmethod
    def _validate_bindings(
        plugin_id: str,
        bindings: Mapping[str, WorkloadBinding],
    ) -> dict[str, WorkloadBinding]:
        result: dict[str, WorkloadBinding] = {}
        for name, binding in bindings.items():
            if (
                name != binding.descriptor.name
                or binding.descriptor.owner != plugin_id
                or not binding.owner_fiber.activation_token is binding.activation_token
            ):
                raise RuntimeError(f"Workload binding owner 无效: {plugin_id}:{name}")
            result[name] = binding
        return result

    def _require_tombstone(
        self,
        generation_id: str,
        state: Literal["cleanup_failed", "degraded"],
    ) -> WorkloadCleanupTombstone:
        tombstone = self._tombstones.get(generation_id)
        if tombstone is None or tombstone.state != state:
            raise RuntimeError(
                f"Workload generation 没有 {state} owner: {generation_id}"
            )
        return tombstone

    async def _emit_health(
        self,
        generation_id: str,
        name: str,
        healthy: bool,
        reason: str,
    ) -> None:
        if self._on_health is None:
            return
        result = self._on_health(generation_id, name, healthy, reason)
        if inspect.isawaitable(result):
            await result

    async def _emit_incident(
        self,
        generation_id: str,
        name: str,
        kind: str,
        message: str,
    ) -> None:
        if self._on_incident is None:
            return
        result = self._on_incident(generation_id, name, kind, message)
        if inspect.isawaitable(result):
            await result


def _start_request(
    workspace_id: str,
    generation_id: str,
    plugin_id: str,
    mode: WorkloadMode,
    descriptor: WorkloadDescriptor,
) -> WorkloadStartRequest:
    ports = tuple((item.name, item.number) for item in descriptor.ports)
    loopback_ports = tuple(
        (item.name, item.loopback)
        for item in descriptor.ports
        if item.loopback is not None
    )
    data = tuple((item.name, item.target, item.writable) for item in descriptor.data)
    health = (
        descriptor.health.port,
        descriptor.health.path,
        descriptor.health.timeout_seconds,
    )
    limits = (
        descriptor.limits.memory_mb,
        descriptor.limits.cpu_count,
        descriptor.limits.pids,
    )
    return WorkloadStartRequest(
        workspace_id=workspace_id,
        plugin_id=plugin_id,
        workload=descriptor.name,
        mode=mode,
        transaction_id=generation_id,
        generation_id=generation_id,
        image=descriptor.image,
        command=descriptor.command,
        ports=ports,
        data=data,
        health=health,
        limits=limits,
        loopback_ports=loopback_ports,
        user_namespaces=descriptor.user_namespaces,
        udp_ports=descriptor.udp_ports,
        host_egress=descriptor.host_egress,
    )


def _check_start_receipt(
    request: WorkloadStartRequest,
    receipt: WorkloadStartReceipt,
) -> Mapping[str, str]:
    lease = receipt.lease
    expected = (
        request.workspace_id,
        request.plugin_id,
        request.workload,
        request.mode,
        request.transaction_id,
        request.generation_id,
        request.spec_digest,
    )
    actual = (
        lease.workspace_id,
        lease.plugin_id,
        lease.workload,
        lease.mode,
        lease.transaction_id,
        lease.generation_id,
        lease.spec_digest,
    )
    if actual != expected or not lease.container_id:
        raise RuntimeError("Workload Controller start receipt identity 不匹配")
    endpoints = {item.name: item.url for item in receipt.endpoints}
    if set(endpoints) != {name for name, _ in request.ports}:
        raise RuntimeError("Workload Controller endpoint receipt 不完整")
    if any(not url.startswith("http://") for url in endpoints.values()):
        raise RuntimeError("Workload Controller endpoint 只接受 http URL")
    return endpoints


def _check_stop_receipt(
    lease: WorkloadLease,
    receipt: object,
) -> None:
    from plugins.host_execution.contract import WorkloadStopReceipt

    if not isinstance(receipt, WorkloadStopReceipt) or receipt.lease != lease:
        raise RuntimeError("Workload Controller stop receipt identity 不匹配")
    if not (receipt.container_absent and receipt.mounts_released):
        raise RuntimeError("Workload Controller stop receipt 未证明资源释放")


async def _http_health(url: str, timeout_seconds: float) -> tuple[bool, str]:
    """在工作线程中探测，避免主循环停顿被误判为网络超时。"""
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    last = "health deadline exceeded"
    while True:
        try:
            status = await asyncio.to_thread(_health_status, url, min(2.0, timeout_seconds))
            if 200 <= status < 300:
                return True, f"HTTP {status}"
            last = f"HTTP {status}"
        except httpx.HTTPError as error:
            last = _error_text(error)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return False, last
        await asyncio.sleep(min(0.2, remaining))


# 进程内共用一个与 httpx 默认 verify=True 相同的 TLS 上下文：每次新建客户端都重读 CA 证书包，
# 约 14ms CPU，而健康检查每 5 秒一次。
@cache
def _tls_context() -> ssl.SSLContext:
    return httpx.create_ssl_context()


def _health_status(url: str, timeout_seconds: float) -> int:
    # 客户端只由本次请求持有；取消等待后，线程仍能关闭自己的连接。
    # 探活目标始终是本机 workload 容器内网地址，禁用环境代理避免被 HTTP_PROXY 劫持为 502。
    with httpx.Client(verify=_tls_context(), trust_env=False) as client:
        return client.get(url, timeout=timeout_seconds).status_code


async def _await_task_after_cancellation(task: asyncio.Task[Any]) -> Any:
    """Finish cleanup before restoring caller cancellation."""

    return await shield_until_done(task)


def _error_text(error: BaseException) -> str:
    message = str(error).strip()
    return f"{type(error).__name__}: {message}" if message else type(error).__name__
