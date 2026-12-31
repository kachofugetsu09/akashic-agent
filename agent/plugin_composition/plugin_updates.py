from __future__ import annotations

import hmac
import json
import secrets
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from agent.plugin_composition.context import Context
from agent.plugin_composition.model import FiberState, ServiceKey

type OriginHandler = Callable[[str, str, str, str, int], Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class UpdateChanges:
    """合并的重新读取提示。结果仍取自原安装记录和本地实例。"""

    update_ids: tuple[str, ...]
    ready_inputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PackageTarget:
    """pkg 选定的分支名与同一次远端枚举中的 index 提交。空提交表示没有 index。"""

    name: str
    index_ref: str


@dataclass(frozen=True, slots=True)
class UpdateStatus:
    """Project one update from its durable input and live generation facts."""

    update_id: str
    plugin_id: str
    input_ref: str | None
    selection: Literal["selected", "not_selected", "unknown"]
    generation_id: str | None
    active_input_ref: str | None
    fiber_state: str | None
    state: Literal["accepted", "active", "failed", "unknown", "restart_required", "superseded"]
    error: str
    handoff: dict[str, object] | None = None
    previous_error: str = ""
    landed: bool = False
    disabled_reason: str = ""


from agent.plugin_composition.plugin_config import ConfigHost


class PluginInstallPort(ConfigHost, Protocol):
    """安装控制面；不暴露 Root、源码目录、数据库或任意 Manager 方法。"""
    async def install(self, *, source: str, marketplace: str, ref_name: str, sparse_paths: list[str],
                      update_id: str, package: PackageTarget | None = None) -> UpdateStatus: ...
    def read_update(self, update_id: str) -> UpdateStatus: ...
    async def read_updates(self, identities: tuple[str, ...]) -> dict[str, UpdateStatus]: ...
    def watch_updates(self) -> AsyncGenerator[None]: ...
    def watch_update_changes(self) -> AsyncGenerator[UpdateChanges | None]: ...
    def plugin_status(self) -> dict[str, object]: ...
    async def uninstall(self, plugin_id: str) -> dict[str, object]: ...
    async def reconcile_disabled_and_drain(self, plugin_id: str) -> None: ...
    async def set_plugin_enabled(self, plugin_id: str, enabled: bool, *, if_update: str | None = None) -> dict[str, object]: ...
    async def wait_idle(self) -> None: ...
    async def unmet_prerequisites(self, needs: list[str]) -> list[str]: ...


class PluginUpdates:
    """插件管理端口；选择提交与资源排空仍由宿主拥有。"""

    def __init__(self, host: PluginInstallPort | None):
        self._host = host
        self._origin_key = secrets.token_bytes(32)
        self._origin: tuple[Context, OriginHandler] | None = None

    async def register_origin(self, ctx: Context, bind: OriginHandler) -> None:
        """沿当前更新端口登记一个可选接收方，随提供方 activation 退出。"""
        _ = self._check(ctx)

        def setup() -> Callable[[], None]:
            if self._origin is not None:
                raise RuntimeError("已有更新来源接收方")
            self._origin = (ctx, ctx.entrypoint(bind))

            def remove() -> None:
                self._origin = None

            return remove

        _ = await ctx.effect(setup, label="update-origin")

    def _tag(self, issuer: str, context: str) -> str:
        return hmac.digest(self._origin_key, f"{issuer}\0{context}".encode(), "sha256").hex()

    def attest_origin(self, ctx: Context, context: str) -> str:
        """执行进程启动前签发，仅当前 Root 有效。签发者来自调用许可。"""
        issuer = ctx.require_runtime_identity(PLUGIN_UPDATES, self).plugin_id
        return f"{issuer}.{self._tag(issuer, context)}"

    async def bind_origin(self, ctx: Context, identity: str, context: str, proof: str, boot_id: str) -> bool:
        """环境字符串自身没有指向某个会话的权限，旧 boot 或缺失证明均不绑定。"""
        _ = self._check(ctx)
        issuer, _, tag = proof.rpartition(".")
        if not issuer or not tag.isascii() or not hmac.compare_digest(tag, self._tag(issuer, context)):
            return False
        try:
            origin: object = json.loads(context)
        except json.JSONDecodeError:
            return False
        match origin:
            case {"session_id": str(session), "call_message_id": str(message),
                  "call_part_index": int(index), "boot_id": str(boot)} if (
                boot == boot_id and 0 < len(session) <= 256 and 0 < len(message) <= 256
                and type(index) is int and index >= 0
            ):
                registered = self._origin
                if registered is None or registered[0].fiber.state != FiberState.ACTIVE:
                    return False
                return await registered[1](identity, issuer, session, message, index)
            case _:
                return False

    def _check(self, ctx: Context) -> PluginInstallPort:
        _ = ctx.require_runtime_identity(PLUGIN_UPDATES, self)
        if self._host is None:
            raise PermissionError("插件更新宿主不可用")
        return self._host

    def _request(self, ctx: Context, update_id: str) -> PluginInstallPort:
        host = self._check(ctx)
        if not isinstance(update_id, str) or not update_id or update_id.strip() != update_id:
            raise ValueError("更新 ID 必须是非空且无首尾空白的字符串")
        return host

    def read(self, ctx: Context, update_id: str) -> UpdateStatus | None:
        host = self._request(ctx, update_id)
        try:
            return host.read_update(update_id)
        except KeyError:
            return None

    async def read_many(self, ctx: Context, identities: tuple[str, ...]) -> dict[str, UpdateStatus]:
        """只读有界的原 ID 集合。未进入 journal 的来源没有回执。"""
        host = self._check(ctx)
        if not 1 <= len(identities) <= 64:
            raise ValueError("每批读取 1 到 64 个更新 ID")
        if any(not isinstance(key, str) or not key or key.strip() != key for key in identities):
            raise ValueError("无效的更新 ID")
        return await host.read_updates(identities)

    async def install(
        self, ctx: Context, update_id: str, *, source: str, marketplace: str,
        ref: str = "", sparse: tuple[str, ...] = (), package: PackageTarget | None = None,
    ) -> UpdateStatus:
        """Install one request; an existing ID is read-only and never re-run."""
        host = self._request(ctx, update_id)
        _ = await host.install(source=source, marketplace=marketplace,
            ref_name=ref, sparse_paths=list(sparse), update_id=update_id, package=package)
        status = self.read(ctx, update_id)
        assert status is not None
        return status

    def status(self, ctx: Context) -> dict[str, object]:
        """读取宿主选择、generation 与当前操作，不返回 Manager 或 Root。"""
        return self._check(ctx).plugin_status()

    async def uninstall(self, ctx: Context, plugin_id: str) -> dict[str, object]:
        """等待选择移除的 accepted；宿主继续拥有物理清理。"""
        return await self._check(ctx).uninstall(plugin_id)

    async def set_enabled(
        self, ctx: Context, plugin_id: str, enabled: bool, *, if_update: str | None = None,
    ) -> dict[str, object]:
        """按原语义启停。只对指定更新停用时，仍在等待的换代可接手旧代排空。"""
        host = self._check(ctx)
        if if_update is not None:
            return await host.set_plugin_enabled(plugin_id, enabled, if_update=if_update)
        return await host.set_plugin_enabled(plugin_id, enabled)

    async def drain(self, ctx: Context, plugin_id: str) -> None:
        """排空用户已停用的插件；此调用不替用户修改启停决定。"""
        await self._check(ctx).reconcile_disabled_and_drain(plugin_id)

    async def wait_idle(self, ctx: Context) -> None:
        """等待当前宿主操作退出；不取消操作，也不提交新选择。"""
        await self._check(ctx).wait_idle()

    # 在运行中的 Core 里检测外部前置条件（docker、command:<命令>），返回不满足的项。
    # 命令行（如在宿主 Shell 里跑 pkg）与 Core 的 PATH 可能不同，以 Core 为准。
    async def unmet(self, ctx: Context, needs: list[str]) -> list[str]:
        return await self._check(ctx).unmet_prerequisites(needs)

    async def changes(self, ctx: Context) -> AsyncGenerator[None]:
        """通知只唤醒读取，不保存队列或持有等待发布必须排空的租约。"""
        async with ctx.runtime_scope():
            host = self._check(ctx)
        async for _ in host.watch_updates():
            yield None

    async def change_batches(self, ctx: Context) -> AsyncGenerator[UpdateChanges | None]:
        """订阅之后首次或溢出时给出 None，提醒按持久请求补读。"""
        async with ctx.runtime_scope():
            host = self._check(ctx)
        async for batch in host.watch_update_changes():
            yield batch


PLUGIN_UPDATES = ServiceKey[PluginUpdates]("core.plugin_updates")
