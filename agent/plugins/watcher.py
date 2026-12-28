from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import cast

from agent.plugins._operation import OperationBusyError
from agent.plugins.artifacts import ARTIFACTS_DIR
from agent.plugins.fs_watch import InotifyTreeWatcher
from agent.plugins.input_preparation import SOURCE_EXCLUDED_NAMES
from agent.plugins.manager import PluginManager
from core.common.file_io import run_file_io

logger = logging.getLogger(__name__)

_MAX_RECONCILE_ATTEMPTS = 3


class PluginWatcher:
    def __init__(
        self,
        manager: PluginManager,
        *,
        baseline_revision: dict[str, str] | None = None,
        interval_seconds: float = 1.0,
        backstop_seconds: float = 60.0,
        debounce_seconds: float = 0.25,
        after_reconcile: Callable[[], Awaitable[None]] | None = None,
        accepting: Callable[[], bool] = lambda: True,
        fs_events: bool = True,
    ) -> None:
        self._manager = manager
        self._baseline_revision = baseline_revision
        self._interval_seconds = interval_seconds
        self._backstop_seconds = backstop_seconds
        self._debounce_seconds = debounce_seconds
        self._after_reconcile = after_reconcile
        self._accepting = accepting
        self._fs_events = fs_events
        self._events: InotifyTreeWatcher | None = None
        self._debounce_handle: asyncio.TimerHandle | None = None
        self._changed = asyncio.Event()
        self._forced = False
        self._manual_scan_pending = False
        self._confirmation_pending = False
        self._notification_pending = False
        self._running = True
        self._run_started = False
        self._stopped = asyncio.Event()

    def _on_fs_event(self) -> None:
        """文件系统事件只做写稳定合并；变化判定仍由指纹探测完成。"""
        loop = asyncio.get_running_loop()
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
        self._debounce_handle = loop.call_later(self._debounce_seconds, self._changed.set)

    async def _refresh_targets(self) -> None:
        """Release an unusable event source and continue with interval polling."""
        assert self._events is not None
        await self._events.refresh(self._manager.watch_targets)
        if not self._events.active:
            self._events.close()
            self._events = None
            logger.warning("[fallback] 插件监听失效或预算耗尽，改为轮询")

    async def run(self) -> None:
        """事件驱动监听插件文件状态，慢速兜底探测兜住事件缺口，变化后热重载。"""

        revision = self._baseline_revision
        failed_revision: dict[str, str] | None = None
        failed_attempts = 0
        blocked_revision: dict[str, str] | None = None
        pending_ids: frozenset[str] = frozenset()
        pulls: dict[str, tuple[tuple[str, ...], asyncio.Task[None]]] = {}
        failures: dict[str, int] = {}
        ready: set[str] = set()
        full_pending = False
        self._run_started = True
        try:
            if not self._running:
                return
            if self._fs_events:
                # Watch source roots before scanning, then add discovered config files.
                events = InotifyTreeWatcher(
                    self._on_fs_event,
                    exclude=lambda name: name in SOURCE_EXCLUDED_NAMES,
                    shallow=lambda name: name == ARTIFACTS_DIR,
                )
                if events.start():
                    self._events = events
                    await self._refresh_targets()
                else:
                    events.close()
                    logger.warning("[fallback] 插件监听: inotify 不可用，改为轮询")
            self._changed.set()
            while self._running:
                if not self._accepting():
                    await asyncio.sleep(self._interval_seconds)
                    continue
                # 2. 事件来源存活时只留慢速兜底；事件唤醒或兜底超时都走同一扫描。
                events_live = self._events is not None and self._events.active
                timeout = self._interval_seconds if not events_live or pending_ids else self._backstop_seconds
                try:
                    _ = await asyncio.wait_for(
                        self._changed.wait(),
                        timeout=timeout,
                    )
                except TimeoutError:
                    pass
                self._changed.clear()
                if not self._running:
                    break
                forced = self._forced
                manual_scan = self._manual_scan_pending
                self._forced = False
                self._manual_scan_pending = False
                # 3. 读取最新状态；单次文件竞争交给下一轮恢复
                try:
                    current_revision = await run_file_io(self._manager.watch_revision)
                except (OSError, ValueError, RuntimeError):
                    self._forced = self._forced or forced or manual_scan
                    self._manual_scan_pending = self._manual_scan_pending or manual_scan
                    logger.exception("插件热重载状态扫描失败")
                    continue
                if not self._running:
                    break
                if self._events is not None:
                    await self._refresh_targets()
                    if not self._running:
                        break
                # 启动只记下磁盘基线，不把关机期间留下的候选重新当成更新。
                # 明确的手动唤醒仍可请求处理当前输入。
                if revision is None:
                    revision = current_revision
                    if not forced:
                        continue
                if manual_scan:
                    full_pending = True
                if manual_scan or (
                    failed_revision is not None and current_revision != failed_revision
                ):
                    failed_revision = None
                    failed_attempts = 0
                    blocked_revision = None
                # 镜像任务独立唤醒对应插件。等待不占用扫描循环，也不消耗整批 revision 的失败次数。
                for plugin_id, (images, task) in tuple(pulls.items()):
                    if not task.done():
                        continue
                    del pulls[plugin_id]
                    if task.cancelled():
                        continue
                    if task.exception() is None:
                        ready.update(images)
                        failures.pop(plugin_id, None)
                    else:
                        failures[plugin_id] = failures.get(plugin_id, 0) + 1
                        if failures[plugin_id] >= _MAX_RECONCILE_ATTEMPTS:
                            logger.error("插件 %s 镜像准备失败，保留旧版本；修复后可手动重扫", plugin_id)
                            continue
                    pending_ids |= {plugin_id}
                changed = bool(pending_ids) or forced or current_revision != revision
                changed_ids = frozenset(
                    plugin_id for plugin_id in current_revision.keys() | revision.keys()
                    if current_revision.get(plugin_id) != revision.get(plugin_id)
                ) | pending_ids
                if blocked_revision == current_revision and not manual_scan and not pending_ids:
                    changed = False
                if not changed and not self._notification_pending:
                    continue
                # 4. 同 revision 失败有界重试；通知失败只重试通知，不重复 reconcile
                needs_confirmation = False
                if changed:
                    if failed_revision != current_revision:
                        failed_revision = current_revision
                        failed_attempts = 0
                        blocked_revision = None
                    try:
                        results = await self._manager.reconcile_observed(
                            plugin_ids=None if full_pending else changed_ids, ready=frozenset(ready),
                        )
                    except OperationBusyError:
                        pending_ids = changed_ids
                        self._forced = True
                        continue
                    except Exception:
                        ready.clear()
                        failed_attempts += 1
                        pending_ids = changed_ids
                        logger.exception("插件热重载失败")
                        if failed_attempts >= _MAX_RECONCILE_ATTEMPTS:
                            blocked_revision = current_revision
                            # 失败输入已观察并报告；无关变化不能重新授权它们。
                            revision = current_revision
                            pending_ids = frozenset()
                            full_pending = False
                            if self._confirmation_pending:
                                self._notification_pending = False
                        else:
                            # 保留旧 revision；下一轮按轮询间隔自动重试。
                            self._forced = True
                        continue
                    else:
                        ready.clear()
                        for result in results:
                            if result.get("publication_state") != "images_pending":
                                continue
                            identity = str(result["plugin_id"])
                            if manual_scan or current_revision.get(identity) != revision.get(identity):
                                failures.pop(identity, None)
                            images = cast(tuple[str, ...], result["images"])
                            pull = self._manager.prepare_images(images)
                            pulls[identity] = (images, pull)
                            pull.add_done_callback(lambda _: self._changed.set())
                        # 安装器原子替换目录时，单次 discover 可能只看到短暂缺口。
                        # 禁用结果先确认一次，只向移动端发布稳定后的最终目录。
                        needs_confirmation = any(
                            result.get("publication_state") == "disabled"
                            for result in results
                        )
                        deferred = frozenset(
                            str(result["plugin_id"]) for result in results
                            if result.get("publication_state") == "draining"
                        )
                        if needs_confirmation:
                            pending_ids = changed_ids
                            self._confirmation_pending = True
                            self._forced = True
                        else:
                            self._confirmation_pending = False
                            pending_ids = deferred
                            full_pending = False
                        revision = current_revision
                        if not results or any(r.get("publication_state") not in {"draining", "images_pending"} for r in results):
                            self._notification_pending = self._after_reconcile is not None
                        failed_revision = None
                        failed_attempts = 0
                        blocked_revision = None
                if needs_confirmation:
                    continue
                if self._notification_pending:
                    try:
                        assert self._after_reconcile is not None
                        await self._after_reconcile()
                    except Exception:
                        logger.exception("插件热重载后置通知失败")
                    else:
                        self._notification_pending = False
        finally:
            if self._events is not None:
                self._events.close()
                self._events = None
            if self._debounce_handle is not None:
                self._debounce_handle.cancel()
                self._debounce_handle = None
            self._stopped.set()

    def request_scan(self) -> None:
        self._forced = True
        self._manual_scan_pending = True
        self._changed.set()

    def stop(self) -> None:
        self._running = False
        self._changed.set()
        if not self._run_started:
            self._stopped.set()

    async def wait_stopped(self) -> None:
        _ = await self._stopped.wait()
