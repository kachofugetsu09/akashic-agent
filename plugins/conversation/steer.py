"""生成中的插话：回复进行时先暂存，回复任务在下一步模型请求之前把它写成本来源输入。"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import cast

from agent.plugin_composition.tasks import Task, independent_task_context
from plugins.channels.contract import ChannelInboundMessage
from plugins.conversation.contract import SteerBinding
from plugins.ledger.contract import Input, Message
from plugins.sources.contract import GuardedSourceSession as SourceSession

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Staged:
    message_id: str
    message: ChannelInboundMessage | None
    # 助手经 self 暂存的自动插话：正文已定型，staged_at 是暂存时的会话 head。
    body: Input | None = None
    staged_at: int = -1


class Steers:
    """暂存只在内存里：回合结束或停止时转成普通输入开启下一轮；重启时由前端退回输入框，不另存第二份事实。"""

    def __init__(
        self, *,
        open_session: Callable[[str], SourceSession],
        accept: Callable[[str, str, ChannelInboundMessage], Awaitable[Message]],
        body: Callable[[ChannelInboundMessage], Input],
        scope: Callable[[], AbstractAsyncContextManager[object]],
        accept_automated: Callable[[str, str, Input, int], Awaitable[None]],
        head: Callable[[str], int],
        open_automated: Callable[[str], SourceSession],
        stopped_after: Callable[[str, int], Awaitable[bool]],
    ):
        self._accept_automated = accept_automated
        self._open_automated = open_automated
        self._stopped_after = stopped_after
        self._head = head
        self._open = open_session
        self._scope = scope
        self._accept = accept
        self._body = body
        self._staged: dict[str, list[_Staged]] = {}
        self._watched: dict[str, Task] = {}
        # 只有回复程序登记过的任务会在步间注入；后台回调等其他程序不接纳插话。
        self._bound: weakref.WeakKeyDictionary[Task, asyncio.Event] = weakref.WeakKeyDictionary()
        self._queue: asyncio.Queue[tuple[str, Task]] = asyncio.Queue()

    # 插件任务持有全部等待者；卸载时一并取消。
    async def run(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            while True:
                session_id, task = await self._queue.get()
                _ = tasks.create_task(
                    self._settle_logged(session_id, task), name=f"steer-settle:{session_id}",
                    context=independent_task_context(),
                )

    # 一个会话的收尾失败只丢下它自己的插话，不能带走其他会话的等待者。
    async def _settle_logged(self, session_id: str, task: Task) -> None:
        try:
            await self._settle(session_id, task)
        except Exception:
            logger.exception("插话收尾失败 session=%s", session_id)

    def bind(self, task: Task, session_id: str) -> SteerBinding:
        arrived = self._bound[task] = asyncio.Event()
        return SteerBinding(lambda: self.inject(task, session_id), arrived)

    async def stage(self, session_id: str, message_id: str, message: ChannelInboundMessage) -> bool:
        return await self._stage(session_id, _Staged(message_id, message))

    async def stage_body(self, session_id: str, message_id: str, body: Input) -> bool:
        return await self._stage(session_id, _Staged(message_id, None, body, self._head(session_id)))

    async def _stage(self, session_id: str, staged: _Staged) -> bool:
        message_id = staged.message_id
        task = await self._open(session_id).active_task()
        if task is None or task not in self._bound:
            return False
        items = self._staged.setdefault(session_id, [])
        if all(item.message_id != message_id for item in items):
            items.append(staged)
        if self._watched.get(session_id) is not task:
            self._watched[session_id] = task
            self._queue.put_nowait((session_id, task))
        # 正在等模型退避的步骤被叫醒，进入下一步把插话写入。
        self._bound[task].set()
        return True

    def withdraw(self, session_id: str, message_id: str) -> bool:
        items = self._staged.get(session_id, [])
        for index, item in enumerate(items):
            if item.message_id == message_id:
                del items[index]
                return True
        return False

    async def inject(self, task: Task, session_id: str) -> None:
        # 先清除：写入失败交还暂存时不再叫醒，避免退避被反复跳过；下一次新插话才重新置位。
        self._bound[task].clear()
        items = self._staged.pop(session_id, [])
        for index, item in enumerate(items):
            try:
                # 自动插话以 self-cli 作者写入；暂存后用户停止过就作废。
                if item.message is None:
                    if await self._stopped_after(session_id, item.staged_at):
                        continue
                    _ = await self._open_automated(session_id).steer(item.message_id, cast(Input, item.body), task)
                    continue
                _ = await self._open(session_id).steer(item.message_id, self._body(item.message), task)
            except Exception:
                # 任务已撤权或来源暂不接纳：剩下的交还暂存，由回合结局决定去向。
                logger.info("插话未能在本步写入 session=%s", session_id, exc_info=True)
                self._staged.setdefault(session_id, [])[:0] = items[index:]
                return
            except BaseException:
                # 取消时同样交还未写入的余项，再继续传播取消。
                self._staged.setdefault(session_id, [])[:0] = items[index:]
                raise

    # 回复任务结束后：另一轮已在进行就跟随它；否则（含用户停止）转成普通输入开启下一轮。
    async def _settle(self, session_id: str, task: Task) -> None:
        # 1. 等原任务真实结束；自己被取消时照常退出。
        try:
            _ = await task.join()
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if caller is not None and caller.cancelling():
                raise
        except Exception:
            pass
        if self._watched.get(session_id) is task:
            del self._watched[session_id]
        if not self._staged.get(session_id):
            return
        async with self._scope():
            # 2. 新一轮已经开始：插话留给它的下一步。
            current = await self._open(session_id).active_task()
            if current is not None:
                if self._watched.get(session_id) is not current:
                    self._watched[session_id] = current
                    self._queue.put_nowait((session_id, current))
                return
            # 3. 本轮结束或被停止：插话直接作为下一轮的输入。
            for item in self._staged.pop(session_id, []):
                try:
                    if item.message is None:
                        await self._accept_automated(session_id, item.message_id, cast(Input, item.body), item.staged_at)
                    else:
                        _ = await self._accept(session_id, item.message_id, item.message)
                except Exception:
                    logger.exception("插话转为普通输入失败 session=%s", session_id)
