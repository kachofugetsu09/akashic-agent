from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager
from typing import cast, Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from plugins.ledger.contract import ContentPart, Input, Message, MessageReader, Output, with_truncated_head

from .services import ChannelClosed, MessageCatalogPort, MessagePagePort, SessionEntryPort

POLL_INTERVAL_SECONDS = 2.0
HEARTBEAT_SECONDS = 15.0
_PAGE_SIZE = 100

type CatalogOpener = Callable[[], AbstractAsyncContextManager[MessageCatalogPort]]
type Cursor = dict[str, int]
type ReadMarksReader = Callable[[], Mapping[str, int]]


class NotificationRequest(BaseModel):
    """进度只属于通知客户端；空值表示从首次连接时的已有消息之后开始。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    cursor: dict[str, Annotated[StrictInt, Field(ge=-1)]] | None = None
    # 客户端声明能处理 read 事件后才推送；旧客户端遇到未知事件会停止接收。
    read_events: bool = False


def _text_of(parts: tuple[object, ...]) -> str:
    return "\n".join(
        part.value.strip() for part in parts
        if isinstance(part, ContentPart) and part.kind == "text"
        and isinstance(part.value, str) and part.value.strip()
    )


def is_notifiable(message: Message) -> bool:
    return isinstance(message.body, Output) and message.body.finish == "complete" and bool(_text_of(message.body.parts))


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit - 1] + "…"


def _item(message: Message, entry: SessionEntryPort, *, default_title: str = "Akashic") -> dict[str, object]:
    body = message.body
    assert isinstance(body, Output)
    first = None if entry.first_message is None else entry.first_message.body
    title = _text_of(first.parts) if isinstance(first, (Input, Output)) else ""
    return {
        "session_id": message.session_id,
        "message_id": message.message_id,
        "seq": message.seq,
        "recorded_at": message.recorded_at.isoformat(),
        "title": _clip(title, 40) or default_title,
        "preview": _clip(_text_of(body.parts), 160),
    }


class NotificationFeed:
    """只读现有目录和消息页，每页读取后释放插件作用域。"""

    def __init__(
        self,
        open_catalog: CatalogOpener,
        *,
        prefix: str,
        default_title: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        self._open_catalog = open_catalog
        self._prefix = prefix
        self._default_title = default_title

    async def fallback_title(self) -> str:
        if self._default_title is None:
            return "Akashic"
        value = (await self._default_title()).strip()
        return value or "Akashic"

    @property
    def prefix(self) -> str:
        return self._prefix

    async def sessions(self) -> AsyncGenerator[SessionEntryPort, None]:
        """完整遍历 live 目录；并发移动的条目由下一轮按 seq 补齐。"""
        after: tuple[str, str] | None = None
        while True:
            async with self._open_catalog() as catalog:
                page = await catalog.sessions_async(prefix=self._prefix, visibility="listed", after=after, limit=_PAGE_SIZE)
            for entry in page.items:
                yield entry
            if page.next_cursor is None:
                return
            after = page.next_cursor

    async def heads(self) -> Mapping[str, int]:
        """与 sessions 同一 listed 目录的水位；单条查询，不解码会话条目。"""
        async with self._open_catalog() as catalog:
            return await catalog.snapshot_heads_async(prefix=self._prefix, visibility="listed")

    async def baseline(self) -> Cursor:
        return dict(await self.heads())

    # 提醒预览和其他读者一样看到接回后的整段回答。
    async def reply(self, entry: SessionEntryPort, message: Message) -> Message:
        async with self._open_catalog() as catalog:
            return await catalog.reader(entry.session_id).read_async(
                lambda reader: with_truncated_head(cast(MessageReader, reader), message))

    async def read(self, entry: SessionEntryPort, after: int) -> MessagePagePort | None:
        """页面使用当前 head；会话被用户删除时本轮跳过，绝不写回消息。"""
        async with self._open_catalog() as catalog:
            try:
                return await catalog.reader(entry.session_id).read_async(
                    lambda reader: reader.read_page(after_seq=after, limit=_PAGE_SIZE))
            except KeyError:
                return None


def _event(name: str, payload: dict[str, object]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {data}\n\n".encode("utf-8")


async def notification_events(
    feed: NotificationFeed,
    cursor: Cursor,
    *,
    reads: ReadMarksReader | None = None,
    read_events: bool = False,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    heartbeat: float = HEARTBEAT_SECONDS,
) -> AsyncGenerator[bytes, None]:
    """按会话 seq 重放；提醒先于进度，客户端展示成功后才能保存进度。"""
    # 1. ready 保存首次基线；重连时客户端仍是进度的唯一 owner。
    cursor = dict(cursor)
    sent_reads = _reads(feed, reads) if read_events else {}
    yield _event("ready", {"cursor": cursor, **({"read": sent_reads} if read_events else {})})
    clock = asyncio.get_running_loop().time
    last_beat = clock()
    while True:
        # 2. 先比目录水位，没有会话前进时整目录扫描不会产出任何事件，直接跳过；通道停止接纳时正常结束，客户端重连。
        try:
            heads = await feed.heads()
        except ChannelClosed:
            return
        if any(head > cursor.get(session_id, -1) for session_id, head in heads.items()):
            async for event in _replay(feed, cursor, _reads(feed, reads)):
                yield event
        # 3. 已读水位只前进；客户端据此撤掉已在别处读过的提醒。
        if read_events:
            for session_id, seq in _reads(feed, reads).items():
                if sent_reads.get(session_id) != seq:
                    sent_reads[session_id] = seq
                    yield _event("read", {"session_id": session_id, "seq": seq})
        # 4. 心跳只保活，不凭时间推进消费进度。
        if clock() - last_beat >= heartbeat:
            last_beat = clock()
            yield _event("heartbeat", {})
        await asyncio.sleep(poll_interval)


# 完整扫目录补发，页大小只控制内存，不裁掉离线消息；别处已读的消息不再提醒。
async def _replay(feed: NotificationFeed, cursor: Cursor, marks: Mapping[str, int]) -> AsyncGenerator[bytes, None]:
    fallback = await feed.fallback_title()
    async for entry in feed.sessions():
        after = cursor.get(entry.session_id, -1)
        while after < entry.head_seq:
            page = await feed.read(entry, after)
            if page is None:
                break
            for message in page.messages:
                if is_notifiable(message) and message.seq > marks.get(entry.session_id, -1):
                    yield _event("message", _item(await feed.reply(entry, message), entry, default_title=fallback))
            after = page.messages[-1].seq if page.has_more else page.through_seq
            cursor[entry.session_id] = after
            yield _event("cursor", {"session_id": entry.session_id, "seq": after})
            # 网络发送期间不持有 catalog 或 generation lease。
            await asyncio.sleep(0)


def _reads(feed: NotificationFeed, reads: ReadMarksReader | None) -> dict[str, int]:
    if reads is None:
        return {}
    return {session_id: seq for session_id, seq in reads().items() if session_id.startswith(feed.prefix)}
