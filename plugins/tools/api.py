from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Mapping
import re
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Literal, cast

from plugins.ledger.contract import MessageReader, MessageWriter, OwnerStore
from core.common.file_io import run_file_io
from plugins.ledger.contract import (
    CallRef,
    ContentPart,
    Control,
    Input,
    Message,
    Output,
    ToolCall,
    ToolResult,
)
from plugins.tools.contract import (
    BoundTool as BoundTool,
    CallSource as CallSource,
    ProviderBoundTool as ProviderBoundTool,
    Result as Result,
    ToolDisplay as ToolDisplay,
    ResultLike as ResultLike,
    durable_call_key as durable_call_key,
    StartCheck,
)

Outcome = Literal["success", "denied", "error", "interrupted"]


def result_message_id(call_ref: CallRef) -> str:
    """调用结果的默认消息身份；恢复消费者与普通程序共用。"""
    return f"tool-result:{call_ref.message_id}:{call_ref.part_index}"


def coerce_result(value: object) -> Result:
    """在 tools 执行边界接纳 provider 结果并重新校验内容。"""
    if not isinstance(value, ResultLike):
        raise TypeError("工具结果必须提供 outcome 和 parts")
    # JSON 可携带被 UTF-16 截断的文本；替换孤立代理字符后才能写入 UTF-8 账本。
    parts = tuple(
        ContentPart("text", re.sub(r"[\ud800-\udfff]", "\ufffd", part.value))
        if part.kind == "text" and isinstance(part.value, str) else part
        for part in value.parts
    )
    return Result(value.outcome, parts)


@dataclass(frozen=True, slots=True)
class MessageReply:
    """已获授的调用结果写入位置；独立程序调用不需要它。"""

    message_id: str
    call_ref: CallRef
    reader: MessageReader
    writer: MessageWriter
    check_start: StartCheck

    def __post_init__(self) -> None:
        if not isinstance(self.message_id, str) or not self.message_id:
            raise ValueError("工具结果 message_id 不能为空")
        if not isinstance(self.call_ref, CallRef):
            raise TypeError("工具结果必须引用 CallRef")

    def request(self) -> ToolCall:
        """直接读取已提交请求，调用者不能另外指定 binding、参数或执行 key。"""
        if self.reader.session_id != self.writer.session_id:
            raise ValueError("结果 reader 与 writer 的 Session 不一致")
        message = self.reader.get(self.call_ref.message_id)
        if message is None or not isinstance(message.body, Output):
            raise ValueError("工具调用消息缺失")
        if self.call_ref.part_index >= len(message.body.parts):
            raise ValueError("工具调用位置不存在")
        call = message.body.parts[self.call_ref.part_index]
        if not isinstance(call, ToolCall):
            raise ValueError("调用引用不指向 ToolCall")
        return call

    def source(self) -> CallSource:
        """只取调用所在 open Turn 的日志尾部，后来接纳的输入不能改变参数准备。"""
        message = self.reader.get(self.call_ref.message_id)
        if message is None:
            raise ValueError("工具调用消息缺失")
        # 长会话的完整前缀解码要数秒、数百 MB，且与回复的窗口读面互相挤掉；
        # 尾部从同来源最近闭合边界开始，与完整前缀投影出的 open Turn 相同。
        after = open_turn_start(self.reader, message.source, message.seq)
        tail = self.reader.committed_snapshot(through_seq=message.seq, after_seq=after)
        return CallSource(self.call_ref, tuple(tail), _CallHistory(self.reader, message.seq), after)

    def check(self, state: OwnerStore) -> None:
        state.check_access(self.reader, self.writer)
        self.writer.check(ToolResult(self.call_ref, "error", ()))

    def abandoned(self) -> bool:
        """放弃由同来源的持久前缀决定，普通取消不代表放弃。"""
        call = self.reader.get(self.call_ref.message_id)
        if call is None:
            raise ValueError("工具调用消息缺失")
        return any(message.source == call.source and isinstance(message.body, Control)
                   and message.body.action == "abandon" and message.body.through_seq >= call.seq
                   for message in self.reader.snapshot(after_seq=call.seq))

    def stopped(self) -> bool:
        """调用之后有同来源的持久停止；是否已被恢复由结算方按日志判定。"""
        call = self.reader.get(self.call_ref.message_id)
        if call is None:
            raise ValueError("工具调用消息缺失")
        return any(message.source == call.source and isinstance(message.body, Control)
                   and message.body.action == "pause"
                   for message in self.reader.snapshot(after_seq=call.seq))

    def read(self, pointer: object) -> Result:
        """按持久指针读取正文，不在工具回执中保留第二份结果。"""
        if not isinstance(pointer, Mapping):
            raise ValueError("工具结果指针损坏")
        value = cast(Mapping[str, object], pointer)
        if (
            set(value) != {"message_id", "seq"}
            or value["message_id"] != self.message_id
        ):
            raise ValueError("工具结果指针不匹配")
        seq = value["seq"]
        if type(seq) is not int or seq < 0:
            raise ValueError("工具结果序号无效")
        messages = self.reader.read(after_seq=seq - 1, through_seq=seq, limit=1)
        if len(messages) != 1 or messages[0].message_id != self.message_id:
            raise ValueError("工具结果消息缺失")
        body = messages[0].body
        if not isinstance(body, ToolResult) or body.call_ref != self.call_ref:
            raise ValueError("工具结果不属于原调用")
        return Result(body.outcome, body.parts)


def open_turn_start(reader: MessageReader, source: str, call_seq: int) -> int:
    """返回调用来源 open Turn 之前的最后闭合边界；与 TurnProjection 的闭合规则一致。"""
    # 1. 终态 Output 闭合它之前的 Turn；调用消息自身不参与。
    finished = reader.latest_finished_output_seq(source, after_seq=-1, through_seq=call_seq - 1)
    start = -1 if finished is None else finished

    # 2. 之后的 abandon 把边界推进到它覆盖的 through_seq。
    def advance(controls: Iterable[tuple[int, Control]]) -> int:
        boundary = start
        for _, control in controls:
            if control.action == "abandon":
                boundary = max(boundary, control.through_seq)
        return boundary

    return reader.scan_controls(advance, source=source, after_seq=start, through_seq=call_seq)


class _CallHistory:
    """调用上界内的点查；每次在文件线程读取，不保留会话正文。"""

    def __init__(self, reader: MessageReader, through_seq: int):
        self._reader = reader
        self._through_seq = through_seq

    async def get(self, message_id: str) -> Message | None:
        message = await run_file_io(lambda: self._reader.get(message_id))
        return message if message is not None and message.seq <= self._through_seq else None

    async def inputs(self) -> tuple[Message, ...]:
        return await run_file_io(lambda: self._reader.scan(
            lambda messages: tuple(item for item in messages if isinstance(item.body, Input)),
            through_seq=self._through_seq,
        ))

    async def latest_control(self, source: str, action: str) -> Message | None:
        def read() -> Message | None:
            seq = self._reader.scan_controls(
                lambda controls: max((seq for seq, control in controls if control.action == action), default=None),
                source=source, after_seq=-1, through_seq=self._through_seq,
            )
            if seq is None:
                return None
            found = self._reader.read(after_seq=seq - 1, through_seq=seq, limit=1)
            return found[0] if found else None
        return await run_file_io(read)


def display_tool(metadata: Mapping[str, object]) -> ToolDisplay:
    """从原 binding 读取工具名称与 owner，不打开工具或暴露其恢复配置。"""
    tool = metadata.get("tool")
    if not isinstance(tool, Mapping):
        raise ValueError("工具 binding 描述无效")
    description = cast(Mapping[str, object], tool)
    name = description.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("工具 binding 缺少工具名")
    owner = description.get("owner")
    return ToolDisplay(name, owner if isinstance(owner, str) and owner else None)


class InvalidArguments(ValueError):
    """工具明确拒绝请求参数；可以返回错误结果供调用者修正。"""


class Denied(Exception):
    """授权 owner 明确拒绝当前最终参数；没有发生本次调用。"""


OpenTool = Callable[[str], AbstractAsyncContextManager[BoundTool]]
Authorize = Callable[[str, Mapping[str, object]], Awaitable[Mapping[str, object] | str]]
