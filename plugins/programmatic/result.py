from __future__ import annotations

from collections.abc import Sequence

from plugins.ledger.contract import MessageReader
from plugins.ledger.contract import ContentPart, Control, Input, Message, with_truncated_head
from plugins.turn_projection.contract import (
    TURN_PROJECTION as TURN_PROJECTION,
    Turn as Turn,
    TurnProjection as TurnProjection,
    open_turn_start,
)


# 这些 Input 所在 Turn 的共同起点之后的尾部；投影它与投影完整前缀结果相同，长会话不必整段解码。
def input_tail(reader: MessageReader, inputs: Sequence[Message]) -> tuple[tuple[Message, ...], int]:
    after = min(open_turn_start(reader, message.source, message.seq) for message in inputs)
    return tuple(reader.committed_snapshot(after_seq=after)), after


def read_result_snapshot(
    reader: MessageReader,
    input_id: str,
    projection: TurnProjection,
    messages: Sequence[Message],
    turns: Sequence[Turn] | None = None,
    *,
    after_seq: int = -1,
) -> dict[str, object]:
    """从调用者提供的同一日志快照定位原 Input 的结果。"""
    # 1. 投影和控制判定共用一个前缀，避免读到不同时间的结束边界。
    target = next((message for message in messages if message.message_id == input_id), None)
    if target is None or target.source != "programmatic" or not isinstance(target.body, Input):
        raise ValueError("结果查询必须引用当前 Session 的 programmatic Input")
    projected = projection.project(messages, target.source, after_seq=after_seq) if turns is None else turns
    turn = next(turn for turn in projected if input_id in turn.message_ids)
    result: dict[str, object] = {
        "version": 2, "session_id": reader.session_id, "input_id": input_id,
        "status": turn.status, "ending_message_id": turn.ending_message_id,
        "through_seq": messages[-1].seq,
    }
    if turn.status != "open":
        ending = next(message for message in messages if message.message_id == turn.ending_message_id)
        result["ending_seq"] = ending.seq
        # 回答被长度截断后续写时，结局行只有后半段；只在这时多给一份完整正文。
        full = with_truncated_head(reader, ending)
        if full is not ending:
            result["full_text"] = "\n".join(str(part.value) for part in full.body.parts
                                            if isinstance(part, ContentPart) and part.kind == "text")
        return result

    # 2. pause/failure 不关闭 Turn，但明确结束本次等待；resume 恢复等待。
    controls = [message for message in messages if message.source == target.source
                and isinstance(message.body, Control) and message.body.through_seq >= target.seq]
    if controls:
        latest = controls[-1]
        assert isinstance(latest.body, Control)
        newest_input = max(message.seq for message in messages
                           if message.source == target.source and isinstance(message.body, Input))
        if latest.body.action in {"pause", "failure"} and latest.body.through_seq >= newest_input:
            result.update(status=latest.body.action, ending_message_id=latest.message_id,
                          ending_seq=latest.seq, reason=latest.body.reason)
    return result


def read_result(reader: MessageReader, input_id: str, projection: TurnProjection) -> dict[str, object]:
    """从同一日志快照定位原 Input 的结果，不把空闲或晚到工具当作成功。"""
    # 1. Input 之后没有终态 Output 和 Control 时 Turn 必然 open，只走索引查询。
    target = reader.get(input_id)
    if target is not None and target.source == "programmatic" and isinstance(target.body, Input):
        head = reader.head()
        source_head = reader.head(source=target.source)
        if (
            reader.latest_finished_output_seq(target.source, after_seq=target.seq, through_seq=source_head) is None
            and not _has_control_after(reader, target.source, target.seq, source_head)
        ):
            return {
                "version": 2, "session_id": reader.session_id, "input_id": input_id,
                "status": "open", "ending_message_id": None, "through_seq": head,
            }
    # 2. 可能已结束时只投影 Input 所在 Turn 起的尾部，语义与完整快照一致。
    if target is None or target.source != "programmatic" or not isinstance(target.body, Input):
        raise ValueError("结果查询必须引用当前 Session 的 programmatic Input")
    messages, after = input_tail(reader, (target,))
    return read_result_snapshot(reader, input_id, projection, messages, after_seq=after)


def _has_control_after(reader: MessageReader, source: str, after_seq: int, through_seq: int) -> bool:
    control = reader.latest_control(source, through_seq=through_seq)
    return control is not None and control.seq > after_seq
