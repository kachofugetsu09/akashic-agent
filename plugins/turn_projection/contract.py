"""由消息投影的 Turn 引用，不创建第二份执行状态。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

from agent.plugin_composition import ServiceKey
from plugins.ledger.contract import CallRef, Control, Message, MessageReader


@dataclass(frozen=True, slots=True)
class Turn:
    """一个日志区间的消息引用；不代表运行任务或持久化行。"""

    source: str
    after_seq: int
    through_seq: int
    ending_message_id: str | None
    status: Literal["open", "complete", "quiet", "abandoned"]
    message_ids: tuple[str, ...]
    observations: tuple[tuple[CallRef, str], ...]


class TurnProjection(Protocol):
    def project(
        self, messages: Iterable[Message], source: str, *,
        after_seq: int = -1, include_closed: bool = True,
    ) -> tuple[Turn, ...]:
        """输入完整前缀或闭合 Turn 后的尾部；只返回引用，不保留正文。"""
        ...


TURN_PROJECTION = ServiceKey[TurnProjection]("turn.projection.v1")



from collections.abc import Mapping
from enum import StrEnum

TURN_EFFECTS_KEY = "effects"
POST_COMMIT_EFFECT_KEY = "post_commit"


class PostCommitEffect(StrEnum):
    """Declare whether durable projections may consume a closed Turn."""

    ALLOW = "allow"
    SUPPRESS = "suppress"


def post_commit_effect(metadata: Mapping[str, object] | None) -> PostCommitEffect:
    """Read the generic post-commit effect from a live Turn."""

    if not metadata:
        return PostCommitEffect.ALLOW
    raw_effects = metadata.get(TURN_EFFECTS_KEY)
    if raw_effects is not None:
        if not isinstance(raw_effects, Mapping):
            raise ValueError("Turn effects metadata 必须是 object")
        raw_post_commit = raw_effects.get(POST_COMMIT_EFFECT_KEY)
        if raw_post_commit is not None:
            return PostCommitEffect(raw_post_commit)
    return PostCommitEffect.ALLOW


# seq 所在 open Turn 之前的最后闭合边界，与 TurnProjection 的闭合规则一致。
# 从这里读尾部并以它为 after_seq 投影，得到的 Turn 与完整前缀投影相同，读量与会话总长无关。
def open_turn_start(reader: MessageReader, source: str, seq: int) -> int:
    # 1. 终态 Output 闭合它之前的 Turn；seq 处的消息自身不参与。
    finished = reader.latest_finished_output_seq(source, after_seq=-1, through_seq=seq - 1)
    start = -1 if finished is None else finished

    # 2. 之后的 abandon 把边界推进到它覆盖的 through_seq。
    def advance(controls: Iterable[tuple[int, Control]]) -> int:
        boundary = start
        for _, control in controls:
            if control.action == "abandon":
                boundary = max(boundary, control.through_seq)
        return boundary

    return reader.scan_controls(advance, source=source, after_seq=start, through_seq=seq)
