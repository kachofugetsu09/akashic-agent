"""上下文构造与材料贡献合同；持久摘要仍由摘要插件拥有。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol, cast

from agent.plugin_composition import Context, Effect, ServiceKey
from plugins.models.contract import ModelRequest
from plugins.models.contract import BoundChatModel
from plugins.ledger.contract import ContentPart, ContentReferences, HistoryWindow, Input, Message, Output
from plugins.models.contract import ContextModel

MaterialKind = Literal["context", "recall", "profile"]
MaterialData = Mapping[str, object]
SummaryData = Mapping[str, object]
ReductionStatus = Callable[[str, bool], Awaitable[None]]
# 回调第二个参数声明诊断是否随本次 Output 保留；False 只更新临时进度。
Prepare = Callable[[tuple[Message, ...], str], Awaitable[MaterialData]]
# 摘要 owner 证明已连续覆盖的前缀（绑定账本前缀版本）；请求历史可只读其后的窗口，没有可证明的覆盖时为 None。
HistoryStart = Callable[[str], Awaitable[HistoryWindow | None]]


@dataclass(frozen=True, slots=True)
class SummaryCoverage:
    """摘要覆盖 seq 不超过 through_seq 且不在 holes 里的消息。

    消息按会话 seq 只追加，覆盖因此只需记边界与少数空洞，大小与会话长度无关；
    anchor 是 through_seq 上的消息身份，count 是覆盖条数，读者用它们核对账本前缀没被改写。
    """

    through_seq: int
    anchor: str
    count: int
    holes: tuple[int, ...] = ()
    _hole_set: frozenset[int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.through_seq) is not int or self.through_seq < 0:
            raise ValueError("摘要覆盖边界必须是非负 seq")
        if not isinstance(self.anchor, str) or not self.anchor:
            raise ValueError("摘要覆盖必须给出边界消息身份")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("摘要覆盖条数必须为正")
        holes = tuple(self.holes)
        if any(type(item) is not int or item < 0 for item in holes):
            raise ValueError("摘要空洞必须是非负 seq")
        if any(left >= right for left, right in zip(holes, holes[1:], strict=False)) or (holes and holes[-1] >= self.through_seq):
            raise ValueError("摘要空洞必须严格递增且在覆盖边界之前")
        object.__setattr__(self, "holes", holes)
        object.__setattr__(self, "_hole_set", frozenset(holes))

    def covers(self, message: Message) -> bool:
        return message.seq <= self.through_seq and message.seq not in self._hole_set

    # 窗口读面的起点：第一个空洞之前全部被覆盖。
    @property
    def window_after(self) -> int:
        return self.holes[0] - 1 if self.holes else self.through_seq

    # 新一代只能扩大覆盖：父代已覆盖的 seq 不能变回空洞。
    def extends(self, parent: SummaryCoverage) -> bool:
        return (self.through_seq >= parent.through_seq and self.count >= parent.count
                and all(item in parent._hole_set for item in self.holes if item <= parent.through_seq))

    def data(self) -> dict[str, object]:
        return {"through_seq": self.through_seq, "anchor": self.anchor, "count": self.count, "holes": self.holes}

    @classmethod
    def decode(cls, value: object) -> SummaryCoverage:
        if not isinstance(value, Mapping):
            raise TypeError("摘要覆盖必须是对象")
        data = cast(Mapping[str, object], value)
        if set(data) != {"through_seq", "anchor", "count", "holes"}:
            raise ValueError("摘要覆盖字段无效")
        holes = data["holes"]
        if isinstance(holes, (str, bytes)) or not isinstance(holes, Sequence):
            raise TypeError("摘要空洞必须是数组")
        return cls(cast(int, data["through_seq"]), cast(str, data["anchor"]), cast(int, data["count"]),
                   tuple(cast(Sequence[int], holes)))


def extend_coverage(
    parent: SummaryCoverage | None, rows: Sequence[tuple[int, str]], added: Collection[str],
) -> SummaryCoverage:
    """在父代覆盖上加入 added；rows 是 (seq, 身份)，须包含父代窗口起点之后到新边界的全部消息。"""
    # 1. 新增消息必须都在 rows 里，且父代尚未覆盖。
    seqs = {identity: seq for seq, identity in rows}
    if any(identity not in seqs for identity in added):
        raise ValueError("摘要新增消息不在账本读面里")
    added_seqs = frozenset(seqs[identity] for identity in added)
    base = -1 if parent is None else parent.through_seq
    old_holes = frozenset(() if parent is None else parent.holes)
    if any(seq <= base and seq not in old_holes for seq in added_seqs):
        raise ValueError("摘要新增消息已被父代覆盖")
    # 2. 边界取父边界与新增消息的最大 seq（只补旧空洞时不动）；其间未加入的消息成为空洞，父代空洞被补上的移除。
    through = max((base, *added_seqs))
    if through < 0 or parent is None and not added_seqs:
        raise ValueError("首代摘要必须覆盖消息")
    if parent is not None and through == parent.through_seq:
        anchor = parent.anchor
    else:
        anchor = next(identity for seq, identity in rows if seq == through)
    holes = {seq for seq in old_holes if seq not in added_seqs}
    holes.update(seq for seq, _ in rows if base < seq < through and seq not in added_seqs)
    count = (0 if parent is None else parent.count) + len(added_seqs)
    return SummaryCoverage(through, anchor, count, tuple(sorted(holes)))


class SummaryReducer(Protocol):
    """摘要 owner 先持久发布再返回；None 表示保留已有摘要，不做缩减。

    summary_limit 限定只有 snapshot 前若干条能进摘要；之后的消息仍属于请求视图，原文保留。
    history_after >= 0 时 snapshot 是窗口读面：seq 不超过它的消息已被当前摘要覆盖而省略。
    force bypasses the soft trigger. required=False allows a failed optimization to
    keep the original request only while it still fits the hard capacity.
    """

    async def __call__(
        self,
        snapshot: tuple[Message, ...],
        materials: MaterialData,
        request: ModelRequest,
        model: BoundChatModel,
        projection: ContextModel,
        *,
        source: str,
        force: bool,
        required: bool = True,
        on_status: ReductionStatus | None = None,
        summary_limit: int | None = None,
        history_after: int = -1,
    ) -> SummaryData | None: ...


# 摘要 owner 的可选到期判断：只看内存状态，在换完整读面之前调用。snapshot 必须是过滤后的请求视图。


class ContextBuilder(Protocol):
    def check_summary(self, part: ContentPart) -> ContentReferences: ...
    def check_notice(self, part: ContentPart) -> ContentReferences: ...
    def settled_prefixes(self, messages: tuple[Message, ...]) -> tuple[int, ...]: ...
    def reminder_content(self, materials: MaterialData) -> str | None: ...
    def build(
        self,
        snapshot: Sequence[Message],
        *,
        materials: MaterialData,
        model: ContextModel,
        tools: Sequence[Mapping[str, Any]] = (),
        max_output_tokens: int,
        window_start: str | None = None,
        current_reminder_input_id: str | None = None,
        history_after: int = -1,
    ) -> ModelRequest: ...
    def build_attempt(
        self,
        snapshot: Sequence[Message],
        *,
        materials: MaterialData,
        model: ContextModel,
        tools: Sequence[Mapping[str, Any]] = (),
        max_output_tokens: int,
        window_start: str | None = None,
        current_reminder_input_id: str | None = None,
        history_after: int = -1,
    ) -> tuple[ModelRequest, str | None]: ...


class MaterialView(Protocol):
    """Each prepare call shares the context provider's deadline across contributors.

    The provider defaults to 900 seconds, set by prepare_timeout_seconds, leaving
    room for graph replay, queued learning, and slow disk work. Timeout names the
    material, drains its owner work, and fails without retry. Providers
    must honor cancellation; cleanup may finish after the deadline. Synchronous
    context building and summary reduction keep their own execution contracts.
    """

    async def prepare(
        self,
        snapshot: tuple[Message, ...],
        source: str,
        *,
        caller: Context | None = None,
        reminders: tuple[Mapping[str, object], ...] = (),
    ) -> MaterialData: ...
    async def reduce(
        self,
        snapshot: tuple[Message, ...],
        materials: MaterialData,
        request: ModelRequest,
        model: BoundChatModel,
        projection: ContextModel,
        *,
        source: str,
        force: bool,
        required: bool = True,
        on_status: ReductionStatus | None = None,
        summary_limit: int | None = None,
        history_after: int = -1,
    ) -> SummaryData | None: ...


class ContextMaterialsV4(Protocol):
    """注册 Effect 归贡献者；bind 固定并保护本次实际使用的材料。"""

    async def register(
        self,
        ctx: Context,
        *,
        name: str,
        prepare: Prepare,
        kind: MaterialKind,
        priority: int = 0,
        prompt: bool = False,
        reduce: SummaryReducer | None = None,
        history_start: HistoryStart | None = None,
    ) -> Effect: ...
    def bind(
        self, *, exclude_kinds: frozenset[MaterialKind] = frozenset()
    ) -> AbstractAsyncContextManager[MaterialView]: ...
    async def history_start(self, session_id: str) -> HistoryWindow | None: ...


# 参考 Pi 的 reserveTokens：context_window 是输入上限，容量判断只为本次回复留有限余量，
# 不按模型最大输出整段扣除（272K 窗口扣 128K 会让可用输入只剩一半）；小窗口按比例留。
OUTPUT_RESERVE_TOKENS = 16_384


def output_reserve(max_output_tokens: int, context_window: int) -> int:
    return min(max_output_tokens or OUTPUT_RESERVE_TOKENS, OUTPUT_RESERVE_TOKENS, context_window // 4)


# 请求估算达到窗口的这一比例（或 provider 已拒绝）时摘要 owner 才会压缩；低于它的缩减是空操作。
SUMMARY_SOFT_LIMIT = 0.74
# 参考 Claude Code timeBasedMCConfig (gapThresholdMinutes=60)：闲置达到 1 小时后服务端 KV 缓存已过期，
# 后台巡检在静默期对已超过空闲容量阈值的上下文先行压缩，下一条消息不必冷读长前缀，也不等摘要。
IDLE_COMPACT_MINUTES = 60
IDLE_COMPACT_TOKENS = 200_000


def background_idle_anchor(
    snapshot: Sequence[Message],
    *,
    source: str = "conversation",
    boundary_source: str = "compaction",
) -> str | None:
    """无进行中回合且尚未为当前静默期写入压缩边界时，返回末条会话消息 ID。"""
    if not snapshot:
        return None
    latest_boundary_seq = max(
        (message.seq for message in snapshot if message.source == boundary_source),
        default=-1,
    )
    last_conv = next(
        (message for message in reversed(snapshot) if message.source == source),
        None,
    )
    if last_conv is None or last_conv.seq <= latest_boundary_seq:
        return None
    if isinstance(last_conv.body, Input):
        return None
    if isinstance(last_conv.body, Output) and last_conv.body.finish == "continue":
        return None
    return last_conv.message_id


def background_idle_due(
    estimated: int,
    snapshot: Sequence[Message],
    *,
    now: datetime,
    idle_minutes: int = IDLE_COMPACT_MINUTES,
    idle_tokens: int = IDLE_COMPACT_TOKENS,
    source: str = "conversation",
    boundary_source: str = "compaction",
) -> bool:
    """后台空闲扫盘判定：对话静默已达阈值且体积达标（未等新消息进来即可先压缩）。"""
    if idle_minutes <= 0 or idle_tokens <= 0 or estimated < idle_tokens:
        return False
    anchor = background_idle_anchor(snapshot, source=source, boundary_source=boundary_source)
    if anchor is None:
        return False
    last_conv = next((message for message in reversed(snapshot) if message.message_id == anchor), None)
    assert last_conv is not None
    minutes = (now - last_conv.recorded_at).total_seconds() / 60.0
    return minutes >= idle_minutes


def summary_due(estimated: int, context_window: int | None, *, force: bool) -> bool:
    """前台回合的压缩到期：强制或达到软水位；空闲预压缩只由后台巡检判定，不在这里。"""
    if context_window is None:
        return False
    return force or estimated >= int(context_window * SUMMARY_SOFT_LIMIT)


CONTEXT = ServiceKey[ContextBuilder]("context.v2")
MATERIALS_V4 = ServiceKey[ContextMaterialsV4]("context.materials.v4")
# UI.message_display 按 Message 内容 kind 拼接 message.display:<kind> 后借用 renderer。
CONTEXT_NOTICE_DISPLAY = ServiceKey[Callable[[ContentPart], Mapping[str, object]]]("message.display:context.notice")
