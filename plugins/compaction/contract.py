"""摘要只读合同；记录发布和迁移仍由 compaction 拥有。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from agent.plugin_composition import ServiceKey
from plugins.context.contract import SummaryCoverage
from plugins.ledger.contract import Message
from plugins.turn_projection.contract import TurnProjection


class StoredSummary(Protocol):
    """一代已发布摘要；覆盖是边界 + 空洞（见 SummaryCoverage），本代新增覆盖分为模型输入与省略。"""

    @property
    def version(self) -> int: ...

    @property
    def reference(self) -> str: ...

    @property
    def session_id(self) -> str: ...

    @property
    def generation(self) -> int: ...

    @property
    def parent(self) -> str | None: ...

    @property
    def coverage(self) -> SummaryCoverage: ...

    @property
    def summary_message_ids(self) -> tuple[str, ...]: ...

    @property
    def omitted_message_ids(self) -> tuple[str, ...]: ...

    @property
    def content(self) -> str: ...


class SummaryLookup(Protocol):
    def head(self, session_id: str) -> StoredSummary | None: ...
    def reference(self, metadata: Mapping[str, object], *, session_id: str) -> str: ...
    def resolve(
        self, metadata: Mapping[str, object], *, session_id: str
    ) -> StoredSummary: ...


class CompactionReader(Protocol):
    def source_text(self, messages: Sequence[Message]) -> str: ...

    def window_starts(
        self, messages: tuple[Message, ...], projection: TurnProjection
    ) -> tuple[int, ...]: ...

    def summary_groups(
        self,
        groups: tuple[tuple[Message, ...], ...],
        snapshot: tuple[Message, ...],
    ) -> tuple[tuple[Message, ...], ...]: ...


# 历史 Output 的摘要 binding 记着 v1 服务名；记录已由迁移转成 v4，同一 reference 仍可解析。
COMPACTION_SUMMARIES = ServiceKey[SummaryLookup]("compaction.summaries.v2", binding_names=("compaction.summaries.v1",))
COMPACTION_READER = ServiceKey[CompactionReader]("compaction.reader.v1")
