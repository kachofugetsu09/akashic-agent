"""摘要与当前引用同事务发布；旧 generation 始终保留。"""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from plugins.context.contract import SummaryCoverage, extend_coverage
from plugins.ledger.contract import (
    MessageConflict,
    MessageReader,
    OwnerStore,
    OwnerTransaction,
    PreparedAppend,
)
from plugins.ledger.contract import json_value
from plugins.compaction.contract import (
    COMPACTION_SUMMARIES as COMPACTION_SUMMARIES,
)

Text = Annotated[str, Field(min_length=1)]

# v4 记录与 head 用新键；迁移前的 summary:/head: 记录原样保留，回退旧版本仍读得到。
SUMMARY_KEY = "summary4:"
HEAD_KEY = "head4:"


class SummaryRecord(BaseModel):
    """一代摘要：覆盖范围（边界 + 空洞）、本代真实输入与生成条件。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Literal[4] = 4
    reference: Text
    session_id: Text
    generation: Annotated[int, Field(ge=1)]
    parent: Text | None
    content: Text
    through_seq: Annotated[int, Field(ge=0)]
    anchor: Text
    count: Annotated[int, Field(ge=1)]
    holes: tuple[int, ...] = ()
    # 本代新增覆盖的分区：进入摘要请求的与放不下而省略的；空表示本代只重写父摘要。
    summary_message_ids: tuple[Text, ...] = ()
    omitted_message_ids: tuple[Text, ...] = ()
    # 迁入的更早格式没有模型调用出处：trigger 记为 imported，生成条件为 0。
    model_call_ids: tuple[Text, ...] = Field(default=(), max_length=2)
    trigger: Literal["soft_limit", "context_overflow", "idle", "imported"]
    context_window: Annotated[int, Field(ge=0)]
    max_output_tokens: Annotated[int, Field(ge=0)]
    keep_recent_tokens: Annotated[int, Field(ge=0)]
    tokens_before: Annotated[int, Field(ge=0)]
    tokens_after: Annotated[int, Field(ge=0)]
    _coverage: SummaryCoverage = PrivateAttr()

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.parent == self.reference:
            raise ValueError("摘要不能以自己为 parent")
        if self.trigger != "imported" and (self.generation == 1) != (self.parent is None):
            raise ValueError("摘要首代必须没有 parent，后续代必须声明 parent")
        if (self.trigger == "imported") == bool(self.model_call_ids):
            raise ValueError("只有迁入摘要可以没有模型调用出处")
        if self.trigger != "imported" and min(self.context_window, self.max_output_tokens, self.keep_recent_tokens) <= 0:
            raise ValueError("摘要生成条件必须为正")
        if len(set(self.model_call_ids)) != len(self.model_call_ids):
            raise ValueError("摘要模型调用不能重复")
        if len(set(self.summary_message_ids)) != len(self.summary_message_ids):
            raise ValueError("摘要模型输入消息不能重复")
        if len(set(self.omitted_message_ids)) != len(self.omitted_message_ids):
            raise ValueError("摘要省略消息不能重复")
        if set(self.summary_message_ids) & set(self.omitted_message_ids):
            raise ValueError("摘要模型输入与省略消息不能重叠")
        self._coverage = SummaryCoverage(self.through_seq, self.anchor, self.count, self.holes)
        return self

    @property
    def coverage(self) -> SummaryCoverage:
        return self._coverage


StoredSummary = SummaryRecord


def coverage_fields(coverage: SummaryCoverage) -> dict[str, object]:
    return {"through_seq": coverage.through_seq, "anchor": coverage.anchor,
            "count": coverage.count, "holes": coverage.holes}


def _check_lineage(
    record: SummaryRecord,
    read: Callable[[str], SummaryRecord | None],
    session_id: str,
    known: Callable[[str], SummaryRecord | None] | None = None,
) -> SummaryRecord:
    """核对完整父链：每代覆盖只扩大，新增条数恰好被本代模型输入与省略消息分区。

    记录不可变：known 给出的父代已核对过它自己往上的父链，这里仍核对当前一代与它的父子边，只是不再往上走。
    """
    current = record
    while True:
        trusted = None if current.parent is None or known is None else known(current.parent)
        if current.parent is None:
            parent = None
        else:
            parent = trusted if trusted is not None else read(current.parent)
            if parent is None or parent.session_id != session_id:
                raise ValueError("摘要父链缺失或跨 Session")
            generation_matches = (parent.generation < current.generation if current.trigger == "imported"
                                  else parent.generation + 1 == current.generation)
            if not generation_matches or not current.coverage.extends(parent.coverage):
                raise ValueError("摘要父链的 generation 或累计来源不连续")
        added = current.count - (0 if parent is None else parent.count)
        if ((parent is None or added) and not current.summary_message_ids
                or added != len(current.summary_message_ids) + len(current.omitted_message_ids)):
            raise ValueError("摘要本代覆盖没有被模型输入与省略消息完整分区")
        if parent is None or trusted is not None:
            return record
        current = parent


class _Head(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    reference: Text


class SummaryRef(BaseModel):
    """binding 中固定的摘要身份；不再复制 parent 或 generation。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    record_ref: Text
    session_id: Text


class SummaryLookup:
    """归档提供的窄读取口；不能发布摘要、推进 head 或启动模型。

    read 必须像 SummaryRecords.read 一样只返回已核对完整父链的记录。
    """

    def __init__(
        self, read: Callable[[str], SummaryRecord | None],
        head: Callable[[str], SummaryRecord | None],
    ):
        self._read = read
        self._head = head

    def head(self, session_id: str) -> SummaryRecord | None:
        """读取当前已发布摘要；状态面板不取得发布或模型调用权限。"""
        return self._head(session_id)

    def reference(self, metadata: Mapping[str, object], *, session_id: str) -> str:
        """只核对 binding 归属并给出原始记录身份，不读取记录或父链。"""
        reference = SummaryRef.model_validate(dict(metadata))
        if reference.session_id != session_id:
            raise ValueError("摘要 binding 不属于当前 Session")
        return reference.record_ref

    def resolve(self, metadata: Mapping[str, object], *, session_id: str) -> SummaryRecord:
        """只解析 binding 固定的原始记录；读取口已核对完整父链，这里不再逐代重读。"""
        record = self._read(self.reference(metadata, session_id=session_id))
        if record is None or record.session_id != session_id:
            raise ValueError("摘要 binding 没有对应 Session 的原始记录")
        return record


class SummaryRecords:
    """compaction 的唯一发布入口；调用者只能创建记录或读取已有内容。"""

    def __init__(self, state: OwnerStore):
        self._state = state

    def _read_record(self, reference: str) -> SummaryRecord | None:
        row = self._state.read(SUMMARY_KEY + reference)
        if row is None:
            return None
        record = SummaryRecord.model_validate_json(json.dumps(json_value(row.value)))
        if record.reference != reference or row.version != 0:
            raise ValueError("摘要记录的身份或不可变版本损坏")
        return record

    def read(
        self, reference: str, *, known: Callable[[str], SummaryRecord | None] | None = None,
    ) -> SummaryRecord | None:
        record = self._read_record(reference)
        if record is None:
            return None
        # 读到的就是调用方已核对的那一代：记录不可变，内容一致即整条父链已核对过。
        trusted = None if known is None else known(reference)
        if trusted is not None and trusted == record:
            return record
        return _check_lineage(record, self._read_record, record.session_id, known)

    def head(
        self, session_id: str, *, known: Callable[[str], SummaryRecord | None] | None = None,
    ) -> SummaryRecord | None:
        row = self._state.read(HEAD_KEY + session_id)
        if row is None:
            return None
        head = _Head.model_validate_json(json.dumps(json_value(row.value)))
        record = self.read(head.reference, known=known)
        if record is None or record.session_id != session_id:
            raise ValueError("摘要 head 没有对应 Session 的已发布记录")
        return record

    def read_head(
        self, session_id: str, *, known: tuple[int, SummaryRecord] | None = None,
    ) -> tuple[int, SummaryRecord] | None:
        """读取 head 行版本；known 版本一致时复用已核对记录，跳过完整父链核对。

        摘要记录只增且不可变，head 行版本随发布单调递增，版本一致即内容一致；
        新 head 只核对到 known 为止，新增的几代逐代核对。
        """
        row = self._state.read(HEAD_KEY + session_id)
        if row is None:
            return None
        if known is not None and known[0] == row.version:
            return known
        record = self.head(session_id, known=None if known is None else {known[1].reference: known[1]}.get)
        assert record is not None
        return (row.version, record)

    async def publish(
        self, record: SummaryRecord, reader: MessageReader, *, parent: SummaryRecord | None,
        boundary: PreparedAppend | None = None,
    ) -> SummaryRecord:
        """原子检查 parent 与精确消息覆盖，再只增摘要并推进本 Session 指针。"""
        self._state.check_access(reader)
        if boundary is not None and boundary.session_id != record.session_id:
            raise ValueError("压缩边界与摘要必须属于同一 Session")
        if reader.session_id != record.session_id:
            raise ValueError("摘要 reader 与记录必须属于同一 Session")

        def commit(tx: OwnerTransaction) -> SummaryRecord:
            # 1. 同一出处允许重放，不能改内容，也不能把 head 倒退到旧代。
            existing = self.read(record.reference)
            if existing is not None:
                if existing != record:
                    raise ValueError("同一摘要出处的内容发生漂移")
                return cast(SummaryRecord, existing)
            # parent 由调用方从已核对的 head 读出；写锁内只核对新增一代，不再逐代重走父链。
            known = None if parent is None else {parent.reference: parent}.get
            current = self.head(record.session_id, known=known)
            if current != parent:
                raise MessageConflict("摘要 parent 已被其他发布推进")
            generation = 1 if parent is None else parent.generation + 1
            reference = None if parent is None else parent.reference
            if record.generation != generation or record.parent != reference:
                raise ValueError("摘要 generation 与 parent 不连续")
            if parent is not None and not record.coverage.extends(parent.coverage):
                raise ValueError("后续摘要不能撤回已有来源")

            _check_lineage(record, self._read_record, record.session_id, known)

            # 2. 覆盖在同一 authority 的事务中按账本核对：只读父代窗口起点之后的 (seq, 身份)，
            # 再用边界身份与条数核对前缀；读取量与本代新增成正比，不随会话长度增长。
            coverage = record.coverage
            rows = reader.seq_ids(after_seq=-1 if parent is None else parent.coverage.window_after,
                                  through_seq=coverage.through_seq)
            expected = extend_coverage(None if parent is None else parent.coverage, rows,
                                       (*record.summary_message_ids, *record.omitted_message_ids))
            summarized, omitted = set(record.summary_message_ids), set(record.omitted_message_ids)
            if (expected != coverage
                    or tuple(identity for _, identity in rows if identity in summarized) != record.summary_message_ids
                    or tuple(identity for _, identity in rows if identity in omitted) != record.omitted_message_ids
                    or reader.covered_window(through_seq=coverage.through_seq, anchor=coverage.anchor,
                                             count=coverage.count, holes=coverage.holes) is None):
                raise ValueError("摘要覆盖与账本消息不一致")
            _ = tx.save(SUMMARY_KEY + record.reference,
                        cast(Mapping[str, object], record.model_dump(mode="json")), expected_version=None)
            key = HEAD_KEY + record.session_id
            previous = tx.read(key)
            _ = tx.save(key, {"reference": record.reference},
                        expected_version=None if previous is None else previous.version)
            if boundary is not None:
                _ = tx.append_prepared(boundary)
            return record

        return await self._state.transact_async(commit)
