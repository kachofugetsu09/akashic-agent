"""摘要与当前引用同事务发布；旧 generation 始终保留。"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Annotated, Literal, Self, TypeAlias, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


# 与 context.summary_indexes 同一规则：允许跳过未覆盖消息，但不能重排、重复或引用不存在的消息。
def _source_indexes(message_ids: tuple[str, ...], source_message_ids: tuple[str, ...]) -> tuple[int, ...]:
    positions = {identity: index for index, identity in enumerate(message_ids)}
    if not source_message_ids or any(identity not in positions for identity in source_message_ids):
        raise ValueError("摘要来源缺少实际消息")
    indexes = tuple(positions[identity] for identity in source_message_ids)
    if any(left >= right for left, right in zip(indexes, indexes[1:], strict=False)):
        raise ValueError("摘要来源必须按实际消息顺序排列且不能重复")
    return indexes


class _SummaryIdentity(BaseModel):
    """迁入摘要与新摘要共享的身份及来源。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    reference: Text
    session_id: Text
    generation: Annotated[int, Field(ge=1)]
    parent: Text | None
    source_message_ids: tuple[Text, ...] = Field(min_length=1)
    content: Text

    @model_validator(mode="after")
    def check_shared_identity(self) -> Self:
        if self.parent == self.reference:
            raise ValueError("摘要不能以自己为 parent")
        if len(set(self.source_message_ids)) != len(self.source_message_ids):
            raise ValueError("摘要来源消息不能重复")
        return self


class NativeSummaryRecordV1(_SummaryIdentity):
    """旧原生摘要记录；其覆盖范围同时充当模型输入范围。"""

    version: Literal[1] = 1
    model_call_ids: tuple[Text, ...] = Field(min_length=1)
    trigger: Literal["soft_limit", "context_overflow"]
    context_window: Annotated[int, Field(gt=0)]
    max_output_tokens: Annotated[int, Field(gt=0)]
    keep_recent_tokens: Annotated[int, Field(gt=0)]
    tokens_before: Annotated[int, Field(ge=0)]
    tokens_after: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def check_native_identity(self) -> Self:
        if (self.generation == 1) != (self.parent is None):
            raise ValueError("摘要首代必须没有 parent，后续代必须声明 parent")
        if len(set(self.model_call_ids)) != len(self.model_call_ids):
            raise ValueError("摘要模型调用不能重复")
        return self


class SummaryRecord(_SummaryIdentity):
    """一次单窗口压缩的覆盖范围、真实输入与生成条件。"""

    # v2 为连续前缀；v3 以消息身份累计覆盖，旧记录只读保留。
    version: Literal[2, 3] = 3
    # 空表示本代只重写父摘要（覆盖范围与父代相同）。
    summary_message_ids: tuple[Text, ...] = ()
    omitted_message_ids: tuple[Text, ...] = ()
    # 一次生成，加上过长时的一次缩写。
    model_call_ids: tuple[Text, ...] = Field(min_length=1, max_length=2)
    trigger: Literal["soft_limit", "context_overflow", "idle"]
    context_window: Annotated[int, Field(gt=0)]
    max_output_tokens: Annotated[int, Field(gt=0)]
    keep_recent_tokens: Annotated[int, Field(gt=0)]
    tokens_before: Annotated[int, Field(ge=0)]
    tokens_after: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def check_native_identity(self) -> Self:
        if (self.generation == 1) != (self.parent is None):
            raise ValueError("摘要首代必须没有 parent，后续代必须声明 parent")
        if len(set(self.summary_message_ids)) != len(self.summary_message_ids):
            raise ValueError("摘要模型输入消息不能重复")
        if len(set(self.omitted_message_ids)) != len(self.omitted_message_ids):
            raise ValueError("摘要省略消息不能重复")
        if set(self.summary_message_ids) & set(self.omitted_message_ids):
            raise ValueError("摘要模型输入与省略消息不能重叠")
        source = set(self.source_message_ids)
        summarized = set(self.summary_message_ids)
        omitted = set(self.omitted_message_ids)
        if not (summarized | omitted) <= source:
            raise ValueError("摘要分区包含覆盖范围外的消息")
        if (tuple(item for item in self.source_message_ids if item in summarized)
                != self.summary_message_ids
                or tuple(item for item in self.source_message_ids if item in omitted)
                != self.omitted_message_ids):
            raise ValueError("摘要分区顺序与覆盖范围不一致")
        if self.parent is None and len(self.source_message_ids) != len(summarized) + len(omitted):
            raise ValueError("首代摘要覆盖没有被模型输入与省略消息完整分区")
        return self


class LegacySummaryRow(BaseModel):
    """完整保留旧摘要账本的标量字段。"""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    session_key: str
    generation: int
    parent_generation: int
    created_at: str
    trigger: str
    summary_format_version: int
    summary: str
    source_ref: str
    source_plan_digest: str
    source_from_seq: int
    consolidated_through_seq: int
    source_message_ids_json: str
    retained_tail_json: str
    model_runtime_id: str
    model: str
    context_window: int
    threshold_tokens: int
    hard_input_tokens: int
    keep_recent_tokens: int
    tokens_before: int
    tokens_after: int
    summary_usage_json: str
    invalidated_at: str | None
    invalidated_reason: str | None


class LegacySummarySource(BaseModel):
    """不可变旧行及其内容摘要。"""

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, serialize_by_alias=True,
        validate_by_alias=True, validate_by_name=False,
    )
    legacy_schema: Literal["sessions.session_compactions.v1"] = Field(alias="schema")
    row: LegacySummaryRow
    sha256: Digest

    @model_validator(mode="after")
    def check_digest(self) -> Self:
        raw = json.dumps(
            self.row.model_dump(mode="json"), sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False,
        )
        if hashlib.sha256(raw.encode()).hexdigest() != self.sha256:
            raise ValueError("旧摘要 row digest 不匹配")
        return self


class ImportedSummaryRecord(_SummaryIdentity):
    """读取迁入摘要，不补造缺失的模型调用出处。"""

    version: Literal[0]
    legacy: LegacySummarySource

    @model_validator(mode="after")
    def check_legacy_projection(self) -> Self:
        row = self.legacy.row
        if (row.session_key != self.session_id or row.generation != self.generation
                or row.summary != self.content):
            raise ValueError("旧摘要投影与原始 row 不一致")
        if row.invalidated_at is not None or row.invalidated_reason is not None:
            raise ValueError("已失效的旧摘要不能成为可用记录")
        try:
            raw_ids = json.loads(row.source_message_ids_json)
        except json.JSONDecodeError as exc:
            raise ValueError("旧摘要 source_message_ids_json 损坏") from exc
        if not isinstance(raw_ids, list):
            raise ValueError("旧摘要 source_message_ids_json 无效")
        raw_items = cast(list[object], raw_ids)
        if not raw_items or any(not isinstance(item, str) or not item for item in raw_items):
            raise ValueError("旧摘要 source_message_ids_json 无效")
        own_ids = tuple(cast(list[str], raw_items))
        if len(own_ids) > len(self.source_message_ids) or self.source_message_ids[-len(own_ids):] != own_ids:
            raise ValueError("旧摘要来源不是累计来源的末尾")
        if self.parent is None and (row.parent_generation != 0 or own_ids != self.source_message_ids):
            raise ValueError("旧摘要根仍声明 parent generation")
        if self.parent is not None and row.parent_generation >= row.generation:
            raise ValueError("旧摘要 parent generation 无效")
        return self


StoredSummary: TypeAlias = SummaryRecord | NativeSummaryRecordV1 | ImportedSummaryRecord


def _check_lineage(
    record: StoredSummary,
    read: Callable[[str], StoredSummary | None],
    session_id: str,
    known: Callable[[str], StoredSummary | None] | None = None,
) -> StoredSummary:
    """核对完整父链，以及每代分区记录对新增覆盖的精确分区。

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
            generation_matches = (
                parent.generation == current.legacy.row.parent_generation
                if isinstance(current, ImportedSummaryRecord)
                else parent.generation + 1 == current.generation
            )
            parent_ids = set(parent.source_message_ids)
            inherited = (current.source_message_ids[:len(parent.source_message_ids)] if current.version < 3 else
                         tuple(identity for identity in current.source_message_ids if identity in parent_ids))
            if (not generation_matches
                    or len(parent.source_message_ids) > len(current.source_message_ids)
                    or inherited != parent.source_message_ids):
                raise ValueError("摘要父链的 generation 或累计来源不连续")
        if isinstance(current, SummaryRecord):
            parent_ids = set() if parent is None else set(parent.source_message_ids)
            added = tuple(identity for identity in current.source_message_ids if identity not in parent_ids)
            summarized = set(current.summary_message_ids)
            omitted = set(current.omitted_message_ids)
            if ((parent is None or added) and not summarized
                    or len(added) != len(summarized) + len(omitted)
                    or tuple(item for item in added if item in summarized) != current.summary_message_ids
                    or tuple(item for item in added if item in omitted) != current.omitted_message_ids):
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
        self, read: Callable[[str], StoredSummary | None],
        head: Callable[[str], StoredSummary | None],
    ):
        self._read = read
        self._head = head

    def head(self, session_id: str) -> StoredSummary | None:
        """读取当前已发布摘要；状态面板不取得发布或模型调用权限。"""
        return self._head(session_id)

    def reference(self, metadata: Mapping[str, object], *, session_id: str) -> str:
        """只核对 binding 归属并给出原始记录身份，不读取记录或父链。"""
        reference = SummaryRef.model_validate(dict(metadata))
        if reference.session_id != session_id:
            raise ValueError("摘要 binding 不属于当前 Session")
        return reference.record_ref

    def resolve(self, metadata: Mapping[str, object], *, session_id: str) -> StoredSummary:
        """只解析 binding 固定的原始记录；读取口已核对完整父链，这里不再逐代重读。"""
        record = self._read(self.reference(metadata, session_id=session_id))
        if record is None or record.session_id != session_id:
            raise ValueError("摘要 binding 没有对应 Session 的原始记录")
        return record


class SummaryRecords:
    """compaction 的唯一发布入口；调用者只能创建记录或读取已有内容。"""

    def __init__(self, state: OwnerStore):
        self._state = state

    def _read_record(self, reference: str) -> StoredSummary | None:
        row = self._state.read("summary:" + reference)
        if row is None:
            return None
        raw = json.dumps(json_value(row.value))
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("摘要记录必须是对象")
        record_value = cast(dict[str, object], value)
        version = record_value.get("version")
        if version == 0:
            record: StoredSummary = ImportedSummaryRecord.model_validate_json(raw)
        elif version == 1:
            record = NativeSummaryRecordV1.model_validate_json(raw)
        elif version in (2, 3):
            record = SummaryRecord.model_validate_json(raw)
        else:
            raise ValueError("摘要记录 version 无效")
        if record.reference != reference or row.version != 0:
            raise ValueError("摘要记录的身份或不可变版本损坏")
        return record

    def read(
        self, reference: str, *, known: Callable[[str], StoredSummary | None] | None = None,
    ) -> StoredSummary | None:
        record = self._read_record(reference)
        if record is None:
            return None
        # 读到的就是调用方已核对的那一代：记录不可变，内容一致即整条父链已核对过。
        trusted = None if known is None else known(reference)
        if trusted is not None and trusted == record:
            return record
        return _check_lineage(record, self._read_record, record.session_id, known)

    def head(
        self, session_id: str, *, known: Callable[[str], StoredSummary | None] | None = None,
    ) -> StoredSummary | None:
        row = self._state.read("head:" + session_id)
        if row is None:
            return None
        head = _Head.model_validate_json(json.dumps(json_value(row.value)))
        record = self.read(head.reference, known=known)
        if record is None or record.session_id != session_id:
            raise ValueError("摘要 head 没有对应 Session 的已发布记录")
        return record

    def read_head(
        self, session_id: str, *, known: tuple[int, StoredSummary] | None = None,
    ) -> tuple[int, StoredSummary] | None:
        """读取 head 行版本；known 版本一致时复用已核对记录，跳过完整父链核对。

        摘要记录只增且不可变，head 行版本随发布单调递增，版本一致即内容一致；
        新 head 只核对到 known 为止，新增的几代逐代核对。
        """
        row = self._state.read("head:" + session_id)
        if row is None:
            return None
        if known is not None and known[0] == row.version:
            return known
        record = self.head(session_id, known=None if known is None else {known[1].reference: known[1]}.get)
        assert record is not None
        return (row.version, record)

    async def publish(
        self, record: SummaryRecord, reader: MessageReader, *, parent: StoredSummary | None,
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
            parent_ids = set() if parent is None else set(parent.source_message_ids)
            if parent is not None and (len(record.source_message_ids) < len(parent.source_message_ids)
                    or tuple(identity for identity in record.source_message_ids
                             if identity in parent_ids) != parent.source_message_ids):
                raise ValueError("后续摘要不能撤回已有来源")

            _check_lineage(record, self._read_record, record.session_id, known)

            # 2. 源消息身份与顺序在同一 authority 的事务中校验；只读身份序列，不在写锁内解码整段正文。
            indexes = _source_indexes(reader.message_ids(), record.source_message_ids)
            if record.version == 2 and indexes != tuple(range(indexes[0], indexes[-1] + 1)):
                raise ValueError("v2 摘要来源必须连续")
            _ = tx.save("summary:" + record.reference,
                        cast(Mapping[str, object], record.model_dump(mode="json")), expected_version=None)
            key = "head:" + record.session_id
            previous = tx.read(key)
            _ = tx.save(key, {"reference": record.reference},
                        expected_version=None if previous is None else previous.version)
            if boundary is not None:
                _ = tx.append_prepared(boundary)
            return record

        return await self._state.transact_async(commit)
