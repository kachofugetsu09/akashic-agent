"""compaction 摘要覆盖从累计消息身份列表改为边界 + 空洞（v4），写到新键 summary4:/head4:。

旧格式每代都复制全部已覆盖身份，记录随会话增长（生产最大 1.1MB），每轮读取、核对与发布都按会话长度计费。
v4 只记 through_seq、边界身份、覆盖条数与边界前未覆盖的 seq。旧 summary:/head: 记录原样保留，回退旧版本仍可读。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from typing import cast

from yoyo import step

from agent.migrations.context import current_migration_context
from ledger_migrations.helpers.timing import measure

__depends__ = {"20261201_01_drop_generation_preparations"}

_OWNER = "plugin:compaction"
_OWNER_MATCH = "(owner = ? OR substr(owner, 1, ?) = ?)"
_OWNER_ARGS = (_OWNER, len(_OWNER) + 1, _OWNER + "@")
_KEEP = ("model_call_ids", "trigger", "context_window", "max_output_tokens", "keep_recent_tokens",
         "tokens_before", "tokens_after")
Record = dict[str, object]


# 会话内全部 (seq, 身份)，同一会话的多代共用。
def _session_rows(messages: sqlite3.Connection, cache: dict[str, list[tuple[int, str]]], session: str) -> list[tuple[int, str]]:
    rows = cache.get(session)
    if rows is None:
        rows = cache[session] = [(int(seq), str(identity)) for seq, identity in messages.execute(
            "SELECT seq, id FROM messages WHERE session_key=? ORDER BY seq", (session,))]
    return rows


# 1. 覆盖身份必须都还在账本里（已删会话的记录跳过）；2. 边界前未覆盖的 seq 成为空洞；
# 3. v0/v1 没有本代分区，本代新增即模型输入；4. 迁入的 v0 没有模型调用出处，记为 imported。
def _convert(old: Record, parent: Record | None, rows: list[tuple[int, str]]) -> Record | None:
    ids = cast(list[str], old["source_message_ids"])
    covered = frozenset(ids)
    seqs = {identity: seq for seq, identity in rows if identity in covered}
    if len(seqs) != len(covered):
        return None
    through = max(seqs.values())
    anchor = next(identity for identity, seq in seqs.items() if seq == through)
    holes = [seq for seq, identity in rows if seq < through and identity not in covered]
    version = old["version"]
    if version in (2, 3):
        summarized, omitted = old["summary_message_ids"], old["omitted_message_ids"]
    else:
        inherited = frozenset(() if parent is None else cast(list[str], parent["source_message_ids"]))
        summarized, omitted = [identity for identity in ids if identity not in inherited], []
    record: Record = {
        "version": 4, "reference": old["reference"], "session_id": old["session_id"],
        "generation": old["generation"], "parent": old["parent"], "content": old["content"],
        "through_seq": through, "anchor": anchor, "count": len(ids), "holes": holes,
        "summary_message_ids": summarized, "omitted_message_ids": omitted,
    }
    if version == 0:
        record.update({"model_call_ids": [], "trigger": "imported", "context_window": 0, "max_output_tokens": 0,
                       "keep_recent_tokens": 0, "tokens_before": 0, "tokens_after": 0})
    else:
        record.update({key: old[key] for key in _KEEP})
    return record


def _convert_owner(messages: sqlite3.Connection, owner: str) -> None:
    olds = {str(key)[len("summary:"):]: cast(Record, json.loads(value)) for key, value in messages.execute(
        "SELECT key, value FROM owner_records WHERE owner=? AND substr(key, 1, 8)='summary:'", (owner,))}
    converted: dict[str, Record | None] = {}
    cache: dict[str, list[tuple[int, str]]] = {}
    # 父代先转：父代 generation 总小于子代（v0 迁入链也是），按 generation 升序迭代，不递归。
    # 父代缺失或无法转换时后代都不转。
    for reference, old in sorted(olds.items(), key=lambda item: (cast(int, item[1]["generation"]), item[0])):
        parent_ref = cast(str | None, old["parent"])
        if parent_ref is not None and converted.get(parent_ref) is None:
            converted[reference] = None
            continue
        record = _convert(old, None if parent_ref is None else olds[parent_ref],
                          _session_rows(messages, cache, str(old["session_id"])))
        converted[reference] = record
        if record is not None:
            _ = messages.execute("INSERT OR IGNORE INTO owner_records (owner, key, version, value) VALUES (?, ?, 0, ?)",
                                 (owner, "summary4:" + reference, json.dumps(record, ensure_ascii=False)))
    # head 指向的记录无法转换（新增覆盖的消息已不在账本里）时退到最近一代可转换的祖先；整条链都不行就没有摘要。
    for key, value in messages.execute(
            "SELECT key, value FROM owner_records WHERE owner=? AND substr(key, 1, 5)='head:'", (owner,)).fetchall():
        current: str | None = str(json.loads(value)["reference"])
        seen: set[str] = set()
        while current is not None and converted.get(current) is None and current not in seen:
            seen.add(current)
            current = cast(str | None, olds[current]["parent"]) if current in olds else None
        if current in seen:
            current = None
        if current is not None:
            _ = messages.execute("INSERT OR IGNORE INTO owner_records (owner, key, version, value) VALUES (?, ?, 0, ?)",
                                 (owner, "head4:" + str(key)[len("head:"):], json.dumps({"reference": current})))


def upgrade(connection: sqlite3.Connection) -> None:
    path = current_migration_context().workspace / "sessions.db"
    if not path.exists():
        return
    with closing(sqlite3.connect(path)) as messages, messages:
        if messages.execute("SELECT 1 FROM sqlite_master WHERE name='owner_records'").fetchone() is None:
            return
        with measure("migration.summary_coverage"):
            owners = [str(owner) for (owner,) in messages.execute(
                f"SELECT DISTINCT owner FROM owner_records WHERE {_OWNER_MATCH}", _OWNER_ARGS)]
            for owner in owners:
                _convert_owner(messages, owner)


steps = [step(upgrade, None)]
