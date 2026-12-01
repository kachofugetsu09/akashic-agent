"""删除 #1165 之后已无读者的生成准备记录（plugin:*:generation 下带 attempts/request_keys 的 v3 记录）。

这些记录保存每次生成的完整请求与材料，2026-10 起不再写入也不再读取；只删这一种形态，其余 owner 记录不动。
空间进入空闲页供后续写入复用，文件收缩需要停机 VACUUM，不在迁移里做。
"""
from __future__ import annotations

import sqlite3
from contextlib import closing

from yoyo import step

from agent.migrations.context import current_migration_context
from ledger_migrations.helpers.timing import measure

__depends__ = {"20261019_01_working_directory_owner"}

_SUFFIX = ":generation"
# 只认 #1165 删除的 ReAct writer 的完整形态（v3 + 全部必需字段），其他插件在 generation 作用域的记录不动。
_PREDICATE = (
    "substr(owner, 1, 7) = 'plugin:' AND substr(owner, -?) = ? "
    "AND json_valid(value) AND json_extract(value, '$.version') = 3 "
    "AND json_type(value, '$.attempts') IS NOT NULL AND json_type(value, '$.request_keys') IS NOT NULL "
    "AND json_type(value, '$.base_seq') = 'integer' AND json_type(value, '$.output_id') = 'text' "
    "AND json_type(value, '$.binding_id') = 'text'"
)


def upgrade(connection: sqlite3.Connection) -> None:
    path = current_migration_context().workspace / "sessions.db"
    if not path.exists():
        return
    with closing(sqlite3.connect(path)) as messages, messages:
        if messages.execute("SELECT 1 FROM sqlite_master WHERE name='owner_records'").fetchone() is None:
            return
        with measure("migration.drop_generation_preparations"):
            _ = messages.execute(f"DELETE FROM owner_records WHERE {_PREDICATE}", (len(_SUFFIX), _SUFFIX))


steps = [step(upgrade, None)]
