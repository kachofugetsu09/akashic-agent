"""只追加按安装 ID 保存的包检查与换代取代事实，旧安装不猜测结果。"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from uuid import uuid4

from yoyo import step

from agent.migrations.context import current_migration_context
from agent.plugins import config_updates, update_rollback

__depends__ = {"20261111_01_patch_follows_preset"}


def upgrade(connection: sqlite3.Connection) -> None:
    path = current_migration_context().workspace / "runtime/plugin-reloads.sqlite3"
    if not path.exists():
        return
    with closing(sqlite3.connect(path)) as source, source:
        if update_rollback.plugin_update_schema_state(source) != "new":
            raise RuntimeError("安装决定迁移需要已知 input_ref schema")
        update_rollback.check_contract_restart_schema(source)
        config_updates.check_current_schema(source)
        tables = {row[0] for row in source.execute("SELECT name FROM sqlite_master")}
        if tables.intersection(update_rollback.DECISION_SCHEMA):
            update_rollback.check_decision_schema(source)
            return
        # 维护锁内先取得含 WAL 的 SQLite 备份，不在普通启动或读回执时改旧表。
        backup = path.with_name(f"{path.name}.before-update-decisions.{uuid4().hex}.bak")
        with closing(sqlite3.connect(backup)) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise RuntimeError("插件更新备份完整性检查失败")
        source.execute("BEGIN IMMEDIATE")
        for statement in update_rollback.DECISION_SCHEMA.values():
            source.execute(statement)
        update_rollback.check_decision_schema(source)
        if source.total_changes or source.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise RuntimeError("插件更新迁移改变了旧行或完整性检查失败")


steps = [step(upgrade, None)]
