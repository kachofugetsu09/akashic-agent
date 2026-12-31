from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from agent.plugins.artifacts import ArtifactPointer
from agent.plugins.reload_journal import ReloadJournal
from agent.plugins.selection import SelectionConflictError
from scripts import install_plugin_distribution as deployment


def _install(journal: ReloadJournal, base: Path, name: str, *, commit: bool = True) -> None:
    journal.arm_update(update_id=name, plugin_id="compaction@release", plugin_base=base,
                       previous=None, candidate=ArtifactPointer(f".artifacts/{name}"), previous_enabled=True)
    if commit:
        journal.commit_update(name)


def _previous_journal(workspace: Path, base: Path) -> Path:
    journal = ReloadJournal(workspace)
    _install(journal, base, "old")
    _install(journal, base, "intermediate")
    _install(journal, base, "pending", commit=False)
    with closing(sqlite3.connect(journal.path)) as conn:
        conn.executescript("DROP TABLE plugin_package_checks; DROP TABLE plugin_update_observations; "
                           "DROP INDEX plugin_update_input;")
    return journal.path


def test_pre_migration_ownership_is_read_only_and_exact(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    base = tmp_path / "base"
    path = _previous_journal(workspace, base)
    before = path.read_bytes()
    owns = ReloadJournal.owns_installed_artifact
    code = base / ".artifacts/intermediate"
    assert owns(workspace, "compaction@release", base, code)
    assert not owns(workspace, "compaction@release", base, base / ".artifacts/old")
    assert not owns(workspace, "compaction@release", base, base / ".artifacts/pending")
    assert not owns(workspace, "other@release", base, code)
    assert not owns(workspace, "compaction@release", tmp_path, code)
    with pytest.raises(RuntimeError, match="plugin_package_checks"):
        with ReloadJournal.inspect_existing(workspace):
            pytest.fail("普通读取不能放行未迁移的账本")
    assert path.read_bytes() == before


@pytest.mark.parametrize("statement", [
    "CREATE TABLE plugin_update_observations (id TEXT)",
    "CREATE INDEX plugin_update_input ON plugin_updates(input_ref)",
    "DROP INDEX plugin_update_active",
])
def test_ownership_rejects_partial_schema(tmp_path: Path, statement: str) -> None:
    path = _previous_journal(tmp_path, tmp_path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(statement)
    with pytest.raises(RuntimeError, match="plugin_package_checks|schema"):
        ReloadJournal.owns_installed_artifact(tmp_path, "compaction@release", tmp_path,
                                               tmp_path / ".artifacts/intermediate")


def test_upgrade_accepts_journal_owned_intermediate_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    plugins_home = tmp_path / "plugins"
    artifact = plugins_home / "cache" / "release" / "compaction" / ".artifacts" / "intermediate"
    _install(ReloadJournal(tmp_path / "workspace"), artifact.parents[1], "intermediate")
    monkeypatch.setattr(deployment, "_provenance", lambda path: {"commit": path.name})
    monkeypatch.setattr(deployment, "_git", lambda *args: "intermediate-commit")

    deployment._check_upgrade_artifact(
        workspace=tmp_path / "workspace", plugins_home=plugins_home, plugin_id="compaction@release",
        old_code=tmp_path / "selected", artifact=artifact, current_code="intermediate-code",
        current_source={"commit": "intermediate"}, target_code="target-code", commit="target-commit",
    )


def test_upgrade_rejects_unowned_intermediate_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    plugins_home = tmp_path / "plugins"
    artifact = plugins_home / "cache" / "release" / "compaction" / ".artifacts" / "intermediate"
    _install(ReloadJournal(tmp_path / "workspace"), artifact.parents[1], "unrelated")
    monkeypatch.setattr(deployment, "_provenance", lambda path: {"commit": path.name})
    monkeypatch.setattr(deployment, "_git", lambda *args: "intermediate-commit")

    with pytest.raises(SelectionConflictError, match="selection/cache"):
        deployment._check_upgrade_artifact(
            workspace=tmp_path / "workspace", plugins_home=plugins_home, plugin_id="compaction@release",
            old_code=tmp_path / "selected", artifact=artifact, current_code="intermediate-code",
            current_source={"commit": "intermediate"}, target_code="target-code", commit="target-commit",
        )


def test_upgrade_accepts_exact_target_without_journal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    artifact = tmp_path / "plugins/cache/release/compaction/.artifacts/target"
    monkeypatch.setattr(deployment, "_provenance", lambda path: {"commit": path.name})
    monkeypatch.setattr(deployment, "_git", lambda *args: "target-commit")

    deployment._check_upgrade_artifact(
        workspace=tmp_path / "workspace", plugins_home=tmp_path / "plugins", plugin_id="compaction@release",
        old_code=tmp_path / "selected", artifact=artifact, current_code="target-code",
        current_source={"commit": "target"}, target_code="target-code", commit="target-commit",
    )
