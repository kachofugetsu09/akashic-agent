from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from agent.plugins.selection import SelectionConflictError
from scripts import install_plugin_distribution as deployment


class _JournalSnapshot:
    def __init__(self, *, plugin_id: str, base: Path, artifact: Path) -> None:
        self._owned = (plugin_id, base, artifact)

    def owns_installed_artifact(self, plugin_id: str, base: Path, artifact: Path) -> bool:
        return (plugin_id, base, artifact) == self._owned


def _journal(snapshot: _JournalSnapshot):
    class Journal:
        @staticmethod
        @contextmanager
        def inspect_existing(workspace: Path):
            del workspace
            yield snapshot

    return Journal


def test_upgrade_accepts_journal_owned_intermediate_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    plugins_home = tmp_path / "plugins"
    artifact = plugins_home / "cache" / "release" / "compaction" / ".artifacts" / "intermediate"
    snapshot = _JournalSnapshot(
        plugin_id="compaction@release", base=plugins_home / "cache" / "release" / "compaction",
        artifact=artifact,
    )
    monkeypatch.setattr(deployment, "ReloadJournal", _journal(snapshot))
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
    snapshot = _JournalSnapshot(
        plugin_id="other@release", base=plugins_home / "cache" / "release" / "other", artifact=artifact,
    )
    monkeypatch.setattr(deployment, "ReloadJournal", _journal(snapshot))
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
