"""回归测试：卸载已退出发行版的历史归属插件时，必须同步清理 distribution_adoption 条目。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent.plugins.artifacts import ArtifactPointer, write_pointers
from agent.plugins.distribution_sources import adoption_without, distribution_sources
from agent.plugins.install import finalize_uninstall_plugin
from agent.plugins.manager import PluginManager
from agent.plugins.manifest import workspace_plugin_data_dir
from agent.plugins.package_ops import Context, remove_one
from agent.plugins.packages import InstalledPackage
from agent.plugins.selection import PluginSelection
from agent.plugins.static_manifest import load_static_plugin_manifest
from agent.plugins.files import encode_tree, tree_entries
from agent.plugins.python_environment import ENVIRONMENT_FILE


def _seed_adopted_plugin(
    workspace: Path,
    plugins_home: Path,
    *,
    name: str,
    marketplace: str = "release",
) -> dict[str, object]:
    """在 plugins_home/cache 构造一个通过 distribution_sources 完整校验的历史归属插件。"""
    plugin_id = f"{name}@{marketplace}"
    base = plugins_home / "cache" / marketplace / name
    artifact = base / ".artifacts" / "1.0.0-deadbeef"
    artifact.mkdir(parents=True)
    (artifact / "plugin.py").write_text(
        f'api_version = 3\nname = "{name}"\nversion = "1.0.0"\ndesc = "legacy"\n'
        "async def apply(ctx):\n    return None\n",
        encoding="utf-8",
    )
    commit_sha = "a" * 40
    (artifact / ".git").mkdir()
    (artifact / ".git" / "HEAD").write_text(commit_sha + "\n", encoding="utf-8")
    (artifact / ".akashic-source.json").write_text(
        json.dumps({"commit": commit_sha, "path": f"plugins/{name}"}),
        encoding="utf-8",
    )
    rel_pointer = ".artifacts/1.0.0-deadbeef"
    ptr = ArtifactPointer(path=rel_pointer)
    write_pointers(base, stable=ptr, latest=ptr)
    data_dir = workspace_plugin_data_dir(workspace, name, marketplace)
    data_dir.mkdir(parents=True, exist_ok=True)
    identity = load_static_plugin_manifest(artifact)
    code_sha = hashlib.sha256(
        encode_tree(tree_entries(artifact, exclude=frozenset({".venv", "node_modules", ENVIRONMENT_FILE})))
    ).hexdigest()
    return {
        "plugin_id": plugin_id,
        "component_ref": "b" * 64,
        "data_dir": data_dir.relative_to(workspace).as_posix(),
        "artifact_pointer": rel_pointer,
        "manifest_digest": identity.identity_digest,
        "source_revision": commit_sha,
        "code_sha256": code_sha,
        "source_commit": commit_sha,
        "source_path": f"plugins/{name}",
        "evidence_sha256": "f" * 64,
    }


def _init_selection_with_adoption(workspace: Path, entries: list[dict[str, object]]) -> PluginSelection:
    selection = PluginSelection(workspace)
    selection.initialize()
    record = {
        "schema_version": 1,
        "base_root_ref": "c" * 64,
        "plan_sha256": "d" * 64,
        "distribution_source_commit": "e" * 40,
        "entries": entries,
    }
    _ = selection.commit((), expected_ref=None, distribution_adoption=record)
    return selection


def _seed_distribution(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "sources").mkdir(parents=True)
    (dist / "bundles").mkdir(parents=True)
    (dist / "bundles" / "base.toml").write_text("schema_version = 1\n[rows]\n", encoding="utf-8")
    (dist / "distribution.json").write_text(
        json.dumps({"schema_version": 1, "marketplace": "release", "source_commit": "e" * 40, "plugins": []}),
        encoding="utf-8",
    )
    return dist


def test_offline_remove_one_clears_distribution_adoption_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    plugins_home = tmp_path / "plugin-home"
    workspace.mkdir()
    plugins_home.mkdir()
    dist = _seed_distribution(tmp_path)
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_PLUGIN_DISTRIBUTION", str(dist))

    entry_a = _seed_adopted_plugin(workspace, plugins_home, name="qq_channel")
    entry_b = _seed_adopted_plugin(workspace, plugins_home, name="qq_sender")
    selection = _init_selection_with_adoption(workspace, [entry_a, entry_b])

    # 卸载前两个历史归属均通过校验
    before = distribution_sources(workspace, plugins_home)
    assert before.legacy_ids == frozenset({"qq_channel@release", "qq_sender@release"})

    ctx = Context(
        workspace=workspace,
        config_path=tmp_path / "config.toml",
        repo="https://example.invalid/extra.git",
        online=False,
        marketplace="release",
    )
    pkg = InstalledPackage(
        plugin_id="qq_channel@release",
        name="qq_channel",
        version="1.0.0",
        source="git:legacy",
        head="a" * 12,
        selected=False,
    )
    outcome = remove_one(ctx, pkg)
    assert outcome.result == "removed"
    assert not (plugins_home / "cache" / "release" / "qq_channel").exists()

    # qq_channel@release 归属条目已被清除，qq_sender@release 保留，distribution_sources 不再报 pointer 缺失
    after_adoption = selection.adoption()
    assert after_adoption is not None
    assert [row["plugin_id"] for row in after_adoption["entries"]] == ["qq_sender@release"]  # type: ignore[index]
    after = distribution_sources(workspace, plugins_home)
    assert after.legacy_ids == frozenset({"qq_sender@release"})


@pytest.mark.asyncio
async def test_online_deactivate_with_clear_adoption_removes_entry_before_cache_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    plugins_home = tmp_path / "plugin-home"
    workspace.mkdir()
    plugins_home.mkdir()
    dist = _seed_distribution(tmp_path)
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_PLUGIN_DISTRIBUTION", str(dist))

    entry = _seed_adopted_plugin(workspace, plugins_home, name="qq_channel")
    selection = _init_selection_with_adoption(workspace, [entry])

    manager = PluginManager.__new__(PluginManager)
    manager._workspace = workspace
    manager._selection = selection
    manager._active_generations = {}
    op = MagicMock()
    op.committed = None
    manager._check_operation_commit = lambda: op  # type: ignore[method-assign]
    manager._selection_for_plugin = lambda expected_ref, plugin_id, new_ref: ()  # type: ignore[method-assign]

    _ = await manager._deactivate_plugin("qq_channel@release", clear_adoption=True)
    _ = finalize_uninstall_plugin("qq_channel@release", workspace=workspace, plugins_home=plugins_home)

    assert selection.adoption() is None
    assert adoption_without(None, "qq_channel@release") is None
    # 卸载完最后一个历史归属包后，distribution_sources 校验正常通过
    after = distribution_sources(workspace, plugins_home)
    assert after.legacy_ids == frozenset()
