"""回归测试：卸载已退出发行版的历史归属插件时，同步清理 distribution_adoption 且保护仍属发行版的插件。"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from agent.plugins.artifacts import ArtifactPointer, write_pointers
from agent.plugins.distribution_sources import DistributionSources, adoption_without, distribution_sources
from agent.plugins.files import encode_tree, tree_entries
from agent.plugins.install import finalize_uninstall_plugin
from agent.plugins.manager import PluginManager
from agent.plugins.manifest import workspace_plugin_data_dir
from agent.plugins.package_ops import Context, remove_many, remove_one
from agent.plugins.packages import InstalledPackage
from agent.plugins.python_environment import ENVIRONMENT_FILE
from agent.plugins.selection import PluginSelection
from agent.plugins.source_resolver import ResolvedPluginSource
from agent.plugins.static_manifest import load_static_plugin_manifest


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


def _seed_distribution(tmp_path: Path, *, builtin_names: tuple[str, ...] = ()) -> Path:
    dist = tmp_path / "dist"
    (dist / "sources").mkdir(parents=True)
    (dist / "bundles").mkdir(parents=True)
    (dist / "bundles" / "base.toml").write_text("schema_version = 1\n[rows]\n", encoding="utf-8")
    plugins_meta: list[dict[str, object]] = []
    for name in builtin_names:
        src = dist / "sources" / name
        src.mkdir(parents=True)
        (src / "plugin.py").write_text(
            f'api_version = 3\nname = "{name}"\nversion = "1.0.0"\ndesc = "builtin"\n'
            "async def apply(ctx):\n    return None\n",
            encoding="utf-8",
        )
        plugins_meta.append({"name": name, "source_path": f"sources/{name}", "environments": {}})
    (dist / "distribution.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "marketplace": "release",
                "source_commit": "e" * 40,
                "plugins": plugins_meta,
            }
        ),
        encoding="utf-8",
    )
    return dist


def test_offline_remove_many_finds_and_clears_retired_legacy_adoption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实入口 remove_many 能定位已退役历史归属包，清掉 adoption 与 cache 且保留其它条目。"""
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

    before = distribution_sources(workspace, plugins_home)
    assert before.legacy_ids == frozenset({"qq_channel@release", "qq_sender@release"})

    ctx = Context(
        workspace=workspace,
        config_path=tmp_path / "config.toml",
        repo="https://example.invalid/extra.git",
        online=False,
        marketplace="release",
    )
    outcomes = remove_many(ctx, ["qq_channel"])
    assert len(outcomes) == 1
    assert outcomes[0].result == "removed"
    assert not (plugins_home / "cache" / "release" / "qq_channel").exists()

    after_adoption = selection.adoption()
    assert after_adoption is not None
    assert [row["plugin_id"] for row in after_adoption["entries"]] == ["qq_sender@release"]  # type: ignore[index]
    after = distribution_sources(workspace, plugins_home)
    assert after.legacy_ids == frozenset({"qq_sender@release"})


def test_offline_remove_one_preserves_adoption_and_cache_for_distribution_owned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当前发行版仍自带的插件走离线 remove_one 只停用，不删 cache 也不清 adoption。"""
    workspace = tmp_path / "workspace"
    plugins_home = tmp_path / "plugin-home"
    workspace.mkdir()
    plugins_home.mkdir()
    dist = _seed_distribution(tmp_path, builtin_names=("keep_me",))
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_PLUGIN_DISTRIBUTION", str(dist))

    entry = _seed_adopted_plugin(workspace, plugins_home, name="keep_me")
    selection = _init_selection_with_adoption(workspace, [entry])

    ctx = Context(
        workspace=workspace,
        config_path=tmp_path / "config.toml",
        repo="https://example.invalid/extra.git",
        online=False,
        marketplace="release",
    )
    pkg = InstalledPackage(
        plugin_id="keep_me@release",
        name="keep_me",
        version="1.0.0",
        source="core",
        head="",
        selected=False,
    )
    outcome = remove_one(ctx, pkg)
    assert outcome.result == "removed"
    assert (plugins_home / "cache" / "release" / "keep_me").exists()
    assert selection.adoption() is not None
    assert [row["plugin_id"] for row in selection.adoption()["entries"]] == ["keep_me@release"]  # type: ignore[index]


@pytest.mark.asyncio
async def test_online_uninstall_public_clears_retired_and_preserves_distribution_owned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """直接经 _uninstall_public 覆盖退役（清归属+删 cache）与内置（保归属+保 cache）两条分支。"""
    workspace = tmp_path / "workspace"
    plugins_home = tmp_path / "plugin-home"
    workspace.mkdir()
    plugins_home.mkdir()
    dist = _seed_distribution(tmp_path, builtin_names=("keep_me",))
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_PLUGIN_DISTRIBUTION", str(dist))

    entry_retired = _seed_adopted_plugin(workspace, plugins_home, name="qq_channel")
    entry_owned = _seed_adopted_plugin(workspace, plugins_home, name="keep_me")
    selection = _init_selection_with_adoption(workspace, [entry_retired, entry_owned])

    manager = PluginManager.__new__(PluginManager)
    manager._workspace = workspace
    manager._selection = selection
    manager._active_generations = {}
    manager._draining_generations = {}
    manager._installed_cache_root = plugins_home / "cache"
    manager._distribution = DistributionSources(
        sources=(
            ResolvedPluginSource(
                plugin_name="keep_me",
                marketplace="release",
                plugin_root=dist / "sources" / "keep_me",
                source_type="builtin",
                distribution_source="e" * 40,
            ),
        ),
        root=dist,
    )
    op = MagicMock()
    op.committed = None
    manager._check_operation_commit = lambda: op  # type: ignore[method-assign]
    manager.require_installed_plugin = lambda plugin_id: None  # type: ignore[method-assign]
    manager._selection_for_plugin = lambda expected_ref, plugin_id, new_ref: ()  # type: ignore[method-assign]
    manager._notify_updates = lambda: None  # type: ignore[method-assign]

    # 1. 仍属发行版的插件：只停用，保留 adoption 与 cache
    acc_owned: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
    res_owned = await manager._uninstall_public("keep_me@release", accepted=acc_owned)
    assert res_owned["state"] == "disabled"
    assert (plugins_home / "cache" / "release" / "keep_me").exists()
    assert selection.adoption() is not None
    assert len(selection.adoption()["entries"]) == 2  # type: ignore[arg-type,index]

    # 2. 已退役的历史归属插件：清掉对应 adoption 条目并删 cache
    acc_retired: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
    res_retired = await manager._uninstall_public("qq_channel@release", accepted=acc_retired)
    assert res_retired["state"] == "removed"
    assert not (plugins_home / "cache" / "release" / "qq_channel").exists()
    assert selection.adoption() is not None
    assert [row["plugin_id"] for row in selection.adoption()["entries"]] == ["keep_me@release"]  # type: ignore[index]
    after = distribution_sources(workspace, plugins_home)
    assert after.legacy_ids == frozenset({"keep_me@release"})


def test_distribution_sources_skips_orphaned_missing_cache_when_not_selected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已被早期版本卸载删掉 cache、但 adoption 仍残留的未选中条目不再阻断 distribution_sources()。"""
    workspace = tmp_path / "workspace"
    plugins_home = tmp_path / "plugin-home"
    workspace.mkdir()
    plugins_home.mkdir()
    dist = _seed_distribution(tmp_path)
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_PLUGIN_DISTRIBUTION", str(dist))

    entry_a = _seed_adopted_plugin(workspace, plugins_home, name="qq_channel")
    entry_b = _seed_adopted_plugin(workspace, plugins_home, name="qq_sender")
    _ = _init_selection_with_adoption(workspace, [entry_a, entry_b])

    # 模拟旧版卸载已删掉 qq_channel 的 cache，但未清 adoption
    _ = finalize_uninstall_plugin("qq_channel@release", workspace=workspace, plugins_home=plugins_home)
    assert not (plugins_home / "cache" / "release" / "qq_channel").exists()

    resolved = distribution_sources(workspace, plugins_home)
    assert resolved.legacy_ids == frozenset({"qq_sender@release"})
    assert adoption_without(None, "qq_channel@release") is None
