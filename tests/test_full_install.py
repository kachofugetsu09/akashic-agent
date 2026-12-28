"""全量首装、离线交付与升级回归测试。"""
from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from agent.plugins.package_index import IndexPackage, PackageIndex
from agent.plugins.selection import PluginSelection
from scripts import first_install as first
from scripts import start
from scripts.akashic_release import activate, extra
from scripts.akashic_release.model import ReleasePaths

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_installed_pins_reads_complete_metadata_headers(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    site = runtime / "plugin-python-environments/env/.inprocess/.venv/lib/python3.14/site-packages"
    metadata = site / "protobuf-6.33.6.dist-info/METADATA"
    metadata.parent.mkdir(parents=True)
    record = {"plugin_id": "demo@local", "source_type": "installed", "python_environments": {"inprocess/": "env"}}
    (runtime / "plugin-stable.json").write_text(json.dumps({"inputs": {"demo": record}}), encoding="utf-8")
    headers = "Metadata-Version: 2.4\nName: protobuf\n" + "Classifier: Example\n" * 12
    metadata.write_text(headers + "Version: 6.33.6\n\nVersion: 0\n", encoding="utf-8")
    assert extra.installed_pins(tmp_path) == {"protobuf": ("6.33.6", "demo@local")}
    metadata.write_text(headers + "\nVersion: 0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="demo@local.*protobuf.*Version"):
        extra.installed_pins(tmp_path)
    assert extra.installed_pins(tmp_path, frozenset({"demo"})) == {}


def _index(
    names: tuple[str, ...] = ("alpha", "beta", "gone", "gamma"),
    note: str = "",
) -> PackageIndex:
    return PackageIndex(
        "sha",
        {},
        {name: IndexPackage(name, name, "one", (), (), (), 1) for name in names},
        note,
    )


def _setup(tmp_path: Path) -> tuple[ReleasePaths, Path, Path, Path]:
    paths = ReleasePaths(tmp_path)
    paths.create_layout()
    source = paths.source("ref")
    workspace = paths.state / "workspace"
    home = paths.state / "plugin-home"
    workspace.mkdir()
    home.mkdir()
    (source / "bundles").mkdir(parents=True)
    (source / "bundles/base.toml").write_text(
        'schema_version = 1\n[rows.alpha]\nplugin = "alpha@release"\n',
        encoding="utf-8",
    )
    (source / "bundles/absorbed.toml").write_text(
        'schema_version = 1\n[absorbed."gone@release"]\nprovider = "core"\n',
        encoding="utf-8",
    )
    (source / "distribution.json").write_text(
        '{"plugins": [], "source_commit": "ref"}',
        encoding="utf-8",
    )
    return paths, source, workspace, home


def _mark_installed(home: Path, *names: str, commit: str = "sha") -> None:
    for name in names:
        directory = home / "cache/release" / name
        (directory / commit).mkdir(parents=True, exist_ok=True)
        (directory / ".pointers.json").write_text(
            json.dumps({"stable": commit}),
            encoding="utf-8",
        )


def test_direct_docker_first_install_and_offline_restart(tmp_path: Path) -> None:
    """直接 Docker 空 Root 自动全量首装；提交后离线重启不再读 index，保留禁用与排除 absorbed。"""
    paths, source, workspace, home = _setup(tmp_path)
    patch_file = workspace / "bundle.patch.toml"
    patch_file.write_text(
        'schema_version = 1\n[rows.disabled]\nplugin = "beta@release"\ndisabled = true\n',
        encoding="utf-8",
    )
    selection = PluginSelection(workspace)
    selection.initialize()

    def plan(root: str | None) -> extra.ExtraResult:
        return extra.prepare_extra_inputs(
            workspace=workspace,
            plugins_home=home,
            source=source,
            mode="base",
            root_ref=root,
            options=extra.ExtraOptions(gaps_only=True),
            out=tmp_path / "out",
            run=Mock(),
        )

    idx = _index()
    heads = {name: "sha" for name in idx.packages}
    with (
        patch.object(first, "load_index", return_value=idx),
        patch.object(extra, "load_index", return_value=idx),
        patch.object(extra, "list_release_heads", return_value=heads),
        patch.object(extra, "fetch_commits"),
        patch.object(extra, "_produce", side_effect=lambda action, *_a, **_k: action.plugin_id),
    ):
        assert plan(None).targets == ("alpha@release", "gamma@release")
        patch_text = patch_file.read_text(encoding="utf-8")
        assert plan(None).targets == ("alpha@release", "gamma@release")
        assert patch_file.read_text(encoding="utf-8") == patch_text

    committed_ref = selection.commit((), expected_ref=None)
    _mark_installed(home, "alpha", "gamma")
    with (
        patch.object(first, "load_index", side_effect=AssertionError),
        patch.object(extra, "load_index", side_effect=AssertionError),
        patch.object(extra, "list_release_heads", side_effect=AssertionError),
    ):
        assert not plan(committed_ref).targets
        assert patch_file.read_text(encoding="utf-8") == patch_text

    assert "gone" not in patch_text
    assert tomllib.loads(patch_text)["rows"]["disabled"]["disabled"] is True


def test_headless_mode_keeps_preset_disabled_on_first_install(tmp_path: Path) -> None:
    """headless 等子模式在 preset 中禁用的插件不会被全量首装重新打开。"""
    paths, source, workspace, home = _setup(tmp_path)
    (source / "bundles/base.toml").write_text(
        'schema_version = 1\n'
        '[rows.alpha]\nplugin = "alpha@release"\n'
        '[rows.beta]\nplugin = "beta@release"\n',
        encoding="utf-8",
    )
    (source / "bundles/headless.toml").write_text(
        'schema_version = 1\n[rows.beta]\nplugin = "beta@release"\ndisabled = true\n',
        encoding="utf-8",
    )
    selection = PluginSelection(workspace)
    selection.initialize()

    idx = _index()
    heads = {name: "sha" for name in idx.packages}
    with (
        patch.object(first, "load_index", return_value=idx),
        patch.object(extra, "load_index", return_value=idx),
        patch.object(extra, "list_release_heads", return_value=heads),
        patch.object(extra, "fetch_commits"),
        patch.object(extra, "_produce", side_effect=lambda action, *_a, **_k: action.plugin_id),
    ):
        result = extra.prepare_extra_inputs(
            workspace=workspace,
            plugins_home=home,
            source=source,
            mode="headless",
            root_ref=None,
            options=extra.ExtraOptions(gaps_only=True),
            out=tmp_path / "out",
            run=Mock(),
        )

    assert result.targets == ("alpha@release", "gamma@release")
    enabled, _, _ = extra.composition_ids(source, "headless", workspace / "bundle.patch.toml")
    assert enabled == {"alpha@release", "gamma@release"}


def test_release_offline_first_install(tmp_path: Path) -> None:
    """正式发布离线首装从 --extra-inputs 旁注恢复完整包集合，不读取远端 index。"""
    paths, source, workspace, _home = _setup(tmp_path)
    inputs = tmp_path / "offline"
    inputs.mkdir()
    for name in _index().packages:
        (inputs / f"extra-{name}.json").write_text(
            json.dumps({"plugin_id": f"{name}@release", "target_commit": "sha"}),
            encoding="utf-8",
        )
    candidate = {
        key: "test"
        for key in (
            "AKASHIC_IMAGE",
            "AKASHIC_CONFIG",
            "AKASHIC_WORKSPACE",
            "AKASHIC_PLUGIN_HOME",
            "AKASHIC_RUNTIME_COMMIT",
            "AKASHIC_RUNTIME_TREE",
            "AKASHIC_UID",
            "AKASHIC_GID",
        )
    }
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    with patch.object(first, "load_index", side_effect=AssertionError):
        activate._first_install_extra(
            paths=paths,
            target="ref",
            current={},
            candidate=candidate,
            extra=extra.ExtraOptions(inputs=inputs),
            inputs_dir=tmp_path / "out",
            run=run,
        )

    command = run.call_args.args[0]
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--install-extra") + 1] == "alpha,beta,gamma"
    enabled, _, _ = extra.composition_ids(source, "base", workspace / "bundle.patch.toml")
    assert enabled == {"alpha@release", "beta@release", "gamma@release"}


def test_offline_heads_rejects_mismatched_sidecar(tmp_path: Path) -> None:
    """离线旁注文件名与声明的 plugin_id 不一致时直接报错拒绝。"""
    (tmp_path / "extra-wrong.json").write_text(
        json.dumps({"plugin_id": "alpha@release", "target_commit": "sha"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="离线插件身份与文件不符"):
        extra.offline_heads(tmp_path)


def test_release_online_first_install_and_reject_no_extra(tmp_path: Path) -> None:
    """正式发布在线首装走全量 index；空 Root 下 --no-extra 直接拒绝。"""
    paths, _source, _workspace, _home = _setup(tmp_path)
    out = tmp_path / "out"
    with (
        patch.object(first, "load_index", return_value=_index()),
        patch.object(activate, "prepare_extra_inputs", return_value=extra.ExtraResult((), ())) as pre,
        patch.object(activate, "_ensure_first_install") as ensure,
    ):
        activate._first_install_extra(
            paths=paths,
            target="ref",
            current={},
            candidate={"AKASHIC_IMAGE": "image"},
            extra=extra.ExtraOptions(),
            inputs_dir=out,
            run=Mock(),
        )

    assert pre.call_args.kwargs["options"].install_extra == ensure.call_args.kwargs["install_extra"] == (
        "alpha",
        "beta",
        "gamma",
    )
    assert (out / "profile.patch.toml").exists()

    env_file = tmp_path / "runtime.env"
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({"sourceCommit": "ref"}), encoding="utf-8")
    (paths.state / "config.toml").write_text("", encoding="utf-8")
    with (
        patch.object(activate, "release_environment", return_value={"AKASHIC_IMAGE": "image"}),
        patch.object(activate, "_require_free_port"),
        patch.object(activate, "_initialize_state"),
        patch.object(activate, "_verify_state_ready"),
        pytest.raises(ValueError, match="不支持 --no-extra"),
    ):
        activate.activate_release(
            paths=paths,
            manifest_path=manifest_file,
            environment_file=env_file,
            mise=tmp_path / "mise",
            run=Mock(),
            extra=extra.ExtraOptions(enabled=False),
        )


def test_start_retry_and_committed_restart(tmp_path: Path) -> None:
    """start.py：已有回执但未提交 Root 时继续重试首装并清理旧标记；提交后不再读 index，缺回执报错。"""
    paths, source, workspace, _home = _setup(tmp_path)
    selection = PluginSelection(workspace)
    selection.initialize()
    (workspace / "runtime/distribution-install.json").write_text("{}", encoding="utf-8")
    (paths.state / "startup.json").write_text('{"schema_version": 1, "source_commit": "ref"}', encoding="utf-8")
    (paths.state / "first-install.json").write_text('{"profile": "minimal"}', encoding="utf-8")
    (workspace / "runtime/first-install-pending.json").touch()

    prep = Mock()
    with patch.object(first, "load_index", return_value=_index()):
        start.prepare_install(prep, _PROJECT_ROOT, source, Path(sys.executable), paths.state, "repo")

    assert len(prep.run.call_args_list) == 2
    for call in prep.run.call_args_list:
        command = call.args[0]
        assert command[command.index("--install-extra") + 1] == "alpha,beta,gamma"
    assert not (paths.state / "first-install.json").exists()
    assert not (workspace / "runtime/first-install-pending.json").exists()

    selection.commit((), expected_ref=None)
    prep.reset_mock()
    patch_file = workspace / "bundle.patch.toml"
    patch_file.write_text(
        'schema_version = 1\n[rows.alpha]\nplugin = "alpha@release"\ndisabled = true\n',
        encoding="utf-8",
    )
    patch_text = patch_file.read_text(encoding="utf-8")

    with patch.object(first, "load_index", side_effect=AssertionError):
        start.prepare_install(prep, _PROJECT_ROOT, source, Path(sys.executable), paths.state, "repo")

    assert patch_file.read_text(encoding="utf-8") == patch_text
    assert len(prep.run.call_args_list) == 1
    assert "--install-extra" not in prep.run.call_args.args[0]

    (workspace / "runtime/distribution-install.json").unlink()
    with pytest.raises(RuntimeError, match="receipt"):
        start.prepare_install(prep, _PROJECT_ROOT, source, Path(sys.executable), paths.state, "repo")


def test_upgrade_does_not_reapply_first_install_and_preserves_disabled(tmp_path: Path) -> None:
    """已提交 Root 的常规升级不重算首装全量列表，不装未在选新增包，也不恢复显式禁用。"""
    paths, source, workspace, home = _setup(tmp_path)
    (workspace / "bundle.patch.toml").write_text(
        'schema_version = 1\n[rows.beta]\nplugin = "beta@release"\ndisabled = true\n',
        encoding="utf-8",
    )
    patch_text = (workspace / "bundle.patch.toml").read_text(encoding="utf-8")
    _mark_installed(home, "alpha", commit="old")
    selection = PluginSelection(workspace)
    selection.initialize()
    ref_input = selection.prepare(
        {
            "version": 6,
            "code": str(home / "cache/release/alpha/old"),
            "plugin_id": "alpha@release",
            "source_revision": "0" * 64,
            "config_revision": "1" * 64,
            "python_environments": {},
            "source_type": "installed",
            "data_dir": "plugin-data/alpha-release",
            "runtime": {"python_tag": "3.12", "binding_api": 3},
            "entrypoints": {},
        }
    )
    committed_ref = selection.commit((ref_input,), expected_ref=None)

    selected_map = {
        "alpha@release": extra.SelectedPackage("alpha@release", False, "repo", "old"),
    }
    with (
        patch.object(first, "load_index", side_effect=AssertionError),
        patch.object(extra, "load_index", side_effect=AssertionError),
        patch.object(extra, "read_selected", return_value=(committed_ref, selected_map)),
        patch.object(extra, "list_release_heads", return_value={"alpha": "new", "beta": "new", "delta": "new"}),
        patch.object(extra, "fetch_commits"),
        patch.object(extra, "_produce", side_effect=lambda action, *_a, **_k: (action.kind, action.plugin_id)),
    ):
        result = extra.prepare_extra_inputs(
            workspace=workspace,
            plugins_home=home,
            source=source,
            mode="base",
            root_ref=committed_ref,
            options=extra.ExtraOptions(repo="repo", gaps_only=False),
            out=tmp_path / "out",
            run=Mock(),
        )

    assert result.targets == (("upgrade", "alpha@release"),)
    assert (workspace / "bundle.patch.toml").read_text(encoding="utf-8") == patch_text


def test_stale_or_empty_index_rejected_without_writing_patch(tmp_path: Path) -> None:
    """缓存旧 index 或过滤 absorbed 后为空时明确报错且不写 patch。"""
    _paths, source, workspace, home = _setup(tmp_path)
    patch_file = workspace / "bundle.patch.toml"

    with (
        patch.object(first, "load_index", return_value=_index(note="stale")),
        pytest.raises(RuntimeError, match="最新"),
    ):
        first.first_install_packages(source=source, mode="base", repo="repo", home=home, patch=patch_file)
    assert not patch_file.exists()

    with (
        patch.object(first, "load_index", return_value=_index(names=("gone",))),
        pytest.raises(RuntimeError, match="没有找到可安装的官方插件"),
    ):
        first.first_install_packages(source=source, mode="base", repo="repo", home=home, patch=patch_file)
    assert not patch_file.exists()


@pytest.mark.parametrize(
    "cmd",
    [
        ["scripts/start.py"],
        ["scripts/akashic_release/cli.py", "install", "--source-checkout", "."],
    ],
)
@pytest.mark.parametrize(
    "flag",
    [
        ["--profile", "minimal"],
        ["--profile", "custom"],
        ["--profile", "web"],
        ["--groups", "abc"],
        ["--reselect"],
    ],
)
def test_removed_first_install_flags_rejected(cmd: list[str], flag: list[str]) -> None:
    """已删除的选装与重选参数应被 CLI 拒绝。"""
    result = subprocess.run(
        [sys.executable, "-S", *cmd, *flag],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_start_yes_flag_remains_accepted_for_compatibility() -> None:
    """start.py 保留隐藏 --yes 兼容非交互脚本。"""
    result = subprocess.run(
        [sys.executable, "-S", "scripts/start.py", "--yes", "--help"],
        cwd=_PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0


def test_runtime_verification_retries_missing_socket_and_requires_selected_preset() -> None:
    candidate = {"AKASHIC_CONTAINER_NAME": "test", "AKASHIC_CONFIG": "/config",
                 "AKASHIC_WORKSPACE": "/workspace", "AKASHIC_RUNTIME_CHECKOUT": str(_PROJECT_ROOT)}
    row = {"plugin_id": "ledger@release", "selected_ref": "ref", "input_ref": "ref",
           "state": "active", "fiber_state": "failed", "selected_distribution_source": None}
    status = {"preset": {"bundle": "base", "missing": []}, "selection_ref": "root",
              "plugins": [row], "selection_components": ["ref"]}
    run = Mock(side_effect=[subprocess.CompletedProcess([], 3, "", "not running"),
                            subprocess.CompletedProcess([], 0, json.dumps(status), "")])
    with patch.object(activate.time, "sleep"), pytest.raises(RuntimeError, match="ledger@release"):
        activate._verify_selected_runtime(candidate=candidate, root_ref="root", run=run)
    assert run.call_count == 2
    row["fiber_state"] = "active"
    live = activate._verify_selected_runtime(candidate=candidate, root_ref="root", run=Mock(
        return_value=subprocess.CompletedProcess([], 0, json.dumps(status), "")))
    assert live["active_selected"] == 1


def test_legacy_picker_marker_does_not_waive_online_migrations(tmp_path: Path) -> None:
    from agent.plugins.install import _reject_pending_migrations
    from bootstrap.init_workspace import init_workspace

    workspace = tmp_path / "workspace"
    _ = init_workspace(config_path=tmp_path / "config.toml", workspace=workspace)
    (workspace / "runtime/first-install-pending.json").touch()
    ledger = workspace / "migrations.sqlite3"
    before = ledger.read_bytes()
    with patch("agent.migrations.runner.pending_artifact_migrations", return_value=("pending",)):
        with pytest.raises(ValueError, match="在线安装不执行迁移"):
            _reject_pending_migrations(workspace, tmp_path, "sample", "release")
    assert ledger.read_bytes() == before
