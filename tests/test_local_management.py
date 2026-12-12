"""独立测试：零业务插件启动后的本地插件管理口、main.py 接线、权限校验与 active turn 限制。"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from agent.config_models import Config
from agent.plugins.bundles import plugin_choices
from agent.plugins.install import install_git_plugin
from bootstrap.app import AppRuntime
from bootstrap.init_workspace import init_workspace
from bootstrap.local_management import _check_peer, _endpoint, request  # pyright: ignore[reportPrivateUsage]

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    plugins_home: Path,
    workspace: Path,
    extra_repo: Path | None = None,
) -> dict[str, str]:
    for key in (
        "AKASHIC_PLUGIN_DISTRIBUTION",
        "AKASHIC_EXTRA_PLUGIN_DIRS",
        "AKASHIC_PLUGIN_ROLLOUT_OWNER_TURN",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AKASHIC_PLUGIN_HOME", str(plugins_home))
    monkeypatch.setenv("AKASHIC_WORKSPACE", str(workspace))
    if extra_repo is not None:
        monkeypatch.setenv("AKASHIC_EXTRA_REPO", str(extra_repo))
    else:
        monkeypatch.delenv("AKASHIC_EXTRA_REPO", raising=False)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_REPO_ROOT), str(_REPO_ROOT / "sdk" / "python" / "src")]
    )
    return env


def _create_plugin_repo(root: Path, *, name: str = "sample") -> tuple[Path, str]:
    work = root / f"{name}-work"
    work.mkdir(parents=True)
    _ = (work / "plugin.py").write_text(
        "api_version = 3\n"
        f"name = {name!r}\n"
        'version = "1.0.0"\n'
        'desc = "local management test plugin"\n'
        "async def apply(ctx):\n"
        "    return None\n",
        encoding="utf-8",
    )
    git_env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root),
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    for cmd in (
        ["git", "init"],
        ["git", "config", "user.name", "test"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "."],
        ["git", "commit", "-m", "init"],
        ["git", "branch", f"release/{name}"],
    ):
        done = subprocess.run(cmd, cwd=work, capture_output=True, text=True, env=git_env)
        assert done.returncode == 0, done.stderr
    bare = root / f"{name}.git"
    done = subprocess.run(
        ["git", "clone", "--bare", str(work), str(bare)],
        capture_output=True,
        text=True,
        env=git_env,
    )
    assert done.returncode == 0, done.stderr
    sha = subprocess.check_output(
        ["git", "-C", str(bare), "rev-parse", f"release/{name}"],
        text=True,
        env=git_env,
    ).strip()
    return bare, sha


async def _run_cli(
    *args: str,
    env: dict[str, str],
    workspace: Path,
    config_path: Path,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        str(_REPO_ROOT / "main.py"),
        *args,
        "--workspace",
        str(workspace),
        "--config",
        str(config_path),
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=30.0)
    except TimeoutError:
        proc.kill()
        _ = await proc.wait()
        raise
    assert proc.returncode is not None
    return (
        proc.returncode,
        stdout_bytes.decode("utf-8", errors="replace"),
        stderr_bytes.decode("utf-8", errors="replace"),
    )


async def _wait_update_terminal(
    update_id: str,
    *,
    env: dict[str, str],
    workspace: Path,
    config_path: Path,
) -> dict[str, object]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15.0
    while True:
        code, out, err = await _run_cli(
            "plugin-status", update_id, env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        payload = cast(dict[str, object], json.loads(out))
        if payload.get("terminal") is True:
            return payload
        assert loop.time() < deadline, f"更新未在期限内结算: {payload}"
        await asyncio.sleep(0.05)


async def _wait_uninstalled(
    plugin_id: str,
    *,
    env: dict[str, str],
    workspace: Path,
    config_path: Path,
) -> dict[str, object]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 15.0
    while True:
        code, out, err = await _run_cli(
            "plugin-status", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        payload = cast(dict[str, object], json.loads(out))
        plugins = cast(list[dict[str, object]], payload["plugins"])
        row = next((item for item in plugins if item.get("plugin_id") == plugin_id), None)
        if (
            not payload["selection_components"]
            and (row is None or (not row["installed"] and not row["cache_exists"] and row["generation_id"] is None))
        ):
            return payload
        assert loop.time() < deadline, f"卸载未在期限内完成: {payload}"
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_zero_plugin_runtime_cli_lifecycle_on_same_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    config_path = workspace / "config.toml"
    plugins_home = tmp_path / "plugins-home"
    env = _clean_env(monkeypatch, plugins_home=plugins_home, workspace=workspace)
    bare_repo, sha = _create_plugin_repo(tmp_path / "repos", name="sample")
    _ = init_workspace(config_path=config_path, workspace=workspace)

    app = AppRuntime(Config(config_path, workspace), workspace)
    await app.start()
    try:
        assert app.core is not None
        root = app.core.plugin_manager.live_root
        assert root is not None

        sock = workspace / "runtime" / "operator" / "pkg.sock"
        assert sock.exists()
        assert sock.parent.stat().st_mode & 0o777 == 0o700
        assert sock.stat().st_mode & 0o777 == 0o600

        code, out, err = await _run_cli(
            "plugin-status", "--json", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        empty_status = cast(dict[str, object], json.loads(out))
        assert empty_status["plugins"] == []
        assert empty_status["selection_components"] == []

        code, out, err = await _run_cli(
            "plugin-prerequisites",
            "command:definitely_missing_cmd_localmgr",
            env=env,
            workspace=workspace,
            config_path=config_path,
        )
        assert code == 0, err
        assert json.loads(out) == {"unmet": ["command:definitely_missing_cmd_localmgr"]}

        update_id = "local-install-1"
        code, out, err = await _run_cli(
            "plugin-install",
            "--source",
            str(bare_repo),
            "--marketplace",
            "local",
            "--ref",
            sha,
            "--update-id",
            update_id,
            env=env,
            workspace=workspace,
            config_path=config_path,
        )
        assert code == 0, err
        terminal = await _wait_update_terminal(
            update_id, env=env, workspace=workspace, config_path=config_path
        )
        assert terminal["state"] == "active"
        assert app.core.plugin_manager.live_root is root

        code, out, err = await _run_cli(
            "plugin-status", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        plugins = cast(list[dict[str, object]], json.loads(out)["plugins"])
        assert len(plugins) == 1
        assert plugins[0]["plugin_id"] == "sample@local"
        assert plugins[0]["installed"] is True
        assert plugins[0]["enabled"] is True
        assert plugins[0]["fiber_state"] == "active"

        code, out, err = await _run_cli(
            "plugin-disable", "sample@local", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        assert json.loads(out)["publication_state"] == "disabled"

        code, out, err = await _run_cli(
            "plugin-enable", "sample@local", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        assert json.loads(out)["publication_state"] == "active"
        assert app.core.plugin_manager.live_root is root

        code, out, err = await _run_cli(
            "plugin-uninstall", "sample@local", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, err
        assert json.loads(out)["plugin_id"] == "sample@local"
        _ = await _wait_uninstalled(
            "sample@local", env=env, workspace=workspace, config_path=config_path
        )
        assert app.core.plugin_manager.live_root is root
    finally:
        await app.shutdown()

    assert not (workspace / "runtime" / "operator" / "pkg.sock").exists()
    code, _out, err = await _run_cli(
        "plugin-status", env=env, workspace=workspace, config_path=config_path
    )
    assert code == 3
    assert "没有可连接的本地插件管理端点" in err


@pytest.mark.asyncio
async def test_local_management_security_and_restart_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    config_path = workspace / "config.toml"
    plugins_home = tmp_path / "plugins-home"
    env = _clean_env(monkeypatch, plugins_home=plugins_home, workspace=workspace)
    _ = init_workspace(config_path=config_path, workspace=workspace)

    app = AppRuntime(Config(config_path, workspace), workspace)
    await app.start()
    try:
        assert app.core is not None
        operator_dir = workspace / "runtime" / "operator"
        operator_dir.chmod(0o755)
        try:
            with pytest.raises(PermissionError):
                _ = await asyncio.to_thread(request, workspace, "plugin-status")
            code, _out, _err = await _run_cli(
                "plugin-status", env=env, workspace=workspace, config_path=config_path
            )
            assert code == 1
            code, _out, _err = await _run_cli(
                "plugin-enable", "sample@local", env=env, workspace=workspace, config_path=config_path
            )
            assert code == 1
        finally:
            operator_dir.chmod(0o700)

        for bad_args in (("shell",), ("plugin-set-enabled", "sample@local", "invalid")):
            with pytest.raises(RuntimeError, match="未知管理命令或参数无效"):
                _ = await asyncio.to_thread(request, workspace, *bad_args)

        if hasattr(socket, "SO_PEERCRED"):
            class _ForeignPeer:
                def getsockopt(self, level: int, optname: int, buflen: int) -> bytes:
                    _ = level, optname, buflen
                    return struct.pack("iII", 9999, os.geteuid() + 1, 0)

            with pytest.raises(PermissionError, match="本地管理只接受实例运行用户"):
                _check_peer(cast(socket.socket, _ForeignPeer()))

        gate = app.core.restart_gate
        gate.prepare_stop("test-stop")
        try:
            with pytest.raises(RuntimeError, match="正在等待重启"):
                _ = await asyncio.to_thread(request, workspace, "plugin-status")
        finally:
            gate.abort("test-stop")

        assert (await asyncio.to_thread(request, workspace, "plugin-status"))["plugins"] == []

        idle_client = socket.socket(socket.AF_UNIX)
        idle_client.connect(str(_endpoint(workspace)))
        try:
            await asyncio.wait_for(app.shutdown(), timeout=5.0)
        finally:
            idle_client.close()
    finally:
        await app.shutdown()


@pytest.mark.asyncio
async def test_active_turn_restriction_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    config_path = workspace / "config.toml"
    plugins_home = tmp_path / "plugins-home"
    env = _clean_env(monkeypatch, plugins_home=plugins_home, workspace=workspace)
    bare_repo, sha = _create_plugin_repo(tmp_path / "repos", name="sample")
    _ = init_workspace(config_path=config_path, workspace=workspace)
    _ = install_git_plugin(
        workspace=workspace,
        source=str(bare_repo),
        marketplace="local",
        ref_name=sha,
        plugins_home=plugins_home,
    )

    turn_env = {**env, "AKASHIC_PLUGIN_ROLLOUT_OWNER_TURN": "turn-1"}
    for cmd in ("plugin-enable", "plugin-disable"):
        code, _out, err = await _run_cli(
            cmd, "sample@local", env=turn_env, workspace=workspace, config_path=config_path
        )
        assert code == 1
        assert "Core 内部维护动作" in err

    # 管理查询与设置启停不被当成 plugin-enable/disable 内部命令拒绝；无实例时返回 3。
    code, _out, _err = await _run_cli(
        "plugin-status", env=turn_env, workspace=workspace, config_path=config_path
    )
    assert code == 3

    code, _out, _err = await _run_cli(
        "plugin-disable", "sample@local", env=env, workspace=workspace, config_path=config_path
    )
    assert code == 0
    assert plugin_choices(workspace)["sample@local"] is False

    code, _out, _err = await _run_cli(
        "plugin-enable", "sample@local", env=env, workspace=workspace, config_path=config_path
    )
    assert code == 0
    assert plugin_choices(workspace)["sample@local"] is True


@pytest.mark.asyncio
async def test_pkg_install_and_remove_against_zero_plugin_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    config_path = workspace / "config.toml"
    plugins_home = tmp_path / "plugins-home"
    bare_repo, _sha = _create_plugin_repo(tmp_path / "repos", name="sample")
    env = _clean_env(
        monkeypatch, plugins_home=plugins_home, workspace=workspace, extra_repo=bare_repo
    )
    _ = init_workspace(config_path=config_path, workspace=workspace)

    app = AppRuntime(Config(config_path, workspace), workspace)
    await app.start()
    try:
        assert app.core is not None
        root = app.core.plugin_manager.live_root
        assert root is not None

        code, out, err = await _run_cli(
            "pkg", "install", "sample", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, out + err
        status = await asyncio.to_thread(request, workspace, "plugin-status")
        plugins = cast(list[dict[str, object]], status["plugins"])
        assert len(plugins) == 1
        assert plugins[0]["plugin_id"] == "sample@release"
        assert plugins[0]["fiber_state"] == "active"
        assert app.core.plugin_manager.live_root is root

        code, out, err = await _run_cli(
            "pkg", "remove", "sample", env=env, workspace=workspace, config_path=config_path
        )
        assert code == 0, out + err
        after = await asyncio.to_thread(request, workspace, "plugin-status")
        assert after["selection_components"] == []
        assert not any(
            item["installed"] or item["cache_exists"] or item["generation_id"]
            for item in cast(list[dict[str, object]], after["plugins"])
        )
        assert app.core.plugin_manager.live_root is root
    finally:
        await app.shutdown()
