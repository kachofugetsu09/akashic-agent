"""真实 Git、CLI、管理口和宿主。延后交还客户端的真实回包，不替换决策或落盘。"""
import asyncio
import json
import os
import sqlite3
import subprocess
import threading
from contextlib import closing, nullcontext

import pytest

from agent.config_models import Config
from agent.plugins import package_ops as ops
from agent.plugins.manifest import workspace_plugin_data_dir
from agent.plugins.package_move import move_many
from agent.plugins.prerequisites import installed_head, load_declared, load_disabled
from bootstrap.app import AppRuntime
from bootstrap.local_management import _endpoint, request
from bootstrap.workspace_lock import PluginPublicationLock, WorkspaceMaintenanceLock
from tests.test_local_management import _run_cli
from tests.test_plugin_fresh_root import module
from tests.test_plugin_install import _commit
from tests.test_plugin_pkg_receipts import prepare
from tests.test_plugin_uninstall_root_drain import status_for

OWNER = "sample@release"
ABSENT = "command:absent-in-package-tests"


def publish_index(repo, need):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    head = git("rev-parse", "release/sample")
    if "index" in git("branch", "--list", "index"):
        git("switch", "index")
    else:
        git("switch", "--orphan", "index")
    (repo / "index.json").write_text(json.dumps({
        "schema_version": 1,
        "groups": {"lab": {"title": "Lab", "description": "", "required": False, "members": ["sample"]}},
        "packages": {"sample": {"group": "lab", "desc": "", "requires": [], "needs": [need],
                                "images": [], "size_bytes": 1000}},
    }))
    _commit(repo)
    index = git("rev-parse", "HEAD")
    git("switch", "release/sample")
    return head, index


@pytest.mark.parametrize("need", ["command:sh", ABSENT])
async def test_offline_install_has_the_same_decision_and_boot_receipt(tmp_path, monkeypatch, need):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample").replace("1.0.0", "2"))
    head, _ = publish_index(tmp_path / "source", need)
    code, out, err = await _run_cli("pkg", "upgrade", "sample", "--json",
                                    env=env, workspace=ws, config_path=config)
    assert code == 0, out + err
    result, = json.loads(out)
    assert result["landed"] and result["result"] == "upgraded" and not result["notification"]
    assert bool(result["disabled_reason"]) == (need == ABSENT)
    assert load_declared(ws) == ({OWNER: ([need], head)}, None)
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        host = app.core.plugin_manager
        status = host.read_update(result["update_id"])
        assert status.disabled_reason == result["disabled_reason"]
        if need == ABSENT:
            assert host.generation(OWNER) is None and status.state == "superseded"
            assert load_disabled(ws)[0][OWNER]["head"] == head
        else:
            assert host.generation(OWNER).instance.version == "2" and status.state == "active"
            assert load_disabled(ws) == ({}, None)
    finally:
        await app.shutdown()
    if need != ABSENT:
        code, out, err = await _run_cli("pkg", "remove", "sample", "--json",
                                        env=env, workspace=ws, config_path=config)
        assert code == 0, out + err
        boot = AppRuntime(Config(config, ws), ws)
        await boot.start()
        try:
            assert boot.core.plugin_manager.read_update(result["update_id"]).state == "superseded"
        finally:
            await boot.shutdown()


@pytest.mark.parametrize("owner", ["workspace", "publication"])
async def test_missing_socket_is_not_permission_to_change_offline_choice(tmp_path, monkeypatch, owner):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample") + "\nNEW=True\n")
    lock = WorkspaceMaintenanceLock(ws) if owner == "workspace" else PluginPublicationLock(tmp_path / "home")
    before = (ws / "bundle.patch.toml").read_bytes()
    lock.acquire()
    try:
        code, out, err = await _run_cli("plugin-disable", OWNER, env=env, workspace=ws, config_path=config)
        assert code == 1 and "owner" in out + err
        assert (ws / "bundle.patch.toml").read_bytes() == before
    finally:
        lock.release()


@pytest.mark.parametrize("fail", [True, False])
async def test_switch_source_preserves_landed_data_and_host_decision(tmp_path, monkeypatch, fail):
    source = module("sample").replace("1.0.0", "2")
    if fail:
        source += '\nraise RuntimeError("cannot import")\n'
    ws, config, _ = prepare(tmp_path, monkeypatch, module("sample"), source)
    repo = tmp_path / "source"
    publish_index(repo, "command:sh" if fail else ABSENT)
    old = workspace_plugin_data_dir(ws, "sample", "release")
    new = workspace_plugin_data_dir(ws, "sample", "other")
    (old / "data").write_text("keep")
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        ctx = ops.Context(ws, config, str(repo), True, 10, "other", False)
        result, = await asyncio.to_thread(move_many, ctx, [OWNER])
        assert result.landed and result.update_id
        status = app.core.plugin_manager.read_update(result.update_id)
        assert status.plugin_id == "sample@other"
        assert (new / "data").read_text() == (old / "data").read_text() == "keep"
        if fail:
            assert result.result == status.state == "failed" and "cannot import" in status.error
        else:
            assert result.result == "installed" and result.disabled_reason == status.disabled_reason
            assert "未启用" in result.detail and status.state == "superseded"
    finally:
        await app.shutdown()


async def test_failed_declaration_cannot_be_bypassed_by_immediate_enable(tmp_path, monkeypatch):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample").replace("1.0.0", "2"))
    head, _ = publish_index(tmp_path / "source", ABSENT)
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    host = app.core.plugin_manager
    try:
        path = ws / "runtime/declared-needs.json.lock"
        path.mkdir()
        code, out, err = await _run_cli("pkg", "upgrade", "sample", "--json",
                                        env=env, workspace=ws, config_path=config)
        assert code == 1, out + err
        result, = json.loads(out)
        identity = result["update_id"]
        assert result["result"] == "failed" and host.reload_journal.update(identity).phase == "armed"
        assert installed_head(tmp_path / "home", OWNER) == head
        with pytest.raises(IsADirectoryError):
            await host.set_plugin_enabled(OWNER, True)
        assert not status_for(host, OWNER)["enabled"]
        path.rmdir()
        with pytest.raises(ValueError, match="absent-in-package-tests"):
            await host.set_plugin_enabled(OWNER, True)
        assert load_declared(ws) == ({OWNER: ([ABSENT], head)}, None)
        assert load_disabled(ws)[0][OWNER]["head"] == head
        status = host.read_update(identity)
        assert status.landed and status.state == "failed" and status.disabled_reason and status.error
        assert not status_for(host, OWNER)["enabled"]
        await host.set_plugin_enabled(OWNER, False)
        assert host.generation(OWNER) is None
    finally:
        await app.shutdown()


@pytest.mark.parametrize("client", ["0", "0.05", "5", "disconnect"])
async def test_host_disables_before_import_even_if_client_leaves(tmp_path, monkeypatch, client):
    marker = tmp_path / "imported"
    candidate = module("sample").replace("1.0.0", "2")
    candidate += f"\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), candidate)
    # CLI 能找到，宿主找不到。不得把发起进程的 PATH 当成运行环境。
    binary = tmp_path / ABSENT.removeprefix("command:")
    binary.touch()
    binary.chmod(0o700)
    env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    repo = tmp_path / "source"
    head, index = publish_index(repo, ABSENT)
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    host = app.core.plugin_manager
    old = host.generation(OWNER)
    try:
        if client == "disconnect":
            _, writer = await asyncio.open_unix_connection(_endpoint(ws))
            args = ["plugin-install-native", str(repo), "release", head, "", "", "sample", index]
            writer.write(json.dumps(args).encode() + b"\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
            async with asyncio.timeout(15):
                async for _ in host.watch_updates():
                    with closing(sqlite3.connect(host.reload_journal.path)) as db:
                        rows = db.execute("SELECT update_id FROM plugin_package_checks").fetchall()
                    if rows:
                        (identity,), = rows
                        break
        else:
            code, out, err = await _run_cli("pkg", "upgrade", "sample", "--json", "--timeout", client,
                                            env=env, workspace=ws, config_path=config)
            assert code == 0, out + err
            result, = json.loads(out)
            assert result["landed"] and "已安装但未启用" in result["detail"]
            identity = result["update_id"]
        await asyncio.wait_for(host.wait_idle(), 8)
        status = await asyncio.to_thread(request, ws, "plugin-status", identity)
        assert status["landed"] and status["state"] == "superseded" and status["terminal"]
        assert status["selection"] == "not_selected" and status["disabled_reason"] == "需要命令 absent-in-package-tests"
        assert load_declared(ws) == ({OWNER: ([ABSENT], head)}, None)
        assert load_disabled(ws) == ({OWNER: {"head": head, "needs": [ABSENT], "reason": status["disabled_reason"]}}, None)
        assert installed_head(tmp_path / "home", OWNER) == head
        assert not status_for(host, OWNER)["enabled"] and host.generation(OWNER) is None
        assert old.instance.module.STATE["closes"] == 1 and not marker.exists()
    finally:
        await app.shutdown()
    boot = AppRuntime(Config(config, ws), ws)
    await boot.start()
    try:
        current = boot.core.plugin_manager
        assert current.generation(OWNER) is None and not marker.exists()
        assert current.read_update(identity).disabled_reason == status["disabled_reason"]
        assert current.read_update(identity).state == "superseded"
    finally:
        await boot.shutdown()


async def test_list_uses_only_prerequisites_for_the_current_artifact(tmp_path, monkeypatch):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample").replace("1.0.0", "2"))
    repo = tmp_path / "source"
    head, index = publish_index(repo, ABSENT)
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    host = app.core.plugin_manager
    try:
        result = await asyncio.to_thread(request, ws, "plugin-install-native", str(repo), "release",
                                         head, "", "", "sample", index)
        await host.wait_idle()
        assert result["disabled_reason"] and host.generation(OWNER) is None
        (repo / "plugin.py").write_text(module("sample").replace("1.0.0", "3"))
        _commit(repo)
        await host.install(source=str(repo), marketplace="release", ref_name="", sparse_paths=[], update_id="plain")
        await host.wait_idle()
        assert host.read_update("plain").state == "active"
        identity = result["update_id"]
        assert isinstance(identity, str)
        assert host.read_update(identity).disabled_reason == result["disabled_reason"]
        assert not status_for(host, OWNER)["disabled_reason"]
        code, out, err = await _run_cli("pkg", "list", "--json", env=env, workspace=ws, config_path=config)
        assert code == 0, out + err
        row, = json.loads(out)
        assert row["version"] == "3" and row["selected"] and not row["disabled_reason"]
        await host.set_plugin_enabled(OWNER, False)
        manual = status_for(host, OWNER)
        assert manual["enabled"] is False and not manual["disabled_reason"]
        assert host.read_update(identity).disabled_reason == result["disabled_reason"]
    finally:
        await app.shutdown()


@pytest.mark.parametrize("case", ["active", "failed", "waiting", "reenable"])
async def test_late_package_receipt_cannot_change_current_choice_or_prerequisites(tmp_path, monkeypatch, case):
    source = module("sample").replace("1.0.0", "2")
    if case == "failed":
        source += '\nraise RuntimeError("import failed after landing")\n'
    ws, config, _ = prepare(tmp_path, monkeypatch, module("sample"), source)
    repo = tmp_path / "source"
    need = ABSENT if case in {"waiting", "reenable"} else "command:git"
    head, _ = publish_index(repo, need)
    received, resume = threading.Event(), threading.Event()
    actual = ops._install_online

    def delayed(ctx, plugin_id, sha):
        outcome = actual(ctx, plugin_id, sha)
        if sha == head:
            received.set()
            assert resume.wait(25)
        return outcome

    monkeypatch.setattr(ops, "_install_online", delayed)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    host = app.core.plugin_manager

    def upgrade():
        context = ops.Context(ws, config, str(repo), True, 10, "release")
        result, = ops.upgrade_many(context, ["sample"])
        return result

    try:
        old = host.generation(OWNER)
        async with old.fiber.context.runtime_scope() if case == "waiting" else nullcontext():
            first = asyncio.create_task(asyncio.to_thread(upgrade))
            assert await asyncio.to_thread(received.wait, 15)
            assert load_declared(ws) == ({OWNER: ([need], head)}, None)
            if case == "waiting":
                assert not old.scope.closed and status_for(host, OWNER)["handoff"]
            if case == "active":
                assert host.generation(OWNER).instance.version == "2"
        if case == "waiting":
            await asyncio.wait_for(host.wait_idle(), 8)
        if case == "reenable":
            executable = tmp_path / ABSENT.removeprefix("command:")
            executable.touch()
            executable.chmod(0o700)
            await host.set_plugin_enabled(OWNER, True)
            assert host.generation(OWNER).instance.version == "2"
        else:
            (repo / "plugin.py").write_text(module("sample").replace("1.0.0", "3"))
            _commit(repo)
            head3, _ = publish_index(repo, "command:sh")
            latest = await asyncio.to_thread(upgrade)
            assert host.read_update(latest.update_id).state == "active"
            assert host.generation(OWNER).instance.version == "3"
            assert load_declared(ws) == ({OWNER: (["command:sh"], head3)}, None)
        live = host.generation(OWNER)
        files = (ws / "runtime/plugin-stable.json", ws / "bundle.patch.toml",
                 ws / "runtime/declared-needs.json", ws / "runtime/disabled-reasons.json",
                 tmp_path / "home/cache/release/sample/.pointers.json")
        before = [p.read_bytes() if p.exists() else None for p in files]
        resume.set()
        original = await first
        assert original.landed and original.result == {
            "failed": "failed", "waiting": "in-progress", "active": "upgraded", "reenable": "upgraded",
        }[case]
        if case == "failed":
            assert "import failed after landing" in host.read_update(original.update_id).error
        else:
            assert host.read_update(original.update_id).state == "superseded"
            assert bool(original.disabled_reason) == (case in {"waiting", "reenable"})
        with pytest.raises(RuntimeError, match="选择已变化"):
            await asyncio.to_thread(request, ws, "plugin-set-enabled", OWNER, "off", original.update_id)
        assert [p.read_bytes() if p.exists() else None for p in files] == before
        assert load_disabled(ws) == ({}, None) and status_for(host, OWNER)["enabled"]
        assert host.generation(OWNER) is live and not live.scope.closed
    finally:
        resume.set()
        await app.shutdown()
