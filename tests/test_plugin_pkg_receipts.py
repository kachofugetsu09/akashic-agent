"""独立 CLI 子进程、隔离 Git 源与运行中的真实本地管理口。"""
import asyncio
import json
import subprocess

import pytest

from agent.config_models import Config
from agent.plugin_composition.host import HOST_INFO
from agent.plugin_composition.plugin_updates import PLUGIN_UPDATES
from agent.plugins.install import install_git_plugin
from agent.plugins.prerequisites import load_declared, load_disabled
from bootstrap.app import AppRuntime
from bootstrap.init_workspace import init_workspace
from bootstrap.local_management import request
from tests.test_local_management import _clean_env, _run_cli
from tests.test_plugin_fresh_root import module
from tests.test_plugin_install import _commit


SOURCE = """from agent.plugin_composition.host import HOST_INFO
from agent.plugin_composition.plugin_updates import PLUGIN_UPDATES
inject = (PLUGIN_UPDATES, HOST_INFO)
BINDINGS = []
""" + module("sample") + """
    async def bind(*args):
        BINDINGS.append(args)
        return True
    await ctx.require(PLUGIN_UPDATES).register_origin(ctx, bind)
"""


def prepare(tmp_path, monkeypatch, old_source, new_source):
    ws, home, repo = tmp_path / "workspace", tmp_path / "home", tmp_path / "source"
    config = ws / "config.toml"
    env = _clean_env(monkeypatch, plugins_home=home, workspace=ws, extra_repo=repo)
    env.pop("AKASHIC_CALL_CONTEXT", None)
    env.pop("AKASHIC_CALL_PROOF", None)
    init_workspace(config_path=config, workspace=ws)
    repo.mkdir()
    (repo / "plugin.py").write_text(old_source)
    _commit(repo)
    install_git_plugin(workspace=ws, source=str(repo), marketplace="release", plugins_home=home)
    (repo / "plugin.py").write_text(new_source)
    _commit(repo)
    subprocess.run(["git", "branch", "release/sample"], cwd=repo, check=True)
    return ws, config, env


@pytest.mark.parametrize("origin", ["missing", "wrong-boot", "edited", "verified"])
async def test_upgrade_returns_while_issuer_still_holds_old_activation(tmp_path, monkeypatch, origin):
    ws, config, env = prepare(tmp_path, monkeypatch, SOURCE, module("sample").replace("1.0.0", "2"))

    async def cli(*args):
        code, out, err = await _run_cli(*args, env=env, workspace=ws, config_path=config)
        assert code == 0, out + err
        assert "private-session" not in out + err and "private-call" not in out + err
        return json.loads(out)

    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        assert app.core is not None
        host = app.core.plugin_manager
        old = host.generation("sample@release")
        ctx = old.fiber.context
        async with asyncio.timeout(25), ctx.runtime_scope():
            if origin != "missing":
                boot = "earlier" if origin == "wrong-boot" else ctx.require(HOST_INFO).boot_id
                raw = json.dumps(dict(session_id="private-session", call_message_id="private-call",
                                      call_part_index=3, boot_id=boot))
                env["AKASHIC_CALL_CONTEXT"] = raw + (" " if origin == "edited" else "")
                env["AKASHIC_CALL_PROOF"] = ctx.require(PLUGIN_UPDATES).attest_origin(ctx, raw)
            result, = await cli("pkg", "upgrade", "sample", "--timeout", "50", "--json")
            identity = result["update_id"]
            assert result["result"] == "in-progress" and identity in result["detail"]
            assert result["handoff"]["phase"] == "waiting_calls"
            assert result["handoff"]["blockers"][0]["fiber_id"] == old.fiber.fiber_id
            bindings = old.instance.module.BINDINGS
            if origin == "verified":
                assert result["notification"] == "bound"
                assert bindings == [(identity, "sample@release", "private-session", "private-call", 3)]
            else:
                assert result["notification"] == "unbound" and not bindings
            repeated, = await cli("pkg", "upgrade", "sample", "--json")
            assert repeated["result"] == "in-progress" and repeated["update_id"] == identity
            assert len(bindings) == int(origin == "verified")
            pending = await cli("plugin-status", identity)
            assert pending["state"] == "accepted" and not pending["terminal"]
            assert pending["active_input_ref"] == old.input_ref and not old.scope.closed
        await asyncio.wait_for(host.wait_idle(), 5)
        active = await cli("plugin-status", identity)
        assert active["state"] == "active" and active["terminal"] and not active["error"]
        assert active["active_input_ref"] == pending["input_ref"] and old.scope.closed
        if origin == "missing":
            current, = await cli("pkg", "upgrade", "sample", "--json")
            assert current["result"] == "current" and not current["update_id"]
    finally:
        await app.shutdown()


async def test_orphan_cli_reports_recorded_import_failure_under_its_own_id(tmp_path, monkeypatch):
    source = module("sample")
    ws, config, env = prepare(tmp_path, monkeypatch, source, source + '\nraise RuntimeError("bad import")\n')
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        code, out, err = await _run_cli("pkg", "upgrade", "sample", "--json", env=env, workspace=ws,
                                        config_path=config)
        assert code == 1, out + err
        result, = json.loads(out)
        assert result["result"] == "failed" and result["notification"] == "unbound"
        assert result["update_id"]
        code, out, err = await _run_cli("plugin-status", result["update_id"], env=env, workspace=ws,
                                        config_path=config)
        assert code == 0, out + err
        failed = json.loads(out)
        assert failed["terminal"] and failed["state"] == "failed"
        assert failed["fiber_state"] == "active" and failed["active_input_ref"] != failed["input_ref"]
        assert failed["error"] == result["detail"]
    finally:
        await app.shutdown()


async def test_pending_upgrade_respects_missing_prerequisite_without_waiting_on_issuer(tmp_path, monkeypatch):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample").replace("1.0.0", "2"))
    repo = tmp_path / "source"
    need = "command:missing-application-in-upgrade-test"
    subprocess.run(["git", "switch", "--orphan", "index"], cwd=repo, check=True)
    (repo / "index.json").write_text(json.dumps({
        "schema_version": 1,
        "groups": {"lab": {"title": "Lab", "description": "", "required": False, "members": ["sample"]}},
        "packages": {"sample": {"group": "lab", "desc": "", "requires": [], "needs": [need],
                                "images": [], "size_bytes": 1000}},
    }))
    _commit(repo)
    subprocess.run(["git", "switch", "release/sample"], cwd=repo, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        assert app.core is not None
        host = app.core.plugin_manager
        owner = "sample@release"
        old = host.generation(owner)
        async with asyncio.timeout(20), old.fiber.context.runtime_scope():
            code, out, err = await _run_cli("pkg", "upgrade", "sample", "--timeout", "50", "--json",
                                            env=env, workspace=ws, config_path=config)
            assert code == 0, err
            outcome, = json.loads(out)
            assert outcome["result"] == "in-progress" and "已安装但未启用" in outcome["detail"]
            identity = outcome["update_id"]
            assert load_declared(ws)[0][owner] == ([need], head)
            assert load_disabled(ws)[0][owner]["head"] == head
            assert not old.scope.closed and host.read_update(identity).state == "accepted"
            code, out, err = await _run_cli("pkg", "upgrade", "sample", "--timeout", "0", "--json",
                                            env=env, workspace=ws, config_path=config)
            assert code == 0, out + err
            retry, = json.loads(out)
            assert retry["result"] == "in-progress" and retry["update_id"] == identity
            assert retry["landed"] and retry["disabled_reason"] == outcome["disabled_reason"]
            assert "已安装但未启用" in retry["detail"]
        await asyncio.wait_for(host.wait_idle(), 5)
        assert host.read_update(identity).state == "superseded" and host.generation(owner) is None
        assert old.instance.module.STATE["closes"] == 1
        with pytest.raises(ValueError, match="missing-application-in-upgrade-test"):
            await host.set_plugin_enabled(owner, True)
    finally:
        await app.shutdown()


async def test_late_disabled_result_cannot_stop_a_newer_selection(tmp_path, monkeypatch):
    ws, config, env = prepare(tmp_path, monkeypatch, module("sample"), module("sample").replace("1.0.0", "2"))
    repo = tmp_path / "source"
    app = AppRuntime(Config(config, ws), ws)
    await app.start()
    try:
        assert app.core is not None
        host = app.core.plugin_manager
        owner = "sample@release"
        code, out, err = await _run_cli("pkg", "upgrade", "sample", "--json",
                                        env=env, workspace=ws, config_path=config)
        assert code == 0, err
        done, = json.loads(out)
        assert done["result"] == "upgraded" and host.read_update(done["update_id"]).state == "active"
        (repo / "plugin.py").write_text(module("sample").replace("1.0.0", "3"))
        _commit(repo)
        async with asyncio.timeout(15), host.generation(owner).fiber.context.runtime_scope():
            pending = await host.install(source=str(repo), marketplace="release", ref_name="", sparse_paths=[],
                                         update_id="next-release")
            assert pending.state == "accepted" and pending.handoff
            with pytest.raises(RuntimeError, match="选择已变化"):
                await asyncio.to_thread(request, ws, "plugin-set-enabled", owner, "off", done["update_id"])
            resumed = host._handoffs[owner].task
        await asyncio.wait_for(resumed, 5)
        assert host.read_update("next-release").state == "active"
        assert host.generation(owner).instance.version == "3"
    finally:
        await app.shutdown()
