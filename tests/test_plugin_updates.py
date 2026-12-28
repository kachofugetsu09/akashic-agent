"""一次性 Git 来源、真实管理口与单图局部换代。"""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import pytest_asyncio

from agent.plugin_composition import FiberState
from agent.plugins.install import install_git_plugin
from agent.plugins.manager import PluginManager
from agent.plugins.package_ops import Context, upgrade_many
from agent.plugins.watcher import PluginWatcher
from bootstrap.local_management import mount
from tests.fixtures.plugin_workspace import initialize_plugin_workspace
from tests.test_plugin_fresh_root import installed_pair, module
from tests.test_plugin_hot_reload import _manager, _v3_source, _write_plugin
from tests.test_plugin_install import _commit


def test_upgrade_first_pass_and_later_reconcile(tmp_path):
    # 公共合同身份属于进程。用全新解释器验证下次启动，也避免替换其他测试的 plugins namespace。
    for phase in ("upgrade", "boot"):
        subprocess.run([sys.executable, "-m", "tests.test_plugin_updates", str(tmp_path), phase],
                       check=True, timeout=60, cwd=Path(__file__).resolve().parents[1])


def _publish(repo, names, home, ws):
    repo.mkdir()
    packages = {key: dict(desc="", group="lab", requires=deps, needs=[], images=[], size_bytes=1)
                for key, deps in names.items()}
    group = dict(title="lab", description="", required=False, members=list(names))
    (repo / "index.json").write_text(json.dumps(dict(schema_version=1, groups={"lab": group}, packages=packages)))
    _commit(repo)

    def branch(name):
        subprocess.run(["git", "branch", "-f", name], cwd=repo, check=True)

    branch("index")
    (repo / "index.json").unlink()
    for name in names:
        (repo / "plugin.py").write_text(_v3_source(name))
        (repo / "contract.py").write_text("value = 1\n")
        _commit(repo)
        install_git_plugin(workspace=ws, source=str(repo), marketplace="lab", plugins_home=home)
        extra = {"aleaf": "from plugins.bmiddle import contract\n",
                 "bmiddle": "from .nested import added\n"}.get(name, "")
        (repo / "plugin.py").write_text(_v3_source(name, version="2", exports=extra))
        if name == "z-api":
            (repo / "contract.py").write_text("value = 1\nadded = True\n")
        if name == "bmiddle":
            (repo / "nested.py").write_text("from plugins.z_api.contract import added\n")
        _commit(repo)
        branch("release/" + name)
        (repo / "nested.py").unlink(missing_ok=True)
    initialize_plugin_workspace(ws)


async def _upgrade(tmp_path: Path, phase: str):
    os.chdir(tmp_path)
    home, ws, repo = tmp_path / "home", tmp_path / "ws", tmp_path / "repo"
    os.environ["AKASHIC_PLUGIN_HOME"] = str(home)
    names = {"aleaf": ["bmiddle"], "bmiddle": ["z-api"], "independent": [], "z-api": []}
    if phase == "upgrade":
        _publish(repo, names, home, ws)
    host = PluginManager([], workspace=ws, installed_cache_root=home / "cache")
    try:
        await host.load_all()
        if phase == "boot":
            for key in names:
                generation = host.generation(key + "@lab")
                assert generation.fiber.state == FiberState.ACTIVE and generation.instance.version == "2"
            return
        assert host.live_root is not None
        await mount(host.live_root, Path("ws"))
        old = {key: host.generation(key + "@lab") for key in names}
        ctx = Context(Path("ws"), ws / "config.toml", str(repo), True, timeout=3, marketplace="lab")
        outcomes = await asyncio.to_thread(upgrade_many, ctx, [])
        assert [(o.name, o.result) for o in outcomes] == [
            ("z-api", "restart-required"), ("bmiddle", "restart-required"),
            ("aleaf", "restart-required"), ("independent", "upgraded")], outcomes
        assert host.generation("independent@lab") is not old["independent"]
        for key in ("z-api", "bmiddle", "aleaf"):
            assert host.generation(key + "@lab") is old[key]
            assert old[key].fiber.state == FiberState.ACTIVE
        assert {r["publication_state"] for r in await host.reconcile_changed()} == {"restart_required"}
        assert (await host.retry_runtime_recovery("aleaf@lab"))["publication_state"] == "restart_required"
        assert host.generation("aleaf@lab") is old["aleaf"]
        await host.set_plugin_enabled("bmiddle@lab", False)
        assert (await host.set_plugin_enabled("bmiddle@lab", True))["publication_state"] == "restart_required"
        await host.reconcile_changed()
        assert host.generation("bmiddle@lab") is None
    finally:
        await host.terminate_all()


IMAGE = "example.invalid/image@sha256:" + "a" * 64


@pytest_asyncio.fixture(loop_scope="session")
async def controller(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AKASHIC_WORKLOAD_SOCKET", "controller.sock")
    requests, replies = asyncio.Queue(), asyncio.Queue()

    async def handle(reader, writer):
        await requests.put(json.loads(await reader.readline()))
        writer.write(json.dumps(await replies.get()).encode() + b"\n")
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async with await asyncio.start_unix_server(handle, "controller.sock"):
        yield requests, replies


async def test_install_image_failure_retry_and_drain(tmp_path, controller):
    requests, replies = controller
    host = installed_pair(tmp_path)
    source = tmp_path / "changed"
    (source / "plugin.py").write_text(module("changed") + f"\nimages = ({IMAGE!r},)\n")
    _commit(source)

    async def install():
        return await host.install(source=str(source), marketplace="lab", ref_name="", sparse_paths=[], update_id="image")

    await host.load_all()
    try:
        old = host.generation("changed@lab")
        pointer = tmp_path / "home/cache/lab/changed/.pointers.json"
        before = pointer.read_bytes(), host._selection.read()
        first = asyncio.create_task(install())
        assert await asyncio.wait_for(requests.get(), 3) == {
            "version": 1, "action": "image_ensure", "body": {"image": IMAGE}}
        await asyncio.wait_for(host.reconcile_changed(plugin_ids=frozenset({"peer@lab"})), 2)
        replies.put_nowait({"ok": False, "error": "pull denied"})
        with pytest.raises(ValueError, match="pull denied"):
            await first
        assert (pointer.read_bytes(), host._selection.read()) == before
        assert host.generation("changed@lab") is old and old.fiber.state == FiberState.ACTIVE
        async with old.fiber.context.runtime_scope():
            retry = asyncio.create_task(install())
            await asyncio.wait_for(requests.get(), 3)
            replies.put_nowait({"ok": True})
            assert (await asyncio.wait_for(retry, 3)).state == "accepted"
            assert not old.scope.closed
        await asyncio.wait_for(host.wait_idle(), 3)
        assert host.read_update("image").state == "active" and old.scope.closed
    finally:
        await host.terminate_all()


async def test_watcher_keeps_peers_live_through_pull_and_retries(tmp_path, controller):
    requests, replies = controller
    initialize_plugin_workspace(tmp_path / "workspace")
    host = _manager(tmp_path)
    root = tmp_path / "plugins"
    slow = _write_plugin(root, "slow", _v3_source("slow"))
    peer = _write_plugin(root, "peer", _v3_source("peer"))
    await host.load_all()
    old = host.generation("slow")
    changed = asyncio.Queue()

    async def notified():
        await changed.put(True)

    watcher = PluginWatcher(host, baseline_revision=host.watch_revision(), fs_events=False,
                            interval_seconds=0.02, after_reconcile=notified)
    worker = asyncio.create_task(watcher.run())
    try:
        (slow / "plugin.py").write_text(_v3_source("slow", version="2", exports=f"images = ({IMAGE!r},)\n"))
        await asyncio.wait_for(requests.get(), 3)
        (peer / "plugin.py").write_text(_v3_source("peer", version="2"))
        await asyncio.wait_for(changed.get(), 3)
        assert host.generation("peer").instance.version == "2"
        replies.put_nowait({"ok": False, "error": "正在拉取"})
        await asyncio.wait_for(requests.get(), 3)
        replies.put_nowait({"ok": False, "error": "temporary failure"})
        await asyncio.wait_for(requests.get(), 3)
        assert host.generation("slow") is old and old.fiber.state == FiberState.ACTIVE
        replies.put_nowait({"ok": True})
        await asyncio.wait_for(changed.get(), 3)
        assert host.generation("slow").instance.version == "2" and old.scope.closed
    finally:
        watcher.stop()
        await worker
        await host.terminate_all()


if __name__ == "__main__":
    asyncio.run(_upgrade(Path(sys.argv[1]), sys.argv[2]))
