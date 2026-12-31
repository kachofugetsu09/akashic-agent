"""在隔离工作区用 Git 安装、真实服务调用和同一 live Root 验证换代。"""
import asyncio
import fcntl
from contextlib import AsyncExitStack

import pytest

from agent.plugin_composition import CompositionError, FiberState, ServiceKey
from agent.plugins.bundles import set_plugin_choice
from agent.plugins.manager import PluginManager
from tests.test_plugin_fresh_root import module
from tests.test_plugin_hot_reload import _manager, _write_plugin
from tests.test_plugin_install import _commit
from tests.test_plugin_uninstall_root_drain import installed_host, status_for
from tests.fixtures.plugin_workspace import initialize_plugin_workspace


def release(path, name, version="2", **options):
    (path / "plugin.py").write_text(module(name, **options).replace("1.0.0", version))
    _commit(path)


async def install(host: PluginManager, path, identity):
    return await host.install(source=str(path), marketplace="lab", ref_name="", sparse_paths=[], update_id=identity)


async def test_install_from_hard_consumer_keeps_serving_and_does_not_block_peer(tmp_path):
    host, cache, _ = installed_host(tmp_path)
    target = tmp_path / "target"
    release(target, "target")
    release(tmp_path / "peer", "peer")
    await host.load_all()
    root = host.live_root
    old = host.generation("target@lab")
    consumer = host.generation("consumer@lab").fiber
    ctx = consumer.context
    original = old.instance.module.STATE
    try:
        async with asyncio.timeout(10), ctx.runtime_scope():
            async with ctx.runtime_scope():
                status = await install(host, target, "from-consumer")
                assert status.state == "accepted" and status.selection == "selected"
                assert status.input_ref != old.input_ref
                await host.wait_idle()
                assert status_for(host, "target@lab")["handoff"]["in_flight_calls"] == 1
            assert (await host.retry_runtime_recovery("target@lab"))["publication_state"] == "handoff_pending"
            assert old.fiber.state == consumer.state == FiberState.ACTIVE

            async def fresh_request():
                async with root.context.open_service(ServiceKey("target.state")) as state:
                    assert state is original and state["starts"] == 1 and not state["closes"]

            await asyncio.create_task(fresh_request())
            # Another install cannot change the durable pointer behind this handoff.
            pointer = cache / ".pointers.json"
            before = pointer.read_bytes()
            release(target, "target", "3")
            with pytest.raises(RuntimeError, match="换代"):
                await install(host, target, "second")
            assert pointer.read_bytes() == before
            await install(host, tmp_path / "peer", "unrelated")
            await host.wait_idle()
            assert host.read_update("unrelated").state == "active"
            assert ctx.require(ServiceKey("target.state")) is original
            assert not host.reload_journal.pending_recovery()
        await asyncio.wait_for(host.wait_idle(), 5)
        current = host.generation("target@lab")
        assert host.live_root is root and original["closes"] == 1 and old.scope.closed
        assert host.read_update("from-consumer").state == "active"
        assert current.input_ref == status.input_ref and current.instance.version == "2"
        assert current.instance.module.STATE == {"mounts": 1, "starts": 1, "closes": 0}
        assert consumer.context.require(ServiceKey("target.state")) is current.instance.module.STATE
        assert not host.reload_journal.pending_recovery()
    finally:
        await host.terminate_all()


async def test_continuous_writers_release_in_batches_and_reader_is_revocable(tmp_path):
    initialize_plugin_workspace(tmp_path / "workspace")
    path = _write_plugin(tmp_path / "plugins", "busy", module("busy"))
    host = _manager(tmp_path)
    await host.load_all()
    old = host.generation("busy")
    ctx = old.fiber.context
    (path / "plugin.py").write_text(module("busy").replace("1.0.0", "2"))
    read_entered = asyncio.Event()
    released_read = asyncio.Event()

    async def read():
        try:
            async with ctx.read_scope() as scope:
                read_entered.set()
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert scope.consume_unload_cancel()
            released_read.set()

    async def request(entered, finish):
        async with ctx.runtime_scope():
            entered.set()
            await finish.wait()
            async with ctx.runtime_scope():
                assert not old.scope.closed
                return ctx.require(ServiceKey("busy.state"))

    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(host.terminate_all)
        tasks = [asyncio.create_task(read())]
        release_all = []
        try:
            async with asyncio.timeout(5):
                await read_entered.wait()
                # Each new request is admitted before its predecessor finishes.
                for index in range(3):
                    entered, finish = asyncio.Event(), asyncio.Event()
                    release_all.append(finish)
                    tasks.append(asyncio.create_task(request(entered, finish)))
                    await entered.wait()
                    if index == 0:
                        result, = await host.reconcile_changed()
                        assert result["publication_state"] == "handoff_pending"
                    else:
                        release_all[-2].set()
                        assert await tasks[-2] is old.instance.module.STATE
                        await host.wait_idle()
                    assert not released_read.is_set()
                with pytest.raises(CompositionError, match="不接纳"):
                    async with ctx.runtime_scope():
                        pytest.fail("持续写入会饿死换代")
                finish.set()
                assert await tasks[-1] is old.instance.module.STATE
                await host.wait_idle()
                assert released_read.is_set()
                assert old.instance.module.STATE["closes"] == 1
                assert host.generation("busy").instance.version == "2"
        finally:
            for event in release_all:
                event.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("action", ["disable", "shutdown", "uninstall"])
async def test_handoff_obeys_later_intent_and_boot_selection(tmp_path, action):
    host, cache, workspace = installed_host(tmp_path)
    release(tmp_path / "target", "target")
    await host.load_all()
    old = host.generation("target@lab")
    stop = None
    try:
        async with old.fiber.context.runtime_scope():
            status = await install(host, tmp_path / "target", action)
            assert status.state == "accepted"
            if action == "disable":
                set_plugin_choice(workspace, "target@lab", enabled=False)
            elif action == "uninstall":
                assert (await host.uninstall("target@lab"))["state"] == "accepted"
            else:
                stop = asyncio.create_task(host.terminate_all())
                await asyncio.wait_for(old.fiber._admission_closed.wait(), 5)
            assert not old.scope.closed
        await asyncio.wait_for(host.wait_idle() if stop is None else stop, 5)
        assert host.generation("target@lab") is None
        assert old.instance.module.STATE["closes"] == 1
        assert cache.exists() == (action != "uninstall")
    finally:
        await host.terminate_all()
    boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
    try:
        await boot.load_all()
        if action == "shutdown":
            assert boot.read_update(action).state == "active"
            assert boot.generation("target@lab").input_ref == status.input_ref
        else:
            assert boot.generation("target@lab") is None
    finally:
        await boot.terminate_all()


async def test_only_tasks_owned_by_retiring_branch_are_revocable(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    target = host.generation("target@lab").fiber
    consumer = host.generation("consumer@lab").fiber
    peer = host.generation("peer@lab").fiber
    release_peer = asyncio.Event()

    async def start(fiber, release):
        entered = asyncio.Event()

        async def hold():
            async with target.context.runtime_scope():
                entered.set()
                await release.wait()

        task = await fiber.context.spawn(hold(), name="cross-owner")
        await asyncio.wait_for(entered.wait(), 2)
        return task

    try:
        managed = await start(consumer, asyncio.Event())
        external = await start(peer, release_peer)
        status = await install(host, tmp_path / "target", "cross-owner")
        assert status.state == "accepted"
        assert status_for(host, "target@lab")["handoff"]["in_flight_calls"] == 1
        assert not managed.done() and not external.done()
        release_peer.set()
        await external
        await asyncio.wait_for(host.wait_idle(), 3)
        assert managed.cancelled() and host.read_update("cross-owner").state == "active"
    finally:
        release_peer.set()
        await host.terminate_all()


async def test_pending_capture_blocks_until_that_permit_monitors_admission(tmp_path):
    initialize_plugin_workspace(tmp_path / "workspace")
    path = _write_plugin(tmp_path / "plugins", "stream", module("stream"))
    host = _manager(tmp_path)
    await host.load_all()
    old = host.generation("stream")
    ctx = old.fiber.context
    (path / "plugin.py").write_text(module("stream").replace("1.0.0", "2"))
    async with ctx.runtime_scope():
        captured = ctx.capture_runtime_scope()
    try:
        result, = await host.reconcile_changed()
        assert result["publication_state"] == "handoff_pending"
        async with asyncio.timeout(5), captured:
            assert old.fiber.state == FiberState.ACTIVE
            await captured.wait_admission_closed()
            assert not old.scope.closed
        await asyncio.wait_for(host.wait_idle(), 3)
        assert host.generation("stream").instance.version == "2"
    finally:
        await host.terminate_all()


async def test_child_background_task_holding_parent_finishes_before_parent_disposal(tmp_path):
    host, _, _ = installed_host(tmp_path)
    release(tmp_path / "target", "target")
    await host.load_all()
    old = host.generation("target@lab")
    entered, exiting, leave = asyncio.Event(), asyncio.Event(), asyncio.Event()
    children = []

    async def hold_parent():
        async with old.fiber.context.runtime_scope():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                exiting.set()
                await leave.wait()

    async def child(ctx):
        children.append(await ctx.spawn(hold_parent(), name="own-parent"))

    try:
        async with asyncio.timeout(6):
            await old.fiber.context.mount(child, name="child")
            await entered.wait()
            status = await install(host, tmp_path / "target", "child")
            await exiting.wait()
            assert status.state == "accepted" and not old.scope.closed and not children[0].done()
            leave.set()
            await host.wait_idle()
            assert children[0].cancelled() and old.scope.closed
            assert host.read_update("child").state == "active" and not host.reload_journal.pending_recovery()
    finally:
        leave.set()
        for task in children:
            if not task.done():
                task.cancel()
        await host.terminate_all()


async def test_exclusive_resource_passes_directly_between_generations(tmp_path):
    host, _, ws = installed_host(tmp_path)
    await host.load_all()
    old = host.generation("target@lab")
    target = tmp_path / "target"
    lockfile = ws / "exclusive"
    (target / "plugin.py").write_text(module("target") + """
    import fcntl
    resource = (ctx.runtime.workspace / "exclusive").open("a")
    await ctx.effect(lambda: resource.close)
    fcntl.flock(resource, fcntl.LOCK_EX | fcntl.LOCK_NB)
    resource.write("new\\n")
    resource.flush()
""")
    _commit(target)
    with lockfile.open("a") as previous, lockfile.open("a") as probe:
        fcntl.flock(previous, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous.write("old\n")
        previous.flush()
        try:
            async with old.fiber.context.runtime_scope():
                await old.fiber.context.effect(lambda: previous.close)
                status = await install(host, target, "exclusive")
                assert status.state == "accepted" and not previous.closed
                assert lockfile.read_text() == "old\n"
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await asyncio.wait_for(host.wait_idle(), 5)
            assert host.read_update("exclusive").state == "active" and previous.closed
            assert lockfile.read_text() == "old\nnew\n"
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            await host.terminate_all()
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


async def test_contended_provider_keeps_existing_consumer_chain_but_rejects_a_new_task(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    target = host.generation("target@lab")
    ctx = target.fiber.context
    consumer = host.generation("consumer@lab").fiber.context
    tasks, signals = [], []

    async def enter():
        ready, leave = asyncio.Event(), asyncio.Event()

        async def request():
            async with ctx.runtime_scope():
                ready.set()
                await leave.wait()

        signals.append(leave)
        tasks.append(asyncio.create_task(request()))
        await ready.wait()

    async def access():
        async with ctx.runtime_scope():
            assert not target.scope.closed

    try:
        async with asyncio.timeout(8):
            await enter()
            await install(host, tmp_path / "target", "overlap")
            await enter()
            signals[0].set()
            await tasks[0]
            await host.wait_idle()
            async with consumer.runtime_scope():
                await enter()
                signals[1].set()
                await tasks[1]
                await host.wait_idle()
                assert host.read_update("overlap").handoff["phase"] == "limiting_writes"
                await access()
                with pytest.raises(CompositionError, match="不接纳"):
                    await asyncio.create_task(access())
                signals[2].set()
                await tasks[2]
            await host.wait_idle()
            assert host.read_update("overlap").state == "active"
            assert target.instance.module.STATE["closes"] == 1
    finally:
        for signal in signals:
            signal.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await host.terminate_all()


async def test_aborting_stop_reopens_queue_and_rechecks_new_holders(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    old = host.generation("target@lab")
    gate = host._restart_gate
    try:
        async with asyncio.timeout(8):
            async with old.fiber.context.runtime_scope():
                await install(host, tmp_path / "target", "reopen")
                handoff = host._handoffs["target@lab"]
                paused = handoff.paused
                gate.prepare_stop("stop")
            await asyncio.shield(paused)
            await host.wait_idle()
            assert not handoff.task.done() and host.read_update("reopen").state == "accepted"
            async with host.generation("consumer@lab").fiber.context.runtime_scope():
                gate.abort("stop")
                await host.wait_idle()
                assert old.fiber.state == FiberState.ACTIVE
                assert host.read_update("reopen").handoff["in_flight_calls"] == 1
            await host.wait_idle()
            assert host.read_update("reopen").state == "active"
            assert old.instance.module.STATE["closes"] == 1
    finally:
        gate.abort("stop")
        await host.terminate_all()


async def test_independent_selections_can_resume_in_reverse_order(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    release(tmp_path / "peer", "peer", "3")
    target = host.generation("target@lab")
    peer = host.generation("peer@lab")
    owner = host.generation("consumer@lab").fiber

    async def update_peer():
        async with peer.fiber.context.runtime_scope():
            second = await install(host, tmp_path / "peer", "second")
            await host.wait_idle()
            assert second.handoff["update_id"] == "second"
            blockers = second.handoff["blockers"]
            assert isinstance(blockers, list) and blockers[0]["fiber_id"] == peer.fiber.fiber_id
            previous = host.read_update("first").handoff["blockers"]
            assert isinstance(previous, list) and previous[0]["fiber_id"] == owner.fiber_id
        await host.wait_idle()
        return second.input_ref

    try:
        async with asyncio.timeout(10), owner.context.runtime_scope():
            first = await install(host, tmp_path / "target", "first")
            selected = await asyncio.create_task(update_peer())
            assert host.read_update("second").state == "active"
            assert host.generation("peer@lab").input_ref == selected
            assert peer.scope.closed and peer.instance.module.STATE["closes"] == 1
            assert host.read_update("first").state == "accepted"
            assert owner.context.require(ServiceKey("target.state")) is target.instance.module.STATE
            assert not target.scope.closed and target.fiber.state == FiberState.ACTIVE
        await asyncio.wait_for(host.wait_idle(), 4)
        assert target.scope.closed and target.instance.module.STATE["closes"] == 1
        assert host.read_update("first").state == "active"
        assert host.generation("target@lab").input_ref == first.input_ref
        assert host.generation("peer@lab").instance.version == "3"
        assert not host.reload_journal.pending_recovery()
    finally:
        await host.terminate_all()


async def test_resume_rechecks_hard_consumer_mounted_while_waiting(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    target = host.generation("target@lab")
    peer = host.generation("peer@lab").fiber
    parent_token = peer.context.fiber.activation_token
    key = ServiceKey("target.state")
    ready, leave = asyncio.Event(), asyncio.Event()
    instances = []
    tasks = []

    async def consume(ctx):
        instances.append((ctx, ctx.require(key)))

    async def hold_child():
        ctx, first = instances[0]
        async with ctx.runtime_scope():
            ready.set()
            await leave.wait()
            assert ctx.require(key) is first is target.instance.module.STATE

    try:
        async with asyncio.timeout(10):
            async with target.fiber.context.runtime_scope():
                await install(host, tmp_path / "target", "new-edge")
                late = await peer.context.inject((key,), consume, name="late")
                tasks.append(asyncio.create_task(hold_child()))
                await ready.wait()
            await host.wait_idle()
            receipt = host.read_update("new-edge")
            assert receipt.state == "accepted" and not target.scope.closed
            blockers = receipt.handoff["blockers"]
            assert isinstance(blockers, list) and blockers[0]["plugin_id"] == "peer@lab"
            assert blockers[0]["fiber_id"] == late.fiber_id
            assert len(instances) == 1
            leave.set()
            await tasks[0]
            await host.wait_idle()
            assert peer.context.fiber.activation_token is parent_token
            assert host.read_update("new-edge").state == "active" and len(instances) == 2
            assert instances[-1][1] is host.generation("target@lab").instance.module.STATE
            assert target.instance.module.STATE["closes"] == 1
    finally:
        leave.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await host.terminate_all()
