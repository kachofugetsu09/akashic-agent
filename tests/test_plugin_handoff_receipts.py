"""真实安装、持久 journal 和局部恢复之间的回执。"""
import asyncio
import json
from contextlib import AsyncExitStack, aclosing
from pathlib import Path

import pytest

from agent.plugin_composition import CompositionError, FiberState, context
from agent.plugins.bundles import set_plugin_choice
from agent.plugins.manager import PluginManager
from tests.test_plugin_handoff import install, release
from tests.test_plugin_uninstall_root_drain import installed_host, operation_status, status_for


async def test_update_subscription_reads_only_requested_journal_rows_and_signals_recovery(tmp_path):
    host, _, workspace = installed_host(tmp_path)
    release(tmp_path / "target", "target", reject=True)
    release(tmp_path / "peer", "peer")
    await host.load_all()
    reject = workspace / "reject-formal"
    reject.touch()
    try:
        async with aclosing(host.watch_update_changes()) as stream, asyncio.timeout(12):
            assert await anext(stream) is None
            async with host.generation("target@lab").fiber.context.runtime_scope():
                first = await install(host, tmp_path / "target", "held")
                second = await install(host, tmp_path / "peer", "independent")
                seen = set()
                current = {first.update_id, second.update_id}
                while not current.issubset(seen):
                    batch = await anext(stream)
                    assert batch is not None
                    seen.update(batch.update_ids)
                replaced = await host.read_updates(tuple(seen - current))
                assert {row.plugin_id for row in replaced.values()} == {"target@lab", "peer@lab"}
                assert len(replaced) == 2 and all(row.state == "superseded" for row in replaced.values())
                rows = await host.read_updates(("held", "missing", "independent", "held"))
                assert set(rows) == current
                assert rows["held"].state == "accepted" and rows["independent"].state == "active"
            await host.wait_idle()
            assert host.read_update("held").state == "failed"
            consumer = host.generation("consumer@lab")
            assert consumer.fiber.state == FiberState.PENDING
            reject.unlink()
            await host.retry_runtime_recovery("target@lab")
            async for batch in stream:
                assert batch is not None
                if first.input_ref in batch.ready_inputs:
                    assert consumer.input_ref in batch.ready_inputs
                    assert host.generation("peer@lab").input_ref not in batch.ready_inputs
                    break
            assert consumer.fiber.state == FiberState.ACTIVE
            assert await host.read_updates(("held", "missing")) == {"held": host.read_update("held")}
            assert host.read_update("held").previous_error
    finally:
        await host.terminate_all()


async def test_pending_report_is_bounded_and_tracks_real_scope_owners(tmp_path):
    host, _, _ = installed_host(tmp_path)
    release(tmp_path / "target", "target")
    await host.load_all()
    old = host.generation("target@lab").fiber
    caller = host.generation("peer@lab").fiber
    consumer = host.generation("consumer@lab").fiber
    entered, leave = asyncio.Event(), asyncio.Event()
    children = []

    async def child(ctx):
        children.append(ctx)

    async def nested():
        async with caller.context.runtime_scope(), consumer.context.runtime_scope(), AsyncExitStack() as stack:
            for ctx in children:
                await stack.enter_async_context(ctx.runtime_scope())
            entered.set()
            await leave.wait()

    for index in range(10):
        await old.context.mount(child, name=f"private/payload-{index}")
    job = asyncio.create_task(nested(), name="private-task-session-secret")
    host.POST_PUBLISH_TIMEOUT_SECONDS = 6
    try:
        async with asyncio.timeout(12):
            await entered.wait()
            receipt = await install(host, tmp_path / "target", "bounded")
            assert receipt.handoff["phase"] == "waiting_calls"
            async for _ in host.watch_updates():
                status = host.read_update("bounded")
                if status.handoff["overdue"]:
                    break
            view = status_for(host, "target@lab")["handoff"]
            assert status.state == "accepted" and not status.error
            assert view["in_flight_calls"] == 1 and view["update_id"] == "bounded"
            assert len(view["blockers"]) == 8 and view["truncated"]
            first = view["blockers"][0]
            assert first["origin"] == "peer@lab" and first["caller"] == "consumer@lab"
            assert first["kind"] == "runtime_scope" and first["fiber_id"] == children[0].fiber.fiber_id
            assert first["held_ms"] >= view["elapsed_ms"] >= 2900
            assert "private" not in json.dumps(view) and not job.done()
            leave.set()
            await job
            await host.wait_idle()
            assert host.read_update("bounded").state == "active"
    finally:
        leave.set()
        await job
        await host.terminate_all()


@pytest.mark.parametrize("cause", ["close", "apply", "drift"])
async def test_failure_survives_unrelated_operation_and_projects_explicit_recovery(tmp_path, cause):
    host, _, workspace = installed_host(tmp_path, fail_close=cause == "close")
    release(tmp_path / "target", "target", reject=cause == "apply")
    release(tmp_path / "peer", "peer")
    await host.load_all()
    old = host.generation("target@lab")
    reject = workspace / "reject-formal"
    reject.touch()
    try:
        async with old.fiber.context.runtime_scope():
            receipt = await install(host, tmp_path / "target", cause)
            assert receipt.state == "accepted" and not receipt.error
            applied = host._handoffs["target@lab"].task
            assert receipt.input_ref is not None
            entry = Path(str(host._selection.read_input(receipt.input_ref)["code"])) / "plugin.py"
            content = entry.read_bytes()
            if cause == "drift":
                entry.write_bytes(content + b"\nvalue = 'not the chosen revision'\n")
        outcome, = await asyncio.wait_for(asyncio.gather(applied, return_exceptions=True), 5)
        assert isinstance(outcome, Exception)
        if cause == "drift":
            assert old.fiber.state == FiberState.ACTIVE and not old.scope.closed
            entry.write_bytes(content)
        reject.unlink()
        await install(host, tmp_path / "peer", "next")
        await host.wait_idle()
        failed = host.read_update(cause)
        assert failed.state == "failed" and failed.selection == "selected"
        assert failed.error == host.reload_journal.update(cause).error
        assert "后台换代失败" in failed.error
        last = status_for(host, "target@lab")["last_handoff"]
        assert last["phase"] == "failed" and last["update_id"] == cause
        assert (await host.retry_runtime_recovery("target@lab"))["publication_state"] == "recovered"
        recovered = host.read_update(cause)
        assert recovered.state == "active" and recovered.previous_error == failed.error and not recovered.error
        assert recovered.handoff["phase"] == "recovered"
        assert recovered.active_input_ref == receipt.input_ref and not host.reload_journal.pending_recovery()
    finally:
        await host.terminate_all()
    boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
    try:
        await boot.load_all()
        assert boot.read_update(cause).state == "active"
        assert boot.read_update(cause).previous_error == failed.error
    finally:
        await boot.terminate_all()


@pytest.mark.parametrize("recovery", ["none", "retry", "boot"])
async def test_reselection_cannot_recover_a_past_failure_or_erase_its_recovery(tmp_path, recovery):
    host, _, workspace = installed_host(tmp_path)
    owner, repo = "target@lab", tmp_path / "target"
    release(repo, "target", reject=True)

    async def reopen() -> PluginManager:
        await host.terminate_all()
        boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
        await boot.load_all()
        return boot

    await host.load_all()
    try:
        reject = workspace / "reject-formal"
        reject.touch()
        async with host.generation(owner).fiber.context.runtime_scope():
            await install(host, repo, "before-disable")
            handoff = host._handoffs[owner].task
        failure, = await asyncio.gather(handoff, return_exceptions=True)
        assert isinstance(failure, Exception)
        original = host.read_update("before-disable")
        assert original.state == "failed" and original.error
        reject.unlink()
        if recovery == "retry":
            await host.retry_runtime_recovery(owner)
        elif recovery == "boot":
            host = await reopen()
        if recovery != "none":
            assert host.read_update(original.update_id).state == "active"
        await host.set_plugin_enabled(owner, False)
        removed = host.read_update(original.update_id)
        await host.set_plugin_enabled(owner, True)
        assert host.generation(owner).input_ref == original.input_ref
        again = host.read_update(original.update_id)
        host = await reopen()
        for row in (removed, again, host.read_update(original.update_id)):
            if recovery == "none":
                assert row.state == "failed" and row.error == original.error
            else:
                assert row.state == "superseded" and row.previous_error == original.error
    finally:
        await host.terminate_all()


@pytest.mark.parametrize("kind", ["capture", "spawn", "read"])
async def test_late_release_is_a_recoverable_physical_drain_timeout(tmp_path, monkeypatch, kind):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    monkeypatch.setattr(context, "_CALL_DRAIN_TIMEOUT", 0.05)
    release(tmp_path / "target", "target")
    release(tmp_path / "peer", "peer")
    old = host.generation("target@lab")
    ctx = old.fiber.context
    entered, leave = asyncio.Event(), asyncio.Event()
    async def connection():
        async with permit:
            entered.set()
            await permit.wait_admission_closed()
            await leave.wait()

    async def slow_cleanup():
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await leave.wait()
            raise

    async def read():
        async with ctx.read_scope():
            await slow_cleanup()

    if kind == "capture":
        async with ctx.runtime_scope():
            permit = ctx.capture_runtime_scope()
        job = asyncio.create_task(connection())
    elif kind == "spawn":
        job = await ctx.spawn(slow_cleanup(), name="private-task")
    else:
        job = asyncio.create_task(read())
    try:
        async with asyncio.timeout(10):
            await entered.wait()
            await install(host, tmp_path / "target", "late")
            await host.wait_idle()
            waiting = host.read_update("late")
            assert waiting.state == "accepted" and not waiting.error
            assert waiting.handoff["phase"] == "drain_timeout" and waiting.handoff["timed_out"]
            blockers = waiting.handoff["blockers"]
            assert isinstance(blockers, list) and blockers[0]["kind"] == kind
            assert old.fiber.state == FiberState.UNLOADING and not job.done()
            assert host.reload_journal.pending_recovery()
            await install(host, tmp_path / "peer", "independent")
            await host.wait_idle()
            assert host.read_update("independent").state == "active" and not old.scope.closed
            leave.set()
            await asyncio.gather(job, return_exceptions=True)
            assert job.cancelled() == (kind != "capture")
            await host.wait_idle()
            final = host.read_update("late")
            assert final.state == "active" and final.handoff["timed_out"]
            assert not final.error and not final.previous_error
            assert old.scope.closed and not host.reload_journal.pending_recovery()
    finally:
        leave.set()
        await asyncio.gather(job, return_exceptions=True)
        await host.terminate_all()


async def test_plugin_cleanup_cannot_trigger_retry_by_reusing_drain_error_code(tmp_path):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    old = host.generation("target@lab")
    attempts = []

    async def cleanup():
        attempts.append("close")
        if len(attempts) == 1:
            raise CompositionError("OWNER_CALL_DRAIN_TIMEOUT", "private plugin failure")

    try:
        async with old.fiber.context.runtime_scope():
            await old.fiber.context.effect(lambda: cleanup)
            await install(host, tmp_path / "target", "similar-code")
            pending = host._handoffs["target@lab"].task
        result, = await asyncio.wait_for(asyncio.gather(pending, return_exceptions=True), 6)
        failed = host.read_update("similar-code")
        assert isinstance(result, Exception) and attempts == ["close"]
        assert failed.state == "failed" and not failed.handoff["timed_out"]
        assert "private" not in failed.error and failed.error == host.reload_journal.update("similar-code").error
        assert operation_status(host)["update_id"] == "similar-code"
        assert "private" not in str(operation_status(host)["error"])
        await host.retry_runtime_recovery("target@lab")
        assert attempts == ["close", "close"] and host.read_update("similar-code").state == "active"
    finally:
        await host.terminate_all()


@pytest.mark.parametrize("identity", ["reselect", "private/session/abc"])
async def test_newer_selection_of_original_input_supersedes_waiting_update(tmp_path, identity):
    host, _, _ = installed_host(tmp_path)
    await host.load_all()
    release(tmp_path / "target", "target")
    old = host.generation("target@lab")
    try:
        async with old.fiber.context.runtime_scope():
            receipt = await install(host, tmp_path / "target", identity)
            assert receipt.update_id == identity
            assert "private" not in json.dumps(receipt.handoff)
            assert "private" not in json.dumps(operation_status(host))
            selection = host._selection.read()
            assert selection is not None
            refs = host._selection_components(selection)
            original = old.input_ref
            assert original is not None
            host._selection.commit(tuple(original if ref == receipt.input_ref else ref for ref in refs),
                                   expected_ref=selection)
        await host.wait_idle()
        assert host.generation("target@lab") is old and not old.instance.module.STATE["closes"]
        status = host.read_update(identity)
        assert status.state == "superseded" and status.handoff["phase"] == "superseded"
        assert "private" not in json.dumps(status.handoff)
    finally:
        await host.terminate_all()


@pytest.mark.parametrize("action", ["disable", "uninstall"])
async def test_active_install_keeps_its_supersession_after_removal_and_boot(tmp_path, action):
    host, _, workspace = installed_host(tmp_path)
    owner = "target@lab"
    await host.load_all()
    try:
        release(tmp_path / "target", "target")
        prior = await install(host, tmp_path / "target", "before-removal")
        await host.wait_idle()
        assert host.read_update(prior.update_id).state == "active"
        if action == "disable":
            await host.set_plugin_enabled(owner, False)
        else:
            await host.uninstall(owner)
        await host.wait_idle()
        assert host.read_update(prior.update_id).state == "superseded"
    finally:
        await host.terminate_all()
    boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
    try:
        await boot.load_all()
        result = boot.read_update(prior.update_id)
        assert result.state == "superseded" and result.landed and result.input_ref == prior.input_ref
        assert result.selection == "not_selected" and not result.disabled_reason
    finally:
        await boot.terminate_all()


async def test_superseded_install_survives_same_input_reenable_next_handoff_and_boot(tmp_path):
    host, _, workspace = installed_host(tmp_path)
    owner = "target@lab"
    await host.load_all()
    try:
        release(tmp_path / "target", "target")
        async with host.generation(owner).fiber.context.runtime_scope():
            first = await install(host, tmp_path / "target", "cancelled-install")
            off = await host.set_plugin_enabled(owner, False, if_update=first.update_id)
            assert off["publication_state"] == "handoff_pending"
        await asyncio.wait_for(host.wait_idle(), 8)
        assert host.generation(owner) is None
        assert host.read_update(first.update_id).state == "superseded"
        await host.set_plugin_enabled(owner, True)
        assert host.generation(owner).input_ref == first.input_ref
        assert host.read_update(first.update_id).state == "superseded"
        release(tmp_path / "target", "target", "3")
        async with host.generation(owner).fiber.context.runtime_scope():
            latest = await install(host, tmp_path / "target", "latest-install")
        await asyncio.wait_for(host.wait_idle(), 8)
        assert status_for(host, owner)["last_handoff"]["update_id"] == latest.update_id
        assert host.read_update(first.update_id).state == "superseded"
    finally:
        await host.terminate_all()
    boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
    try:
        await boot.load_all()
        assert boot.read_update(first.update_id).state == "superseded"
        assert boot.read_update(latest.update_id).state == "active"
        assert boot.generation(owner).instance.version == "3"
    finally:
        await boot.terminate_all()


@pytest.mark.parametrize("fail_close", [True, False])
async def test_config_selection_reports_background_failure_and_recovery(tmp_path, fail_close):
    host, _, _ = installed_host(tmp_path, fail_close=fail_close)
    await host.load_all()
    owner = "target@lab"
    old = host.generation(owner)
    try:
        async with asyncio.timeout(8), old.fiber.context.runtime_scope():
            assert old.input_ref is not None
            await host.apply_config_input(owner, "edit", old.input_ref, {"mode": "edited"})
            await host.wait_idle()
            assert host.read_config_update(owner, "edit")["state"] == "selected"
            assert old.fiber.context.config.get("mode") is None
            applied = host._handoffs[owner].task
        outcome, = await asyncio.wait_for(asyncio.gather(applied, return_exceptions=True), 5)
        if fail_close:
            assert isinstance(outcome, Exception)
            row = host.read_config_update(owner, "edit")
            assert row["state"] == "failed" and "后台换代失败" in str(row["error"])
            await host.retry_runtime_recovery(owner)
        else:
            assert outcome is None
        assert host.read_config_update(owner, "edit")["state"] == "active"
        assert host.generation(owner).fiber.context.config.get("mode") == "edited"
        assert not host.reload_journal.pending_config_updates()
        if fail_close:
            # 配置换代沿用同一份代码，新实例的首次关闭也会触发夹具的故障。
            with pytest.raises(OSError, match="connection still open"):
                await host.terminate_all()
    finally:
        await host.terminate_all()


async def test_disabled_before_config_activation_keeps_superseded_receipt_after_boot(tmp_path):
    host, _, workspace = installed_host(tmp_path)
    await host.load_all()
    owner = "target@lab"
    old = host.generation(owner)
    try:
        async with asyncio.timeout(8), old.fiber.context.runtime_scope():
            assert old.input_ref is not None
            await host.apply_config_input(owner, "later", old.input_ref, {"mode": "later"})
            await host.wait_idle()
            assert host.read_config_update(owner, "later")["state"] == "selected"
            set_plugin_choice(workspace, owner, enabled=False)
        await asyncio.wait_for(host.wait_idle(), 4)
        assert host.generation(owner) is None
        assert host.read_config_update(owner, "later")["state"] == "superseded"
    finally:
        await host.terminate_all()
    boot = PluginManager([], workspace=workspace, installed_cache_root=tmp_path / "home/cache")
    try:
        await boot.load_all()
        row = boot.read_config_update(owner, "later")
        assert row["state"] == "superseded" and not row["error"] and not row["selected"]
        assert boot.generation(owner) is None
    finally:
        await boot.terminate_all()
