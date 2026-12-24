"""Exercise real plugin discovery, inotify delivery and shutdown on temporary trees."""
from __future__ import annotations

import asyncio
import ctypes
import os
from pathlib import Path
import threading

import pytest

from agent.plugin_composition.config_input import save_config
from agent.plugins import fs_watch
from agent.plugins.bundles import plugin_choices, set_plugin_choice
from agent.plugins.fs_watch import InotifyTreeWatcher
from agent.plugins.manager import PluginManager
from agent.plugins.watcher import PluginWatcher
from tests.fixtures.plugin_workspace import initialize_plugin_workspace


def source(version: str) -> str:
    return (
        f"api_version = 3\nname = 'sample'\nversion = {version!r}\n"
        "async def apply(ctx):\n    return None\n"
    )


def test_disabled_duplicate_and_failed_roots(tmp_path: Path) -> None:
    """Skipped and invalid roots still contribute to the same disk fingerprint."""
    workspace = tmp_path / "workspace"
    initialize_plugin_workspace(workspace)
    _ = set_plugin_choice(workspace, "sample", enabled=False)
    for name, content in (("a", source("1")), ("b", source("2")), ("broken", "def bad(:")):
        root = tmp_path / name
        root.mkdir()
        _ = (root / "plugin.py").write_text(content)
    manager = PluginManager([tmp_path], workspace=workspace)
    first = manager.watch_revision()
    assert "sample" in first and any(key.startswith("source:") for key in first)
    assert manager._watch_fingerprint == manager._watch_probe(plugin_choices(workspace))
    assert manager.watch_revision() == first
    _ = (tmp_path / "broken/plugin.py").write_text(source("fixed").replace("sample", "fixed"))
    assert "fixed" in manager.watch_revision()
    assert manager._watch_fingerprint == manager._watch_probe(plugin_choices(workspace))


@pytest.mark.asyncio
@pytest.mark.parametrize("poll", [False, True])
async def test_live_reload(tmp_path: Path, poll: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reload through inotify or exhausted-budget polling without a manual scan."""
    workspace = tmp_path / "workspace"
    initialize_plugin_workspace(workspace)
    root = tmp_path / "sample"
    root.mkdir()
    entry = root / "plugin.py"
    _ = entry.write_text(source("1"))
    manager = PluginManager([root], workspace=workspace)
    if poll:
        monkeypatch.setattr(fs_watch, "_MAX_WATCHES", 0)
    notifications = asyncio.Event()

    async def notified() -> None:
        notifications.set()

    async def published() -> None:
        _ = await asyncio.wait_for(notifications.wait(), 5)
        notifications.clear()

    await manager.load_all()
    watcher = PluginWatcher(
        manager, baseline_revision=manager.watch_revision(), after_reconcile=notified,
        debounce_seconds=0, interval_seconds=0.02, backstop_seconds=60,
    )
    task = asyncio.create_task(watcher.run())
    try:
        _ = entry.write_text(source("release-2"))
        await published()
        current = manager.generation("sample")
        assert current is not None and current.static_manifest is not None
        assert current.static_manifest.version == "release-2"
        assert (watcher._events is None) == poll
        nested = root / "nested"
        nested.mkdir()
        await published()
        _ = (nested / "part.py").write_text("value = 3")
        await published()
        updated = manager.generation("sample")
        assert updated is not None and updated is not current
        save_config(updated.data_dir, {"message": "changed"})
        await published()
        latest = manager.generation("sample")
        assert latest is not None and latest.config_revision != updated.config_revision
    finally:
        watcher.stop()
        await watcher.wait_stopped()
        await task
        await manager.terminate_all()


@pytest.mark.asyncio
async def test_missing_root_move_in_and_kernel_watch_loss(tmp_path: Path) -> None:
    """Re-arm an unchanged target after creation, a directory move and IN_IGNORED."""
    root = tmp_path / "pending"
    changed = asyncio.Event()
    events = InotifyTreeWatcher(changed.set, exclude=lambda _: False)

    async def refresh() -> None:
        await events.refresh(lambda: ((root,), ()))
        changed.clear()

    assert events.start()
    try:
        await refresh()
        root.mkdir()
        _ = await asyncio.wait_for(changed.wait(), 2)
        await refresh()
        incoming = tmp_path / "incoming"
        incoming.mkdir()
        nested = incoming.rename(root / "nested")
        _ = await asyncio.wait_for(changed.wait(), 2)
        await refresh()
        fd = events._fd
        assert fd is not None
        wd = next(wd for wd, path in events._tree_dirs.items() if path == str(nested))
        assert ctypes.CDLL(None).inotify_rm_watch(fd, wd) == 0
        _ = await asyncio.wait_for(changed.wait(), 2)
        await refresh()
        _ = (nested / "code.py").write_text("value = 1")
        _ = await asyncio.wait_for(changed.wait(), 2)
    finally:
        events.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["stop", "cancel", "close"])
async def test_stop_during_target_update(
    tmp_path: Path, action: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Park the real worker before adding watches and verify fd ownership."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    manager = PluginManager([tmp_path], workspace=tmp_path)
    targets = manager.watch_targets

    def blocked() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        _ = loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise RuntimeError("loop blocked during target update")
        return targets()

    monkeypatch.setattr(manager, "watch_targets", blocked)
    watcher = PluginWatcher(manager)
    task = asyncio.create_task(watcher.run())
    try:
        _ = await asyncio.wait_for(entered.wait(), 2)
        events = watcher._events
        assert events is not None and events._fd is not None
        fd = events._fd
        if action == "close":
            events.close()
        if action == "cancel":
            _ = task.cancel()
            await asyncio.sleep(0)
            _ = task.cancel()
        watcher.stop()
        assert not watcher._stopped.is_set()
        _ = os.fstat(fd)
    finally:
        release.set()
        watcher.stop()
        await asyncio.wait_for(watcher.wait_stopped(), 5)
        if action == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    assert not events.active
    with pytest.raises(OSError):
        _ = os.fstat(fd)


@pytest.mark.asyncio
async def test_config_parent_recreated_after_removal(tmp_path: Path) -> None:
    """A replaced data directory must not silently lose its file watch."""
    config = tmp_path / "data" / "config.input.json"
    config.parent.mkdir()
    changed = asyncio.Event()
    events = InotifyTreeWatcher(changed.set, exclude=lambda _: False)

    async def refresh() -> None:
        await events.refresh(lambda: ((), (config,)))
        changed.clear()

    assert events.start()
    try:
        await refresh()
        config.parent.rmdir()
        _ = await asyncio.wait_for(changed.wait(), 2)
        await refresh()
        config.parent.mkdir()
        _ = await asyncio.wait_for(changed.wait(), 2)
        await refresh()
        _ = config.write_text("{}")
        _ = await asyncio.wait_for(changed.wait(), 2)
    finally:
        events.close()
