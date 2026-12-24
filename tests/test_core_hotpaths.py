"""Exercise hot paths with real composition, TLS and executor lifetimes."""
from __future__ import annotations

import asyncio
from collections import UserDict
import gc
from pathlib import Path
import ssl
import threading
import weakref

import certifi
import pytest

from agent.plugin_composition import CompositionError, CompositionRoot, Context, PluginRuntime, ServiceKey
from core.common.file_io import run_file_io
from core.common.frozen_json import freeze_json, json_value
from core.net.http import SharedHttpResources, default_ssl_context


def runtime(name: str, generation: str = "1") -> PluginRuntime:
    return PluginRuntime(name, generation, Path("."), Path("."), Path("."), {})


async def test_origins_validate_caller_and_contributors_across_reload() -> None:
    root = CompositionRoot("current")
    other = CompositionRoot("foreign")
    key = ServiceKey[str]("source")

    async def provide(ctx: Context) -> None:
        await ctx.provide(key, "value")

    try:
        source = await root.mount(provide, name="source", runtime=runtime("source"))
        consumer = await root.mount(lambda _: None, inject=(key,), name="consumer", runtime=runtime("consumer"))
        extra = await root.mount(lambda _: None, name="extra", runtime=runtime("extra"))
        foreign = await other.mount(lambda _: None, name="extra", runtime=runtime("extra"))
        old = consumer.context
        with old.call_scope():
            for _ in range(2):
                result = root.context.service_origins(key, contributors=(extra.context,))
                assert [item.plugin_id for item in result] == ["extra", "source"]
            with pytest.raises(CompositionError, match="不属于当前 Root"):
                root.context.service_origins(key, contributors=(foreign.context,))
            assert len(root.context.service_origins(key)) == 1
        with pytest.raises(CompositionError, match="实际调用许可"):
            root.context.service_origins(key)
        with extra.context.call_scope(), pytest.raises(CompositionError, match="未声明"):
            root.context.service_origins(key)
        await source.dispose()
        await root.mount(provide, name="source", runtime=runtime("source", "2"))
        with consumer.context.call_scope():
            assert root.context.service_origins(key)[0].generation_id == "2"
            with pytest.raises(CompositionError, match="已被替换"):
                root.context.service_origins(key, contributors=(old,))
            root.context.service_origins(key, contributors=(extra.context,))
        await extra.dispose()
        with consumer.context.call_scope(), pytest.raises(CompositionError, match="不属于当前 Root"):
            root.context.service_origins(key, contributors=(extra.context,))
    finally:
        await other.dispose()
        await root.dispose()


async def test_origins_follow_nested_dynamic_contributors() -> None:
    root = CompositionRoot("dynamic")
    base, top = ServiceKey[str]("base"), ServiceKey[str]("top")
    selection: tuple[Context, ...] = ()
    branch = ServiceKey[str]("branch")
    calls: list[str] = []

    def choose() -> tuple[Context, ...]:
        calls.append("base")
        return selection

    def nested() -> tuple[Context, ...]:
        calls.append("branch")
        return ()

    async def provide_branch(ctx: Context) -> None:
        await ctx.provide(branch, "branch", binding_contributors=nested)

    async def provide_base(ctx: Context) -> None:
        await ctx.provide(base, "base", binding_contributors=choose)

    async def provide_top(ctx: Context) -> None:
        await ctx.provide(top, "top")

    try:
        await root.mount(provide_base, name="base", runtime=runtime("base"))
        await root.mount(provide_top, name="top", inject=(base,), runtime=runtime("top"))
        await root.mount(provide_branch, name="branch", runtime=runtime("branch"))
        extra = await root.mount(lambda _: None, name="extra", runtime=runtime("extra"), inject=(branch,))
        consumer = await root.mount(lambda _: None, inject=(top,), name="reader")
        with consumer.context.call_scope():
            assert [i.plugin_id for i in root.context.service_origins(top)] == ["base", "top"]
            selection = (extra.context,)
            for _ in range(2):
                assert [i.plugin_id for i in root.context.service_origins(top)] == ["base", "branch", "extra", "top"]
            selection = ()
            assert [i.plugin_id for i in root.context.service_origins(top)] == ["base", "top"]
            assert calls == ["base", "base", "branch", "base", "branch", "base"]
    finally:
        await root.dispose()


def test_json_value_preserves_container_and_scalar_contracts() -> None:
    class Items(tuple):
        pass

    marker = object()
    unchanged = [(1,)]
    nested = UserDict({"a": Items((freeze_json({"b": [1, True, None, 2.5]}),))})
    value = {"nested": nested, "items": unchanged, "unsupported": marker}
    result = json_value(value)
    assert result == {"nested": {"a": [{"b": [1, True, None, 2.5]}]}, "items": unchanged, "unsupported": marker}
    assert isinstance(result, dict) and result is not value and result["items"] is unchanged
    assert json_value({1: ("x",)}) == {1: ["x"]}
    assert json_value(float("inf")) == float("inf")


async def test_shared_tls_respects_ca_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "SSLKEYLOGFILE"):
        monkeypatch.delenv(key, raising=False)
    default = default_ssl_context()
    assert default is default_ssl_context()
    assert default.check_hostname and default.verify_mode == ssl.CERT_REQUIRED
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    assert default_ssl_context().get_ca_certs() == []
    bundle = tmp_path / "ca.pem"
    bundle.write_bytes(Path(certifi.where()).read_bytes())
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
    assert default_ssl_context().get_ca_certs() == default.get_ca_certs()
    bundle.write_text("invalid")
    with pytest.raises(ssl.SSLError):
        SharedHttpResources()
    assert default_ssl_context(trust_env=False) is default
    monkeypatch.delenv("SSL_CERT_FILE")
    monkeypatch.delenv("SSL_CERT_DIR")
    resources = SharedHttpResources()
    await resources.aclose()
    assert default_ssl_context() is default


async def _contend() -> None:
    """Cancel an active worker while a fifth operation waits for a physical slot."""
    loop = asyncio.get_running_loop()
    started = asyncio.Queue[int]()
    release = threading.Event()

    def work(index: int) -> int:
        loop.call_soon_threadsafe(started.put_nowait, index)
        if not release.wait(10):
            raise TimeoutError("test worker was not released")
        return index

    queued = asyncio.Event()

    async def fifth() -> int:
        queued.set()
        return await run_file_io(lambda: work(4))

    tasks = [asyncio.create_task(run_file_io(lambda i=i: work(i))) for i in range(4)]
    try:
        assert {await started.get() for _ in range(4)} == set(range(4))
        tasks.append(asyncio.create_task(fifth()))
        tasks[0].cancel()
        await queued.wait()
        assert not tasks[0].done() and started.empty()
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1:] == [1, 2, 3, 4]
    assert await run_file_io(lambda: 42) == 42


def test_contended_file_io_does_not_retain_closed_loop() -> None:
    with asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner:
        loop_ref = weakref.ref(runner.get_loop())
        runner.run(asyncio.wait_for(_contend(), 15))
    del runner
    gc.collect()
    assert loop_ref() is None
