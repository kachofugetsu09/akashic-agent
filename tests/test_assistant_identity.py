"""Regression tests for assistant_identity plugin, UI branding, Self-CLI, prompt, notifications, and login branding."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
import pytest

from agent.plugin_composition.config_input import save_config
from agent.plugins.manager import PluginManager
from plugins.akashic_clients.chat_api import create_chat_app
from plugins.akashic_clients.channel import WebChatChannel
from plugins.assistant_identity.contract import ASSISTANT_IDENTITY, DEFAULT_ASSISTANT_NAME
from plugins.assistant_identity.plugin import normalize_identity_values
from plugins.context.contract import MATERIALS_V4
from plugins.operations.contract import OPERATIONS_V1
from plugins.prompt.text import build_identity
from plugins.ui.contract import UI, WEB_UI
from plugins.web_auth.app import create_app
from plugins.web_auth.state import OwnerAuth
from tests.fixtures.plugin_workspace import initialize_plugin_workspace


def _copy_plugins(repo_root: Path, dest: Path, names: tuple[str, ...]) -> None:
    for name in names:
        shutil.copytree(
            repo_root / "plugins" / name,
            dest / name,
            ignore=shutil.ignore_patterns("__pycache__", "web_module.js", "web_module.css"),
        )
    # Clean checkout / Python CI runs without npm build; provide minimal valid web_module.js stub.
    stub = dest / "assistant_identity" / "web_module.js"
    if (dest / "assistant_identity").exists():
        stub.write_text("export function activate() {}\n", encoding="utf-8")


async def _wait_active(ops, request_id: str) -> None:
    last: dict[str, object] = {}
    for attempt in range(50):
        await asyncio.sleep(0.1)
        receipt = await ops.invoke(
            ["identity", "receipt", "--request_id", request_id],
            actor="agent",
            session_id="s1",
            request_id=f"poll-{request_id}-{attempt}",
        )
        assert receipt.ok is True
        last = dict(receipt.data)
        if last.get("state") == "active":
            return
        if last.get("state") == "failed":
            raise AssertionError(f"config request {request_id} failed: {last}")
    raise AssertionError(f"config request {request_id} did not become active: {last}")


@pytest.mark.asyncio
async def test_assistant_identity_self_cli_ui_and_prompt(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sources = tmp_path / "plugins"
    workspace = tmp_path / "workspace"
    initialize_plugin_workspace(workspace)
    save_config(workspace / "plugin-data/context-builtin", {"prompt_sources": {"default_prompt": "prompt"}})
    _copy_plugins(
        repo_root,
        sources,
        ("ledger", "content", "context", "operations", "ui", "assistant_identity", "prompt"),
    )

    host = PluginManager(
        [sources],
        workspace=workspace,
        installed_cache_root=tmp_path / "home/cache",
    )
    await host.load_all()
    try:
        root = host.live_root
        assert root is not None

        assert root.context.require(ASSISTANT_IDENTITY).name() == DEFAULT_ASSISTANT_NAME
        assert root.context.require(UI).branding().assistant_name == DEFAULT_ASSISTANT_NAME

        ops = root.context.require(OPERATIONS_V1)
        shown = await ops.invoke(["identity", "show"], actor="agent", session_id="s1", request_id="r1")
        assert shown.ok is True
        assert DEFAULT_ASSISTANT_NAME in shown.summary

        # Invalid control characters must be rejected cleanly.
        bad = await ops.invoke(["identity", "set", "--name", "bad\nname"], actor="agent", session_id="s1", request_id="r2")
        assert bad.ok is False

        # Agent renames via self CLI; operation request_id is propagated as config request_id.
        updated = await ops.invoke(
            ["identity", "set", "--name", "Masuko", "--expose_on_login", "true"],
            actor="agent",
            session_id="s1",
            request_id="req-masuko-1",
        )
        assert updated.ok is True
        assert "后台生效中" in updated.summary
        request_id = str(updated.data["request_id"])
        assert request_id == "req-masuko-1"
        await _wait_active(ops, request_id)

        assert root.context.require(ASSISTANT_IDENTITY).name() == "Masuko"
        assert root.context.require(ASSISTANT_IDENTITY).expose_on_login() is True
        assert root.context.require(UI).branding().assistant_name == "Masuko"

        state = await root.context.require(WEB_UI).state()
        assert state["assistantName"] == "Masuko"
        bootstrap = json.loads((await root.context.require(WEB_UI).bootstrap()).decode("utf-8"))
        assert bootstrap["assistantName"] == "Masuko"

        async with root.context.require(MATERIALS_V4).bind() as view:
            materials = await view.prepare((), "akashic")
        assert "Masuko" in str(materials["system_prompt"])

        # During reload gap (assistant_identity temporarily absent while updating=True), prompt must not fail with UNDECLARED_SERVICE and keeps last name.
        saved_provider = root._providers.pop(ASSISTANT_IDENTITY, None)
        saved_operation = host._operation
        try:
            host._operation = SimpleNamespace(task=SimpleNamespace(done=lambda: False))  # type: ignore[assignment]
            async with root.context.require(MATERIALS_V4).bind() as view:
                gap_materials = await view.prepare((), "akashic")
            assert "当前显示名称：Masuko" in str(gap_materials["system_prompt"])
            host._operation = None
            async with root.context.require(MATERIALS_V4).bind() as view:
                stopped_materials = await view.prepare((), "akashic")
            assert "当前显示名称：Akashic" in str(stopped_materials["system_prompt"])
        finally:
            if saved_provider is not None:
                root._providers[ASSISTANT_IDENTITY] = saved_provider
            host._operation = saved_operation

        # During reload gap (brandings cleared while updating=True), UI keeps last published name instead of flashing Akashic.
        ui_registry: Any = root.context.require(UI)
        saved_brandings = dict(ui_registry._brandings)
        orig_is_updating = ui_registry._is_updating
        try:
            ui_registry._brandings.clear()
            ui_registry._is_updating = lambda: True
            assert ui_registry.branding().assistant_name == "Masuko"
            ui_registry._is_updating = lambda: False
            assert ui_registry.branding().assistant_name == DEFAULT_ASSISTANT_NAME
        finally:
            ui_registry._brandings.update(saved_brandings)
            ui_registry._is_updating = orig_is_updating

        # Literal "Akashic" and empty string both clear explicit override back to default.
        reset = await ops.invoke(
            ["identity", "set", "--name", "Akashic"],
            actor="agent",
            session_id="s1",
            request_id="r5",
        )
        assert reset.ok is True
        await _wait_active(ops, str(reset.data["request_id"]))
        assert root.context.require(ASSISTANT_IDENTITY).name() == DEFAULT_ASSISTANT_NAME
        assert root.context.require(UI).branding().assistant_name == DEFAULT_ASSISTANT_NAME
    finally:
        await host.terminate_all()


def test_normalize_identity_values_clears_default_literal() -> None:
    assert normalize_identity_values({"name": "  Akashic  "}) == {"name": ""}
    assert normalize_identity_values({"name": "  小汐 "}) == {"name": "小汐"}
    assert normalize_identity_values({"expose_on_login": True}) == {"expose_on_login": True}


def test_public_shell_state_never_exposes_assistant_name(tmp_path: Path) -> None:
    class _FakeWebUi:
        async def bootstrap(self) -> bytes:
            return b"{}"

        async def state(self) -> dict[str, str | bool]:
            return {"snapshotId": "s1", "catalogId": "0" * 64, "assistantName": "SecretName", "updating": False}

        async def module_asset(self, plugin_id: str, sha256: str) -> str:
            raise KeyError(plugin_id)

    @asynccontextmanager
    async def _message_scope():
        yield object()

    app = create_chat_app(
        workspace=tmp_path,
        channel=WebChatChannel(),
        web_ui_provider=_FakeWebUi(),
        message_scope=_message_scope,
    )
    client = TestClient(app)
    resp = client.get("/api/shell/state")
    assert resp.status_code == 200
    payload = resp.json()
    assert "assistantName" not in payload
    assert payload["chatReady"] is True


def test_build_identity_includes_custom_name(tmp_path: Path) -> None:
    default_text = build_identity(workspace=tmp_path)
    assert "当前显示名称：Akashic" in default_text

    custom_text = build_identity(workspace=tmp_path, assistant_name="Masuko")
    assert "当前显示名称：Masuko" in custom_text
    assert "覆盖默认名称「Akashic」" in custom_text


def test_web_auth_login_branding_preserves_username_and_escapes_script(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    auth = OwnerAuth(tmp_path / "web-auth")
    auth.ensure()
    exposed: list[str | None] = [None]
    app = create_app(
        auth,
        repo_root / "plugins/web_auth/login.html",
        branding_name=lambda: exposed[0],
    )
    client = TestClient(app)

    default_html = client.get("/_auth/login").text
    assert "<title>登录 · Akashic</title>" in default_html
    assert 'value="akashic"' in default_html

    exposed[0] = "Masuko"
    custom_html = client.get("/_auth/login").text
    assert "<title>登录 · Masuko</title>" in custom_html
    assert "这台 Masuko 只对主人开放。" in custom_html
    assert 'value="akashic"' in custom_html
    assert "~/.local/bin/akashic-release login" in custom_html

    # Turning off expose_on_login reverts login page back to Akashic.
    exposed[0] = None
    reverted_html = client.get("/_auth/login").text
    assert "<title>登录 · Akashic</title>" in reverted_html
    assert "Masuko" not in reverted_html

    # Names containing HTML comment/script breakers must be escaped in both HTML & inline JS.
    exposed[0] = "<!--<script>alert(1)</script>"
    injected_html = client.get("/_auth/login").text
    assert "<!--<script>" not in injected_html
    assert "\\u003c!--\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in injected_html
