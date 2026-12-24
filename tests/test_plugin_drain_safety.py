"""Regression tests for the plugin source gate and its host cache."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from agent.plugins import drain_safety
from agent.plugins.drain_safety import PluginDrainSafetyError, check_drain_safety_source
from agent.plugins.input_preparation import check_plugin_source
from agent.plugins.static_manifest import PluginSourceCompileError


@pytest.fixture
def plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path / "cache"))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    root = tmp_path / "example"
    root.mkdir()
    return root


def test_clean_fact_survives_restart_and_expires(plugin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a fresh interpreter and observe real AST parses through Python's audit hook."""
    source = plugin / "plugin.py"
    source.write_text("with ctx.runtime_scope():\n    save()\n", encoding="utf-8")
    check_plugin_source(plugin)
    script = """
import sys
from pathlib import Path
from agent.plugins import drain_safety
from agent.plugins.input_preparation import check_plugin_source
sys.pycache_prefix = sys.argv[2]
sys.dont_write_bytecode = False
drain_safety.DRAIN_SAFETY_RULE_VERSION += int(sys.argv[3])
def audit(event, args):
    if event == 'compile' and args[1] == 'plugin.py':
        print('parse')
sys.addaudithook(audit)
check_plugin_source(Path(sys.argv[1]), enforce_drain_safety=True)
"""
    for bump, expected in [(0, ""), (1, "parse\n"), (1, "")]:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(plugin), str(sys.pycache_prefix), str(bump)],
            cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True,
        )
        assert result.stdout == expected
    monkeypatch.setattr(drain_safety, "DRAIN_SAFETY_RULE_VERSION", drain_safety.DRAIN_SAFETY_RULE_VERSION + 1)
    source.write_text("with ctx.runtime_scope():\n    StreamingResponse(data)\n", encoding="utf-8")
    with pytest.raises(PluginDrainSafetyError, match="plugin.py:2: DRAIN002"):
        check_plugin_source(plugin, enforce_drain_safety=True)


def test_warning_never_suppresses_install_failure(plugin: Path, caplog: pytest.LogCaptureFixture) -> None:
    text = "# SAFETY(drain)\ncreate_task(ctx.entrypoint(work)())\n"
    (plugin / "a.py").write_text(text, encoding="utf-8")
    check_plugin_source(plugin)
    assert "a.py:1: DRAIN003" in caplog.text
    (plugin / "sub").mkdir()
    (plugin / "sub/b.py").write_text(text, encoding="utf-8")
    with pytest.raises(PluginDrainSafetyError) as failure:
        check_plugin_source(plugin, enforce_drain_safety=True)
    assert [line.split(": ")[0:2] for line in str(failure.value).splitlines()[1:]] == [
        ["a.py:1", "DRAIN003"], ["a.py:2", "DRAIN001"],
        ["sub/b.py:1", "DRAIN003"], ["sub/b.py:2", "DRAIN001"],
    ]


@pytest.mark.parametrize(("text", "error"), [
    ('value = "# SAFETY(drain)"\n# SAFETY(drain): x\n', "2: DRAIN003"),
    ("with ctx.ｃａｌｌ_scope():\n    EventSourceResponse(data)\n", "2: DRAIN002"),
    ("@ctx.entrypoint\nasync def task():\n    while True:\n        await read()\n", "3: DRAIN002"),
    ("ensure_future(ctx.entrypoint(run)())\n", "1: DRAIN001"),
])
def test_drain_triggers(plugin: Path, text: str, error: str) -> None:
    (plugin / "plugin.py").write_text(text, encoding="utf-8")
    with pytest.raises(PluginDrainSafetyError, match=error):
        check_plugin_source(plugin, enforce_drain_safety=True)


def test_valid_comment_and_corrupt_fact(plugin: Path) -> None:
    (plugin / "plugin.py").write_text(
        "# SAFETY(drain): write state under a 1s timeout\n# details\n"
        "with ctx.call_scope():\n    StreamingResponse(data)\n", encoding="utf-8",
    )
    check_plugin_source(plugin, enforce_drain_safety=True)
    fact, = (plugin.parent / "cache/compile-facts").iterdir()
    original = fact.read_bytes()
    for invalid in (b"1", original[:-1]):
        fact.write_bytes(invalid)
        check_plugin_source(plugin, enforce_drain_safety=True)
        assert fact.read_bytes() == original


@pytest.mark.parametrize("source", [b"\xff", b"if (", b"# coding: unicode_escape\nx = \\u0031\n"])
def test_invalid_source_cannot_pass(plugin: Path, source: bytes) -> None:
    (plugin / "plugin.py").write_bytes(source)
    with pytest.raises(PluginSourceCompileError, match="插件源码无法编译: .*plugin.py"):
        check_plugin_source(plugin)


def test_standalone_scanner_still_checks_syntax() -> None:
    with pytest.raises(PluginSourceCompileError, match="插件源码无法编译: invalid.py"):
        check_drain_safety_source("x = (", "invalid.py")
