"""冷编译、模块隔离与公共合同身份。"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from agent.plugins.importer import FreshSourceLoader, ensure_source_compiles
from agent.plugins.public_contracts import PublicContracts, _contract_digest
from agent.plugins.source_resolver import ResolvedPluginSource


def test_prepared_code_executes_in_independent_modules(tmp_path: Path) -> None:
    path = tmp_path / "plugin.py"
    path.write_bytes(b"items = [1]\n")
    stamp = path.stat()
    ensure_source_compiles(path.read_bytes(), str(path))
    loader = FreshSourceLoader(path)
    first, second = ModuleType("first"), ModuleType("second")
    loader.exec_module(first)
    first.items.append(2)
    loader.exec_module(second)
    assert first.items == [1, 2] and second.items == [1]
    path.write_bytes(b"items = [3]\n")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    loader.exec_module(second)
    assert second.items == [3] and first.items == [1, 2]


def test_checked_bytecode_across_interpreters(tmp_path: Path) -> None:
    """同一文件分别验证优化级别与源码变化。"""
    path = tmp_path / "plugin.py"
    cache = tmp_path / "pyc"
    script = """
from pathlib import Path
import sys
from types import ModuleType
from agent.plugins.importer import FreshSourceLoader
sys.pycache_prefix = sys.argv[2]
sys.dont_write_bytecode = False
module = ModuleType('sample')
FreshSourceLoader(Path(sys.argv[1])).exec_module(module)
print(module.value)
"""
    def load(*flags: str) -> str:
        return subprocess.check_output(
            [sys.executable, "-B", *flags, "-c", script, str(path), str(cache)],
            cwd=Path(__file__).resolve().parents[1], text=True,
        ).strip()

    path.write_bytes(b"value = (1, __debug__)\n")
    assert load() == "(1, True)"
    assert load("-O") == "(1, False)"
    files = list(cache.rglob("plugin.*.pyc"))
    assert len(files) == 2
    header = importlib.util.MAGIC_NUMBER + (3).to_bytes(4, "little") + importlib.util.source_hash(path.read_bytes())
    assert all(file.read_bytes().startswith(header) for file in files)
    path.write_bytes(b"value = (2, __debug__)\n")
    assert load() == "(2, True)"


def test_contract_registration_ignores_only_leading_docs(tmp_path: Path) -> None:
    """文档改动保留身份，注解改变要求重启。"""
    registry = PublicContracts()
    source = ResolvedPluginSource(tmp_path, "builtin", plugin_name="boot_contract_example")
    path = tmp_path / "contract.py"
    path.write_text(
        "'module'\nclass C:\n    'type'\n    def f(self, x: int):\n        'sync'\n"
        "    async def g(self):\n        'async'\n        return 1\n",
    )
    try:
        assert not registry.register([source])
        path.write_text(
            "# note\n\nclass C:\n def f(self,x:int): pass\n async def g(self): return 1\n",
        )
        assert not registry.register([source])
        stamp = path.stat()
        path.write_text(path.read_text().replace("int", "str"))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert registry.register([source]) == {"boot_contract_example"}
    finally:
        if registry in sys.meta_path:
            sys.meta_path.remove(registry)


@pytest.mark.parametrize(("left", "right"), [
    ("1", "1.0"), ("True", "1"), ("b'x'", "'x'"), ("None", "'None'"),
    ("[1, 23]", "[12, 3]"), ("[[1], [2, 3]]", "[[1, 2], [3]]"),
    ("f(a, b)", "f(b, a)"), ("a + b", "a - b"), ("a[:x]", "a[x:]"),
    (r"['a\0', 'b']", r"['a', '\0b']"), ("[')', '[]']", "[')[]']"),
    ("'first'\n'after'", "'first'\n'other'"),
])
def test_contract_structure_is_unambiguous(tmp_path: Path, left: str, right: str) -> None:
    path = tmp_path / "contract.py"
    path.write_text("x = " + left)
    previous = _contract_digest(path)
    path.write_text("x = " + right)
    assert _contract_digest(path) != previous


def test_contract_syntax_error_uses_original_bytes(tmp_path: Path) -> None:
    path = tmp_path / "contract.py"
    for source in (b"def (", b"def (\n"):
        path.write_bytes(source)
        assert _contract_digest(path) == hashlib.sha256(source).digest()
