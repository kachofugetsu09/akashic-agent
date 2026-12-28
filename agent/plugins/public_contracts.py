"""从已解析插件源码发布公共合同，类型身份在本进程内保持不变。"""
from __future__ import annotations

import ast
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from collections.abc import Iterable
from typing import cast

from agent.plugins.importer import FreshSourceLoader
from agent.plugins.input_preparation import SOURCE_EXCLUDED_NAMES
from agent.plugins.manifest import plugins_root
from agent.plugins.source_resolver import ResolvedPluginSource


# 摘要算法指纹：同一源码只在算法与 Python 实现不变时复用缓存摘要。
@lru_cache(maxsize=1)
def _digest_fingerprint() -> str | None:
    try:
        parser = Path(__file__).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(sys.implementation.cache_tag.encode() + b"\0" + parser).hexdigest()[:16]


def _digest_fact_path(source: bytes) -> Path | None:
    fingerprint = _digest_fingerprint()
    if fingerprint is None:
        return None
    try:
        root = plugins_root()
    except ValueError:
        return None
    digest = hashlib.sha256(source).hexdigest()
    return root / "contract-digests" / fingerprint / f"{digest}.json"


def _read_digest_fact(source: bytes) -> bytes | None:
    """读回的内容必须是合法摘要；任何损坏都当作未命中重新计算。"""
    path = _digest_fact_path(source)
    if path is None:
        return None
    try:
        value = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if len(value) != 64:
        return None
    try:
        digest = bytes.fromhex(value)
    except ValueError:
        return None
    return digest if len(digest) == 32 else None


# 只读安装目录或并发写失败时静默放弃缓存，摘要仍然每次现算。
def _write_digest_fact(source: bytes, digest: bytes) -> None:
    path = _digest_fact_path(source)
    if path is None or sys.dont_write_bytecode:
        return
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = temporary.write_text(digest.hex(), encoding="ascii")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass(frozen=True, slots=True)
class _ContractSource:
    source: bytes
    # 路径只用于解析诊断，相同内容可跨路径复用。
    path: Path = field(compare=False)


@lru_cache(maxsize=256)
def _node_header(cls: type[ast.AST]) -> bytes:
    # 节点类型和字段名均为标识符，按声明顺序记录字段。
    return f"({cls.__name__}:{','.join(cls._fields)};".encode()


def _structure_digest(tree: ast.Module) -> bytes:
    """按字段顺序计算结构摘要，忽略位置和开头的文档字符串。"""
    digest = hashlib.sha256()
    update = digest.update

    def visit(value: object) -> None:
        if isinstance(value, ast.AST):
            # 1. 只处理允许文档字符串的四种作用域。
            if isinstance(value, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = value.body
                if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                        and isinstance(body[0].value.value, str)):
                    value.body = body[1:] or [ast.Pass()]
            # 2. 节点与列表分别标记边界，以区分嵌套与空字段。
            update(_node_header(type(value)))
            for name in value._fields:
                visit(getattr(value, name))
            update(b")")
        elif isinstance(value, list):
            update(b"[")
            for item in cast(list[object], value):
                visit(item)
            update(b"]")
        else:
            # repr 会转义空字符，并区分布尔、整数、浮点数和字符串。
            update(b"=")
            update(repr(value).encode())
            update(b"\0")

    visit(tree)
    return digest.digest()


def _contract_digest(path: Path) -> bytes:
    return _source_digest(_ContractSource(path.read_bytes(), path))


@lru_cache(maxsize=128)
def _source_digest(item: _ContractSource) -> bytes:
    """只按完整源码字节复用摘要。"""
    source = item.source
    cached = _read_digest_fact(source)
    if cached is not None:
        return cached
    try:
        tree = ast.parse(source, filename=str(item.path))
    except SyntaxError:
        # 语法错误留给该插件自己的导入失败，不在登记阶段拖垮其他插件。
        return hashlib.sha256(source).digest()
    digest = _structure_digest(tree)
    _write_digest_fact(source, digest)
    return digest


@dataclass(frozen=True)
class _Contract:
    owner: str
    path: Path
    digest: bytes


@lru_cache(maxsize=512)
def _imports(source: bytes) -> frozenset[str]:
    """只识别插件公共命名空间，包含子模块、函数体与字面量动态导入。"""
    if b"plugins" not in source:
        return frozenset()
    try:
        tree = ast.parse(source)
    except (SyntaxError, UnicodeError):
        return frozenset()  # 留给源码准备报告。
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call) and node.args:
            arg = node.args[0]
            if (isinstance(arg, ast.Constant) and isinstance(arg.value, str) and (
                isinstance(node.func, ast.Name) and node.func.id in {"__import__", "import_module"}
                or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
            )):
                modules.add(arg.value)
    return frozenset(name.split(".")[1] for name in modules if name.startswith("plugins."))


def _providers(root: Path) -> set[str]:
    names: set[str] = set()
    for directory, children, files in os.walk(root):
        children[:] = [name for name in children if name not in SOURCE_EXCLUDED_NAMES]
        for name in files:
            path = Path(directory) / name
            if name.endswith(".py") and not path.is_symlink():
                try:
                    names.update(_imports(path.read_bytes()))
                except FileNotFoundError:
                    continue
    return names


class PublicContracts(importlib.abc.MetaPathFinder):
    """只加载 contract.py，不执行插件包入口或 generation 的业务模块。"""

    def __init__(self) -> None:
        self._files: dict[str, _Contract] = {}
        self._roots: dict[str, Path] = {}
        self._changed: set[str] = set()

    def restart_required(self, source: ResolvedPluginSource) -> bool:
        """从候选源码沿合同依赖查找，顺序与包名、旧 Fiber 的注入图无关。"""
        self.register((source,))
        if not self._changed:
            return False
        seen: set[str] = set()
        pending = {source.plugin_name.replace("-", "_")}
        while pending:
            name = pending.pop()
            if name in self._changed:
                return True
            seen.add(name)
            if root := self._roots.get(name):
                pending.update(_providers(root) - seen)
        return False

    def register(self, sources: Iterable[ResolvedPluginSource]) -> frozenset[str]:
        """登记实际源码中的公共模块；同进程改动合同必须明确重启。"""
        pending: dict[str, _Contract] = {}
        roots: dict[str, Path] = {}
        changed: set[str] = set()
        # 1. 发行版与外置安装均以已校验的 plugin identity 确定模块名。
        for source in sources:
            name = source.plugin_name.replace("-", "_")
            roots[name] = source.plugin_root
            path = source.plugin_root / "contract.py"
            if not path.exists():
                if f"plugins.{name}" in self._files:
                    changed.add(source.plugin_name)
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"插件合同必须是普通文件: {path}")
            if not name.isidentifier():
                raise ValueError(f"插件名不能作为公共模块: {source.plugin_name}")
            module = f"plugins.{name}"
            digest = _contract_digest(path)
            candidate = pending.get(module)
            if candidate is not None and (candidate.owner != source.plugin_name or candidate.digest != digest):
                raise ValueError(f"同名安装源码的公共合同不同: {module}.contract")
            previous = self._files.get(module)
            if previous is not None:
                if previous.owner != source.plugin_name:
                    raise ValueError(f"公共模块名冲突: {module}")
                if previous.digest != digest:
                    changed.add(source.plugin_name)
                    continue
            loaded = sys.modules.get(f"{module}.contract")
            if previous is None and loaded is not None:
                loaded_path = loaded.__file__
                if loaded_path is None or _contract_digest(Path(loaded_path)) != digest:
                    raise RuntimeError(f"已导入的公共合同与安装源码不同: {module}.contract")
            pending[module] = _Contract(source.plugin_name, path, digest)
        self._files.update(pending)
        self._roots.update(roots)
        self._changed.update(name.replace("-", "_") for name in changed)
        # 2. namespace 包只服务于合同导入，不执行 __init__.py。
        if self._files and self not in sys.meta_path:
            sys.meta_path.insert(0, self)
        return frozenset(changed)

    def find_spec(
        self, fullname: str, path: object = None, target: object = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname == "plugins" or fullname in self._files:
            spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
            if fullname == "plugins":
                paths = {str(item.path.parent.parent) for item in self._files.values()}
                spec.submodule_search_locations = sorted(paths)
            else:
                spec.submodule_search_locations = [str(self._files[fullname].path.parent)]
            return spec
        package, dot, leaf = fullname.rpartition(".")
        if dot and leaf == "contract" and package in self._files:
            item = self._files[package]
            return importlib.util.spec_from_file_location(
                fullname, item.path, loader=FreshSourceLoader(item.path),
            )
        return None


# 公共值类型属于进程使用的已安装 API；插件实例仍由各自 Fiber/generation 拥有。
public_contracts = PublicContracts()
