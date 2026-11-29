"""从固定插件制品读取代码身份和 Python 安装输入。"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path, PurePosixPath
from typing import cast

from agent.plugins.manifest import plugins_root

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_IMAGE_REF = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_PYTHON_COMMAND = re.compile(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?")


# 插件名规则的唯一出处：manifest 与 extra 仓库 index 的名字校验共用。
def is_plugin_name(value: object) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None



class PluginSourceContentError(ValueError):
    """A plugin identity content error that tolerant source scans may report."""


class PluginSourceCompileError(PluginSourceContentError):
    """A source-file compile error that tolerant preparation may report."""


def source_error_details(error: PluginSourceContentError) -> tuple[str, str]:
    """Return the explicit underlying syntax/decode reason for one source error."""

    cause = error.__cause__
    if isinstance(cause, (SyntaxError, UnicodeError)):
        return type(cause).__name__, str(cause) or type(cause).__name__
    return type(error).__name__, str(error) or type(error).__name__


@dataclass(frozen=True, slots=True)
class StaticPythonRuntime:
    """One source-relative requirements file that must be staged before use."""

    requirements: str
    runtime_root: str


@dataclass(frozen=True, slots=True)
class StaticPluginManifest:
    """plugin.py 身份和制品内 requirements 安装输入。"""

    name: str
    version: str
    api_version: int
    python: tuple[StaticPythonRuntime, ...]
    identity_digest: str
    entrypoints: tuple[tuple[str, str], ...] = ()
    ingress_guard: bool = False
    images: tuple[str, ...] = ()

    @property
    def requirements(self) -> tuple[str, ...]:
        """返回按路径排序的制品 requirements 文件。"""

        return tuple(runtime.requirements for runtime in self.python)


def load_static_plugin_manifest(plugin_root: Path) -> StaticPluginManifest:
    """不导入插件，只读取 plugin.py 身份和实际 requirements 文件。"""

    # 1. Resolve the artifact root without accepting a symlink as its owner.
    root = plugin_root.resolve(strict=True)
    if plugin_root.is_symlink() or not root.is_dir():
        raise ValueError(f"插件 artifact 根必须是普通目录: {plugin_root}")
    # 2. 身份与 requirements 都来自固定代码制品，不读取数据复制策略。
    name, version, api_version = load_plugin_identity(root)
    python = _python_runtimes(root)
    entrypoints = _plugin_entrypoints(root / "plugin.py")
    ingress_guard = _plugin_ingress_guard(root / "plugin.py")
    images = _plugin_images(root / "plugin.py")
    identity: dict[str, object] = {
        "name": name,
        "version": version,
        "api_version": api_version,
        "python": [
            {
                "requirements": item.requirements,
                "runtime_root": item.runtime_root,
            }
            for item in python
        ],
    }
    if entrypoints:
        identity["entrypoints"] = dict(entrypoints)
    if ingress_guard:
        identity["ingress_guard"] = True
    # images 不进身份摘要：加入它会改变已有记录的 manifest_digest，历史归属凭证依赖该值。
    identity_digest = hashlib.sha256(
        json.dumps(
            identity,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    return StaticPluginManifest(
        name=name,
        version=version,
        api_version=api_version,
        python=python,
        identity_digest=identity_digest,
        entrypoints=entrypoints,
        ingress_guard=ingress_guard,
        images=images,
    )


# 入口守卫插件被选中即要求守卫在场；声明必须是顶层字面 True，发现阶段不执行插件。
def _plugin_ingress_guard(path: Path) -> bool:
    """按源码内容缓存守卫声明，和身份、命令入口共用事实缓存。"""
    source = path.read_text(encoding="utf-8")
    cached = _read_fact("ingress_guard", source)
    if isinstance(cached, bool):
        return cached
    tree = _parse_source_tree(path, source)
    values = [statement.value for statement in tree.body
              if isinstance(statement, ast.Assign) and len(statement.targets) == 1
              and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == "ingress_guard"]
    if not values:
        _write_fact("ingress_guard", source, False)
        return False
    if len(values) != 1 or not isinstance(values[0], ast.Constant) or not isinstance(values[0].value, bool):
        raise PluginSourceContentError("ingress_guard 必须是单次字面 bool 声明")
    guard = values[0].value
    _write_fact("ingress_guard", source, guard)
    return guard


# 镜像声明只接受顶层字面量字符串元组，供安装侧在不执行插件的前提下预拉镜像。
def _plugin_images(path: Path) -> tuple[str, ...]:
    """按源码内容缓存镜像声明，和身份、命令入口共用事实缓存。"""
    source = path.read_text(encoding="utf-8")
    cached = _read_fact("images", source)
    if isinstance(cached, list) and all(isinstance(item, str) for item in cast(list[object], cached)):
        return tuple(cast(list[str], cached))
    images = _parse_images_tree(path, source)
    _write_fact("images", source, list(images))
    return images


def _parse_images_tree(path: Path, source: str) -> tuple[str, ...]:
    tree = _parse_source_tree(path, source)
    declarations: list[ast.expr | None] = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            if not any(isinstance(target, ast.Name) and target.id == "images" for target in statement.targets):
                continue
            if len(statement.targets) != 1:
                raise PluginSourceContentError("images 必须单独声明")
            declarations.append(statement.value)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.target.id == "images":
            declarations.append(statement.value)
    if not declarations:
        return ()
    declaration = declarations[0]
    if len(declarations) != 1 or not isinstance(declaration, ast.Tuple):
        raise PluginSourceContentError("images 必须是单次字面 tuple 声明")
    images: list[str] = []
    for item in declaration.elts:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str) or _IMAGE_REF.fullmatch(item.value) is None:
            raise PluginSourceContentError(f"images 只接受 sha256 digest 字面量: {path}")
        if item.value in images:
            raise PluginSourceContentError(f"images 重复: {item.value}")
        images.append(item.value)
    return tuple(images)


def _plugin_entrypoints(path: Path) -> tuple[tuple[str, str], ...]:
    """只接受字面命令到模块函数的映射，发现阶段不执行插件入口。"""
    return _parse_plugin_entrypoints(path, path.read_text(encoding="utf-8"))


@lru_cache(maxsize=128)
def _parse_plugin_entrypoints(path: Path, source: str) -> tuple[tuple[str, str], ...]:
    cached = _cached_entrypoints(_read_fact("entrypoints", source))
    if cached is not None:
        return cached
    entries = _parse_entrypoint_tree(path, source)
    _write_fact("entrypoints", source, [list(item) for item in entries])
    return entries


def _parse_entrypoint_tree(path: Path, source: str) -> tuple[tuple[str, str], ...]:
    tree = _parse_source_tree(path, source)
    declarations: list[ast.expr | None] = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            if not any(isinstance(target, ast.Name) and target.id == "entrypoints" for target in statement.targets):
                continue
            if len(statement.targets) != 1:
                raise PluginSourceContentError("entrypoints 必须单独声明")
            declarations.append(statement.value)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.target.id == "entrypoints":
            declarations.append(statement.value)
    if not declarations:
        return ()
    if len(declarations) != 1 or not isinstance(declarations[0], ast.Dict):
        raise PluginSourceContentError("entrypoints 必须是单次字面 dict 声明")
    declaration = declarations[0]
    entries: dict[str, str] = {}
    for key, target in zip(declaration.keys, declaration.values, strict=False):
        if (not isinstance(key, ast.Constant) or not isinstance(key.value, str)
                or not isinstance(target, ast.Constant) or not isinstance(target.value, str)):
            raise PluginSourceContentError("entrypoint 必须映射命令名到 module.function")
        if key.value in entries:
            raise PluginSourceContentError(f"entrypoint 重复命令: {key.value}")
        entries[key.value] = target.value
    try:
        return check_entrypoints(entries)
    except ValueError as error:
        raise PluginSourceContentError(f"插件命令声明无效: {path}") from error


# 身份与入口共用同一份只读 AST；调用方只遍历顶层语句，不修改节点。
@lru_cache(maxsize=16)
def _parse_source_tree(path: Path, source: str) -> ast.Module:
    return ast.parse(source, filename=str(path))


# 身份与入口只由 plugin.py 文本决定。成功结果按内容和解析器指纹存入宿主目录，
# 只省去 AST 解析；读回的值仍逐项校验，失败结果从不落盘。
@cache
def _parser_fingerprint() -> str | None:
    try:
        parser = Path(__file__).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(sys.implementation.cache_tag.encode() + b"\0" + parser).hexdigest()[:16]


def _fact_path(kind: str, source: str) -> Path | None:
    fingerprint = _parser_fingerprint()
    if fingerprint is None:
        return None
    try:
        root = plugins_root()
    except ValueError:
        return None
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return root / "manifest-facts" / fingerprint / f"{digest}.{kind}.json"


def _read_fact(kind: str, source: str) -> object:
    path = _fact_path(kind, source)
    if path is None:
        return None
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


# 读回的身份按源码解析的同一组规则重新校验；任何不符都当作未命中。
def _cached_identity(value: object) -> tuple[str, str, int] | None:
    if not isinstance(value, list):
        return None
    fields = cast(list[object], value)
    if len(fields) != 3:
        return None
    try:
        if _integer({"api_version": fields[2]}, "api_version") != 3:
            return None
        return _name(fields[0], "name"), _version(fields[1], "version"), 3
    except PluginSourceContentError:
        return None


# 读回的入口必须已是 check_entrypoints 的规范结果：无重复、已排序、格式合法。
def _cached_entrypoints(value: object) -> tuple[tuple[str, str], ...] | None:
    if not isinstance(value, list):
        return None
    pairs: list[tuple[str, str]] = []
    for item in cast(list[object], value):
        if not isinstance(item, list):
            return None
        parts = cast(list[object], item)
        if len(parts) != 2 or not isinstance(parts[0], str) or not isinstance(parts[1], str):
            return None
        pairs.append((parts[0], parts[1]))
    try:
        entries = check_entrypoints(dict(pairs))
    except ValueError:
        return None
    return entries if list(entries) == pairs else None


_READ_ONLY_FACTS: ContextVar[bool] = ContextVar("manifest_facts_read_only", default=False)


# 只读命令在此作用域内照常读取已有事实，但不创建目录或写入新事实。
@contextmanager
def read_only_manifest_facts() -> Generator[None]:
    token = _READ_ONLY_FACTS.set(True)
    try:
        yield
    finally:
        _READ_ONLY_FACTS.reset(token)


def _write_fact(kind: str, source: str, value: object) -> None:
    path = _fact_path(kind, source)
    if path is None or sys.dont_write_bytecode or _READ_ONLY_FACTS.get():
        return
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def check_entrypoints(value: object) -> tuple[tuple[str, str], ...]:
    """在源码与选择输入边界校验同一命令声明表示。"""
    if not isinstance(value, Mapping):
        raise ValueError("entrypoints 必须是 dict")
    entries: list[tuple[str, str]] = []
    for key, target in value.items():
        if (not isinstance(key, str) or re.fullmatch(r"[a-z][a-z0-9-]*", key) is None
                or not isinstance(target, str)
                or re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", target) is None):
            raise ValueError("entrypoint 必须映射命令名到 module.function")
        entries.append((key, target))
    return tuple(sorted(entries))


def load_plugin_identity(plugin_root: Path) -> tuple[str, str, int]:
    """只读取三个顶层字面量身份，不执行模块或解释其他声明。"""
    # 1. plugin.py 是唯一身份来源，链接和缺失入口不能参与安装。
    path = plugin_root / "plugin.py"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"插件 plugin.py 必须是普通文件: {path}")
    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeError as error:
        raise PluginSourceContentError(f"插件身份源码无法解码: {path}") from error
    return _parse_plugin_identity(path, source)


@lru_cache(maxsize=128)
def _parse_plugin_identity(path: Path, source: str) -> tuple[str, str, int]:
    """只复用内容完全相同的解析结果；磁盘读取和路径检查仍逐次执行。"""
    cached = _cached_identity(_read_fact("identity", source))
    if cached is not None:
        return cached
    identity = _parse_identity_tree(path, source)
    _write_fact("identity", source, list(identity))
    return identity


def _parse_identity_tree(path: Path, source: str) -> tuple[str, str, int]:
    try:
        tree = _parse_source_tree(path, source)
    except SyntaxError as error:
        raise PluginSourceContentError(f"插件身份源码无法解析: {path}") from error

    # 2. 只接受单次、直接赋值；表达式、导入和条件分支都不提供身份。
    fields = {"name", "version", "api_version"}
    values: dict[str, object] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
            value = statement.value
        else:
            continue
        names = [target.id for target in targets if isinstance(target, ast.Name) and target.id in fields]
        if not names:
            continue
        if len(targets) != 1 or len(names) != 1 or not isinstance(value, ast.Constant):
            raise PluginSourceContentError(
                f"插件身份必须直接赋字面量: {path}:{statement.lineno}"
            )
        name = names[0]
        if name in values:
            raise PluginSourceContentError(f"插件身份重复赋值: {name}")
        values[name] = value.value
    missing = sorted(fields - values.keys())
    if missing:
        raise PluginSourceContentError(f"plugin.py 缺少顶层字面量身份: {missing}")
    api_version = _integer(values, "api_version")
    if api_version != 3:
        raise PluginSourceContentError("plugin.py 只接受 api_version = 3")
    return _name(values["name"], "name"), _version(values["version"], "version"), api_version


def staged_python_interpreter(
    plugin_root: Path,
    runtime: StaticPythonRuntime,
) -> Path:
    """Return the executable staged for one manifest Python runtime."""

    root = plugin_root.resolve(strict=True)
    _reject_symlink_ancestors(root, root / runtime.runtime_root, "Python runtime")
    runtime_root = (root / runtime.runtime_root).resolve(strict=True)
    if not runtime_root.is_relative_to(root):
        raise ValueError("插件 Python runtime 越过 artifact")
    interpreter = _venv_python(runtime_root / ".venv")
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise RuntimeError(
            "插件 Python runtime 尚未完成 staging: "
            f"requirements={runtime.requirements} interpreter={interpreter}"
        )
    return interpreter


def materialize_command(
    plugin_root: Path,
    python: tuple[StaticPythonRuntime, ...],
    command: tuple[str, ...],
    cwd: str = ".",
    *,
    environment_root: Path | None = None,
) -> tuple[str, ...]:
    """把实际注册命令绑定到固定制品及其 Python 环境。"""

    runtime_root = command_python_runtime(plugin_root, command, cwd, python)
    if runtime_root is None:
        head = command[0]
        if _looks_like_artifact_path(head):
            executable = plugin_root.joinpath(
                *PurePosixPath(head).parts
            ).resolve(strict=True)
            if not executable.is_relative_to(plugin_root.resolve(strict=True)):
                raise RuntimeError("command executable 越过 artifact")
            return (str(executable), *command[1:])
        return command
    runtime = next(item for item in python if item.runtime_root == runtime_root)
    if environment_root is None:
        raise RuntimeError("Python command 缺少显式运行环境")
    interpreter = staged_python_interpreter(environment_root, runtime)
    return (str(interpreter), "-E", "-s", "-B", *command[1:])


def _python_runtimes(root: Path) -> tuple[StaticPythonRuntime, ...]:
    """从固定制品发现 requirements.txt；不读取运行数据或准备环境。"""
    excluded = {
        ".git", ".venv", "venv", "node_modules", "cache", ".cache",
        "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    }
    result: list[StaticPythonRuntime] = []

    def visit(directory: Path) -> None:
        # 1. 不进入依赖和缓存；其余目录链接可能隐藏 runtime，直接拒绝。
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            if entry.name in excluded:
                continue
            path = directory / entry.name
            if entry.is_symlink():
                if entry.name == "requirements.txt" or entry.is_dir() or not path.exists():
                    raise ValueError(f"插件 Python runtime 不能经过符号链接: {path}")
                continue
            if entry.is_dir():
                if entry.name == "requirements.txt":
                    raise ValueError(f"插件 requirements.txt 必须是文件: {path}")
                visit(path)
            elif path.name == "requirements.txt":
                # 2. 精确文件名是 runtime 标记，其他 requirements 文件不独立安装。
                requirements = _relative_artifact_path(
                    root, path.relative_to(root).as_posix(),
                    label="requirements",
                )
                result.append(StaticPythonRuntime(
                    requirements=requirements,
                    runtime_root=str(PurePosixPath(requirements).parent),
                ))

    visit(root)
    return tuple(sorted(result, key=lambda item: item.requirements))


def command_python_runtime(
    root: Path,
    command: tuple[str, ...],
    cwd: str,
    runtimes: tuple[StaticPythonRuntime, ...],
) -> str | None:
    """Resolve a Python command to exactly one staged runtime root."""

    if _PYTHON_COMMAND.fullmatch(PurePosixPath(command[0]).name.lower()) is None:
        return None
    target = root.joinpath(*PurePosixPath(cwd).parts).resolve(strict=True)
    for item in command[1:]:
        if item.startswith("-"):
            continue
        if _looks_like_artifact_path(item):
            target = root.joinpath(*PurePosixPath(item).parts).resolve(strict=True)
        break
    matches = tuple(
        runtime
        for runtime in runtimes
        if target.is_relative_to(
            root.joinpath(*PurePosixPath(runtime.runtime_root).parts).resolve(
                strict=True
            )
        )
    )
    if not matches:
        raise ValueError(
            "command 必须绑定制品 Python runtime: "
            f"matches={[item.runtime_root for item in matches]}"
        )
    # 嵌套 runtime 拥有自己的命令，根 runtime 只承接其余路径。
    return max(
        matches, key=lambda item: len(PurePosixPath(item.runtime_root).parts)
    ).runtime_root


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _relative_artifact_path(
    root: Path,
    raw: object,
    *,
    label: str,
) -> str:
    """Validate an existing artifact file without optional directory/missing modes."""
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        raise ValueError(f"{label} 必须是非空相对路径")
    path = PurePosixPath(raw.replace("\\", "/"))
    if _is_absolute_path(raw) or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"{label} 必须是 artifact 内的相对路径")
    resolved = root.joinpath(*path.parts)
    _reject_symlink_ancestors(root, resolved, label)
    if not resolved.exists():
        raise ValueError(f"{label} 不存在: {raw}")
    if not resolved.is_file():
        raise ValueError(f"{label} 必须是文件: {raw}")
    return "/".join(path.parts) or "."


def _reject_symlink_ancestors(root: Path, path: Path, label: str) -> None:
    current = root
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} 越界: {path}") from error
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"{label} 不能经过符号链接: {current}")


def _looks_like_artifact_path(value: str) -> bool:
    return (
        "/" in value or "\\" in value or value.startswith(".") or value.endswith(".py")
    )


def _is_absolute_path(value: str) -> bool:
    """Reject POSIX and Windows absolute paths before PurePosix normalization."""

    return Path(value).is_absolute() or bool(re.match(r"^[A-Za-z]:[/\\]", value))


def _integer(raw: Mapping[str, object], key: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise PluginSourceContentError(f"插件静态 manifest {key} 必须是整数")
    return value


def _name(raw: object, label: str) -> str:
    if not isinstance(raw, str) or not _NAME.fullmatch(raw):
        raise PluginSourceContentError(f"插件静态 manifest {label} 无效")
    return raw


def _version(raw: object, label: str) -> str:
    if not isinstance(raw, str) or not _VERSION.fullmatch(raw):
        raise PluginSourceContentError(f"插件静态 manifest {label} 无效")
    return raw
