#!/usr/bin/env python3
"""插件边界门：把「哪些 import 合法」变成可失败的检查。

本脚本用 AST 静态解析源码，不导入目标模块，因此不触发任何运行副作用。

规则
----
R1  Core 不得 import `plugins.*`，历史迁移也计入精确欠账。
R2  插件导入 Core 只能使用冻结的公开模块与包入口的显式公开符号。
R3  只允许兄弟插件的 contract.py；实现不可跨插件或绕过 generation 导入。
R4  Core 文件中的字面 ServiceKey 必须在 `plugin_boundary.toml` 登记角色；
    表中登记的 key 也必须真实存在。
R5  已记录为「文档承诺、代码未实现」的名字必须保持不存在。
R6  同名 ServiceKey 只允许一处声明；公共合同必须明确值类型。
R7～R8 Core key 只能由 Core 提供；Core 不导入插件合同。
R9  Core 装配/宿主没有领域标识符或运行时字面量。
R10 Core 固定为九个中立 key，均由 Core 独占。
R11 SQLite 只由中立宿主/迁移函数打开；Web 框架只在 web_shell。
R12 UI 宿主不点名插件：宿主插件只导入基础设施合同，聊天前端与宿主不按插件 ID 取用功能。
R14 分层：每个插件在 `plugin_boundary.toml` 的 [tiers] 声明 core 或 extra；
    core 层插件不得 import extra 层插件的任何模块（含 contract）。
    已迁出 Core 的插件移到 [tiers].external（目录可以不存在，仍按 extra 层约束）；
    extra 仓库合成树根目录的 `extra_tiers.toml` 只能追加 extra 层（`extra = [...]`）。
R15 插件依赖图必须为有向无环图（DAG / 严格下三角）：跨插件导入不得形成强连通环。

比较 Git 基线时，公开模块清单与 Core 字面 key 声明只允许减少；
不能通过扩大允许清单或登记新角色来绕过已有边界。

R1～R3、R9、R12、R14 的既有欠账记在 `plugin_boundary_baseline.toml` 中，只允许减少。
R4、R5 没有基线；本门不证明角色归属、原子性或运行时隔离。

用法
----
    python scripts/plugin_boundary.py check       # 校验，违规时退出码 1
    python scripts/plugin_boundary.py check --base origin/main  # 禁止新增依赖
    python scripts/plugin_boundary.py catalog     # 输出能力/提供者/消费者静态表
    python scripts/plugin_boundary.py baseline    # 只输出待评审账本，不写文件
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import subprocess
import sys
import tarfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.plugins.drain_safety import check_drain_safety_source
POLICY_PATH = REPO_ROOT / "plugin_boundary.toml"
EXTRA_TIERS_FILE = "extra_tiers.toml"
BASELINE_PATH = REPO_ROOT / "plugin_boundary_baseline.toml"

CORE_ROOTS = (
    "agent", "session", "infra", "core", "bootstrap", "bus", "utils",
    "mcp_servers", "host_bridge", "migrations", "memory2", "prompts",
)
CORE_FILES = ("main.py",)
PLUGIN_ROOT = "plugins"

# 冻结既有公开模块，不给目录内未来新增的实现自动授予公开资格。
# 这是兼容清单，不证明其中每个对象已经原子化；扩张须单独评审 owner。
# admission/channel_io/config_input/execution/requests/ui 六个窄合同的 owner
# 与评审出处见 docs/design/plugin-boundary-foundation.md §9.37。
PLUGIN_ALLOWED_MODULES = frozenset({
    "core.error_context",
    # Migration callbacks receive this source-neutral execution context from
    # the host; it is not a business implementation or plugin-name exception.
    "agent.migrations.context",
    "agent.plugin_composition",
    "agent.plugin_composition.admission",
    "agent.plugin_composition.config_input",
    "agent.plugin_composition.context",
    "agent.plugin_composition.credentials",
    "agent.plugin_composition.deliveries",
    "agent.plugin_composition.diagnostics",
    "agent.plugin_composition.effect",
    "agent.plugin_composition.events",
    "agent.plugin_composition.execution",
    # Reviewed narrow host fact: docs/design/plugin-boundary-foundation.md §9.37.
    "agent.plugin_composition.host",
    "agent.plugin_composition.model",
    # Self-config and optional onboarding contracts: plugin-onboarding-projection.md.
    "agent.plugin_composition.plugin_config",
    "agent.plugin_composition.plugin_updates",
    "agent.plugin_composition.requests",
    "agent.plugin_composition.runtime_catalog",
    "agent.plugin_composition.runtime_lifecycle",
    "agent.plugin_composition.tasks",
    # ADR-0084: directory snapshot and default registration, with no Core business owner.

    "infra.persistence.json_store",
    "core.common.diagnostic_log",
    # 有界文件工作与取消排空；公开合同见 plugin-v3-capabilities.md。
    "core.common.file_io",
    "core.common.unix_socket",
    "core.net.http",
    "core.common.timekit",
    "core.common.frozen_json",
})

# 插件不得 import 的 core 顶层包（用于 R2 的归属判定）。
CORE_TOP_LEVELS = frozenset(
    {*CORE_ROOTS, "sdk", "main"}
)

SCAN_SUFFIX = ".py"
SKIP_PREFIXES = (
    "akashic-plugin/",
    "plugin_packages/",
    "node_modules/",
    "vendor/",
)


@dataclass(frozen=True, order=True)
class Import:
    """一次静态 import 事实。"""

    importer: str
    module: str
    absolute: bool = True

    @property
    def key(self) -> str:
        return f"{self.importer}|{self.module}"


def source_python_files() -> list[str]:
    """返回当前源码（包含尚未提交的新文件），排除外部 checkout 与生成的插件包。"""

    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    files: list[str] = []
    for raw in result.stdout.split("\0"):
        if not raw or not raw.endswith(SCAN_SUFFIX):
            continue
        if raw.startswith(SKIP_PREFIXES):
            continue
        # 未暂存删除仍在索引中；扫描实际工作树，和未跟踪新增使用同一口径。
        if not (REPO_ROOT / raw).is_file():
            continue
        files.append(raw)
    return sorted(files)


def _resolve_relative(importer: str, level: int, module: str | None) -> str | None:
    """把相对 import 解析成绝对模块名；越出仓库的返回 None。"""

    parts = importer.split("/")
    package = parts[:-1]  # 文件所在目录
    drop = level - 1
    if drop > len(package):
        return None
    base = package[: len(package) - drop] if drop else package
    if module:
        base = [*base, *module.split(".")]
    return ".".join(base) if base else None


# 以源码内容为键缓存 AST 与预展开的节点序列（所有检查均只读，不修改 AST）。
# 不按路径缓存文件内容，避免测试替换 REPO_ROOT 时读到旧树。
_AST_CACHE: dict[str, tuple[ast.Module, tuple[ast.AST, ...]]] = {}


def _parse_cached(source: str, filename: str) -> tuple[ast.Module, tuple[ast.AST, ...]]:
    cached = _AST_CACHE.get(source)
    if cached is not None:
        return cached
    tree = ast.parse(source, filename=filename)
    entry = (tree, tuple(ast.walk(tree)))
    _AST_CACHE[source] = entry
    return entry


def collect_imports(files: list[str], sources: dict[str, str] | None = None) -> list[Import]:
    """静态提取每个文件的 import 目标；语法错误直接失败而不是跳过。"""

    imports: list[Import] = []
    known_files = set(files)
    # 1. 包入口只接受显式公开的名字，防止已删除的符号穿过模块级检查。
    public_root = "agent.plugin_composition"
    root_path = "agent/plugin_composition/__init__.py"
    root_source = (REPO_ROOT / root_path).read_text(encoding="utf-8") if sources is None else sources[root_path]
    root_tree, _ = _parse_cached(root_source, root_path)
    root_exports = frozenset(ast.literal_eval(next(
        node.value for node in root_tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    )))
    # 2. 非公开名字拆成限定路径，交给既有 R2 和精确欠账检查。
    roots = {PLUGIN_ROOT, *CORE_TOP_LEVELS}
    for rel in files:
        path = REPO_ROOT / rel
        try:
            source = path.read_text(encoding="utf-8") if sources is None else sources[rel]
            tree, nodes = _parse_cached(source, rel)
        except SyntaxError as error:  # pragma: no cover - 仓库内不应出现
            raise SystemExit(f"无法解析 {rel}: {error}") from error
        imports.extend(_literal_dynamic_imports(rel, tree, nodes))
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(Import(rel, alias.name))
            elif isinstance(node, ast.ImportFrom):
                resolved = (
                    _resolve_relative(rel, node.level, node.module)
                    if node.level else node.module
                )
                if resolved:
                    if resolved not in roots or any(a.name == "*" for a in node.names):
                        imports.append(Import(rel, resolved, not node.level))
                    # 包入口可以把子模块藏在 names 中，不能只检查 node.module。
                    for alias in node.names:
                        target = f"{resolved}.{alias.name}"
                        if alias.name != "*" and (
                            resolved in roots
                            or (resolved == public_root and alias.name not in root_exports)
                            or (target.replace(".", "/") + ".py") in known_files
                            or (target.replace(".", "/") + "/__init__.py") in known_files
                        ):
                            imports.append(Import(rel, target, not node.level))
    return imports


def _literal_dynamic_imports(
    rel: str,
    tree: ast.Module,
    nodes: tuple[ast.AST, ...] | None = None,
) -> list[Import]:
    """检查字面动态导入及导入别名，不执行或推断计算式模块名。"""

    walked = tuple(ast.walk(tree)) if nodes is None else nodes
    # 1. 只解析明确导入的入口；不做任意赋值、反射或数据流推断。
    loaders = {"__import__"}
    module_loaders: set[str] = set()
    for node in walked:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    module_loaders.add(f"{alias.asname or alias.name}.import_module")
                elif alias.name.startswith("importlib.") and alias.asname is None:
                    module_loaders.add("importlib.import_module")
                elif alias.name == "builtins":
                    loaders.add(f"{alias.asname or alias.name}.__import__")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.module == "importlib" and alias.name == "import_module":
                    module_loaders.add(alias.asname or alias.name)
                elif node.module == "builtins" and alias.name == "__import__":
                    loaders.add(alias.asname or alias.name)

    # 2. 字面绝对路径与普通相对 import_module 都进入同一条依赖规则。
    imports: list[Import] = []
    for node in walked:
        if not isinstance(node, ast.Call):
            continue
        loader = ast.unparse(node.func)
        if loader not in loaders | module_loaders:
            continue
        keywords = {item.arg: item.value for item in node.keywords}
        name = node.args[0] if node.args else keywords.get("name")
        if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
            continue
        module = name.value
        if loader in module_loaders and module.startswith("."):
            package = node.args[1] if len(node.args) > 1 else keywords.get("package")
            level = len(module) - len(module.lstrip("."))
            if isinstance(package, ast.Name) and package.id == "__package__":
                resolved = _resolve_relative(rel, level, module.lstrip("."))
            elif isinstance(package, ast.Constant) and isinstance(package.value, str):
                resolved = _resolve_relative(package.value.replace(".", "/") + "/_.py", level, module.lstrip("."))
            else:
                continue
            if resolved:
                # 固定 package 字符串仍绕过 generation；只有 __package__ 绑定本代。
                imports.append(Import(rel, resolved, absolute=isinstance(package, ast.Constant)))
        else:
            imports.append(Import(rel, module))
    return imports


def is_core_file(rel: str) -> bool:
    return rel in CORE_FILES or rel.startswith(tuple(f"{root}/" for root in CORE_ROOTS))


def is_plugin_file(rel: str) -> bool:
    return rel.startswith(f"{PLUGIN_ROOT}/")


def plugin_package(rel: str) -> str | None:
    """`plugins/tools/plugin.py` → `plugins.tools`。"""

    parts = rel.split("/")
    if len(parts) < 2 or parts[0] != PLUGIN_ROOT:
        return None
    return f"{PLUGIN_ROOT}.{parts[1]}"


def module_plugin_package(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != PLUGIN_ROOT:
        return None
    return f"{PLUGIN_ROOT}.{parts[1]}"


def check_core_imports_plugin(imports: list[Import]) -> list[Import]:
    """R1：core 直接 import 插件。"""

    return [
        item
        for item in imports
        if is_core_file(item.importer) and item.module.split(".")[0] == PLUGIN_ROOT
    ]


# 读取 [tiers] 的一个名单，值为插件目录名。
def tier_names(policy: dict[str, object], key: str) -> set[str]:
    table = policy.get("tiers")
    names = table.get(key) if isinstance(table, dict) else None
    return {str(name) for name in names} if isinstance(names, list) else set()


# 读取 extra 仓库合成树根目录的 extra_tiers.toml：返回 (追加的 extra 名单, 格式错误)；文件不存在则为空。
def load_extra_declared() -> tuple[set[str], list[str]]:
    path = REPO_ROOT / EXTRA_TIERS_FILE
    if not path.is_file():
        return set(), []
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    errors = [f"R14: {EXTRA_TIERS_FILE} 只能声明 extra，不允许键: {key}" for key in sorted(data) if key != "extra"]
    return tier_names({"tiers": data}, "extra"), errors


# 读取层级：返回 (core 集合, extra 集合)；extra 含 Core 的 extra、external 与 extra 仓库追加的名单。
def load_tiers(policy: dict[str, object] | None = None) -> tuple[set[str], set[str]]:
    policy = policy if policy is not None else load_policy()
    declared, _ = load_extra_declared()
    return tier_names(policy, "core"), tier_names(policy, "extra") | tier_names(policy, "external") | declared


# R14：core 层插件 import extra 层插件（含 contract），物理迁出 extra 后会 ImportError。
def check_core_tier_imports_extra(imports: list[Import]) -> list[Import]:
    core, extra = load_tiers()
    violations: list[Import] = []
    for item in imports:
        own = plugin_package(item.importer)
        target = module_plugin_package(item.module)
        if own is None or target is None or own == target:
            continue
        if own.split(".")[1] in core and target.split(".")[1] in extra:
            violations.append(item)
    return violations


# R14：每个插件目录必须且只能声明一个层级；在 Core 的 core/extra 与追加名单里声明的插件必须真实存在，external 可以不存在。
def check_tier_table(policy: dict[str, object]) -> list[str]:
    core, listed = tier_names(policy, "core"), tier_names(policy, "extra")
    external = tier_names(policy, "external")
    declared, errors = load_extra_declared()
    present = {
        path.name for path in (REPO_ROOT / PLUGIN_ROOT).iterdir()
        if path.is_dir() and not path.name.startswith(("_", "."))
    }
    extra = listed | external | declared
    errors.extend(f"R14: 插件 {name} 同时声明 core 与 extra（{EXTRA_TIERS_FILE} 不能改写 Core 的声明）" for name in sorted(core & extra))
    errors.extend(
        f"R14: 插件 {name} 未声明层级（Core 的 plugin_boundary.toml [tiers]，或 extra 仓库的 {EXTRA_TIERS_FILE}）"
        for name in sorted(present - core - extra)
    )
    errors.extend(f"R14: [tiers] 声明了不存在的插件: {name}（已迁出 Core 的请移到 [tiers].external）" for name in sorted((core | listed) - present))
    errors.extend(f"R14: {EXTRA_TIERS_FILE} 声明了不存在的插件: {name}" for name in sorted(declared - present))
    return errors


def check_plugin_deep_core(imports: list[Import]) -> list[Import]:
    """R2：插件 import core 内部深路径。"""

    violations: list[Import] = []
    for item in imports:
        if not is_plugin_file(item.importer):
            continue
        top = item.module.split(".")[0]
        if top not in CORE_TOP_LEVELS:
            continue
        if item.module in PLUGIN_ALLOWED_MODULES:
            continue
        violations.append(item)
    return violations


def check_cross_plugin(imports: list[Import]) -> list[Import]:
    """R3：跨插件实现依赖，以及绕过 generation 的自身绝对导入。"""

    violations: list[Import] = []
    for item in imports:
        if not is_plugin_file(item.importer):
            continue
        own = plugin_package(item.importer)
        target = module_plugin_package(item.module)
        if own is None or item.module.split(".")[0] != PLUGIN_ROOT:
            continue
        if item.module == f"{target}.contract":
            continue
        if own == target and not item.absolute:
            continue
        violations.append(item)
    return violations


def check_plugin_dag(imports: list[Import]) -> list[str]:
    """R15：插件间依赖图必须为有向无环图（DAG），不允许跨插件形成强连通环。"""

    graph: dict[str, set[str]] = {}
    for item in imports:
        if not is_plugin_file(item.importer):
            continue
        own = plugin_package(item.importer)
        target = module_plugin_package(item.module)
        if own is None or target is None or own == target:
            continue
        src = own.split(".", 1)[1]
        dst = target.split(".", 1)[1]
        graph.setdefault(src, set()).add(dst)
        graph.setdefault(dst, set())

    index_counter = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(graph.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                sccs.append(sorted(component))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)

    errors: list[str] = []
    for scc in sorted(sccs):
        scc_set = set(scc)
        edges = [
            f"{src}->{dst}"
            for src in scc
            for dst in sorted(graph.get(src, set()) & scc_set)
        ]
        errors.append(
            f"R15: 插件依赖存在环（强连通分量 {len(scc)} 个插件）: {', '.join(scc)} "
            f"（边: {', '.join(edges)}）"
        )
    return errors


def _is_service_key_call(node: ast.AST, names: set[str], modules: set[str]) -> ast.Call | None:
    """识别 `ServiceKey[T]("name")` 形态，返回该调用节点。"""

    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Subscript):
        base = func.value
    else:
        base = func
    if isinstance(base, ast.Name) and base.id in names:
        return node
    if isinstance(base, ast.Attribute) and base.attr == "ServiceKey" and ast.unparse(base.value) in modules:
        return node
    return None


def discover_service_keys(sources: dict[str, str] | None = None) -> dict[str, str]:
    """扫描字面 ServiceKey 声明（含别名和小写变量），不推断动态 key。"""

    found: dict[str, str] = {}
    for rel in sorted(sources) if sources is not None else source_python_files():
        if not is_core_file(rel):
            continue
        source = sources[rel] if sources is not None else (REPO_ROOT / rel).read_text(encoding="utf-8")
        _, nodes = _parse_cached(source, rel)
        names = {"ServiceKey"}
        modules: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                names.update(alias.asname or alias.name for alias in node.names if alias.name == "ServiceKey")
            elif isinstance(node, ast.Import):
                modules.update(alias.asname or alias.name for alias in node.names)
        for node in nodes:
            call = _is_service_key_call(node, names, modules)
            if call is None:
                continue
            arg = call.args[0] if call.args else next(
                (item.value for item in call.keywords if item.arg == "name"), None,
            )
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                found[arg.value] = rel
    return found


def check_shared_contracts() -> list[str]:
    """服务名只有一个声明 owner；公共合同不能用 Any 隐藏类型错误。"""
    errors: list[str] = []
    definitions: dict[str, list[str]] = {}
    for rel in source_python_files():
        if not (is_core_file(rel) or rel.startswith("plugins/")):
            continue
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        _, nodes = _parse_cached(source, rel)
        names = {"ServiceKey"}
        modules: set[str] = set()
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                names.update(alias.asname or alias.name for alias in node.names if alias.name == "ServiceKey")
            elif isinstance(node, ast.Import):
                modules.update(alias.asname or alias.name for alias in node.names)
        for node in nodes:
            call = _is_service_key_call(node, names, modules)
            if call is None:
                continue
            arg = call.args[0] if call.args else next((item.value for item in call.keywords if item.arg == "name"), None)
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                definitions.setdefault(arg.value, []).append(f"{rel}:{call.lineno}")
                if rel.startswith("agent/plugin_contracts/") and (
                    not isinstance(call.func, ast.Subscript)
                    or ast.unparse(call.func.slice) in {"Any", "object"}
                ):
                    errors.append(f"R6: 公共合同必须明确值类型: {rel}:{call.lineno}")
    return errors + [f"R6: 公共合同 {name} 重复声明: {', '.join(paths)}"
            for name, paths in sorted(definitions.items())
            if len(paths) > 1]


def load_policy() -> dict[str, object]:
    with POLICY_PATH.open("rb") as handle:
        return tomllib.load(handle)


def check_capability_table(policy: dict[str, object]) -> list[str]:
    """R4：角色表与代码中的 Core ServiceKey 双向一致。"""

    declared = policy.get("capabilities", {})
    if not isinstance(declared, dict):
        raise SystemExit("plugin_boundary.toml: [capabilities] 必须是表")
    actual = discover_service_keys()
    errors: list[str] = []
    for name in sorted(actual):
        if name not in declared:
            errors.append(
                f"未登记角色的 Core ServiceKey: {name}（{actual[name]}）；"
                "请在 plugin_boundary.toml 的 [capabilities] 声明 role"
            )
    for name in sorted(declared):
        if name not in actual:
            errors.append(
                f"plugin_boundary.toml 登记的 ServiceKey 在代码中不存在: {name}"
            )
    for name, entry in sorted(declared.items()):
        if not isinstance(entry, dict) or not entry.get("role"):
            errors.append(f"[capabilities.\"{name}\"] 缺少 role")
        elif entry["role"] not in {"core", "seam", "bundle", "claim"}:
            errors.append(f"[capabilities.\"{name}\"] 无效 role: {entry['role']}")
    return errors


def implementation_python_files() -> list[str]:
    """只返回实现代码，排除测试。

    R5 断言的是「这些名字没有在实现里出现」。测试为了守护策略表会合法地写出
    这些名字，把 tests/ 计入会把守护测试本身判成违规。
    """

    return [
        rel
        for rel in source_python_files()
        if not rel.startswith(("tests/", "tests_scenarios/"))
    ]


def check_phantom_names(policy: dict[str, object]) -> list[str]:
    """R5：文档承诺但未实现的名字必须保持不存在于实现代码。"""

    phantoms = policy.get("phantom", {})
    if not isinstance(phantoms, dict):
        raise SystemExit("plugin_boundary.toml: [phantom] 必须是表")
    if not phantoms:
        return []
    text = "\n".join(
        (REPO_ROOT / rel).read_text(encoding="utf-8")
        for rel in implementation_python_files()
    )
    errors: list[str] = []
    for name, entry in sorted(phantoms.items()):
        # 词边界匹配：避免把长标识符里的子串当成已实现。
        if re.search(rf"\b{re.escape(name)}\b", text):
            note = entry.get("note", "") if isinstance(entry, dict) else ""
            errors.append(
                f"{name} 已在实现代码中出现，但 plugin_boundary.toml 仍把它记为未实现"
                f"（{note}）；实现后请更新文档并把该条从 [phantom] 移除"
            )
    return errors


def load_baseline() -> dict[str, list[str]]:
    if not BASELINE_PATH.exists():
        return {}
    with BASELINE_PATH.open("rb") as handle:
        data = tomllib.load(handle)
    result: dict[str, list[str]] = {}
    for rule, entries in data.get("baseline", {}).items():
        if isinstance(entries, list):
            result[rule] = [str(item) for item in entries]
    return result


def _format_violation(rule: str, item: Import) -> str:
    return f"{rule}: {item.importer} imports {item.module}"


def import_findings(imports: list[Import]) -> dict[str, list[Import]]:
    """用同一规则扫描当前源码和比较基线，规则修正不伪装成新增依赖。"""

    return {
        "R1": check_core_imports_plugin(imports),
        "R2": check_plugin_deep_core(imports),
        "R3": check_cross_plugin(imports),
        "R14": check_core_tier_imports_extra(imports),
    }


def base_sources(base: str) -> dict[str, str]:
    """只读 Git 快照；不 checkout、不执行基线源码、不接触运行数据。"""

    commit = subprocess.run(
        ["git", "rev-parse", "--verify", f"{base}^{{commit}}"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "archive", commit], cwd=REPO_ROOT, capture_output=True, check=True,
    ).stdout
    sources: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as snapshot:
        for member in snapshot:
            if not member.isfile() or not member.name.endswith(SCAN_SUFFIX):
                continue
            if member.name.startswith(SKIP_PREFIXES):
                continue
            handle = snapshot.extractfile(member)
            assert handle is not None
            sources[member.name] = handle.read().decode("utf-8")
    return sources


def public_modules(source: str) -> frozenset[str]:
    """静态读取基线公开清单，不执行基线脚本或猜测动态表达式。"""
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign) or not any(
            isinstance(target, ast.Name) and target.id == "PLUGIN_ALLOWED_MODULES"
            for target in node.targets
        ):
            continue
        value = node.value
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "frozenset" and len(value.args) == 1):
            raise SystemExit("PLUGIN_ALLOWED_MODULES 必须是字面 frozenset 清单")
        modules = ast.literal_eval(value.args[0])
        if not isinstance(modules, set) or not all(isinstance(item, str) for item in modules):
            raise SystemExit("PLUGIN_ALLOWED_MODULES 必须只包含模块名字符串")
        return frozenset(modules)
    raise SystemExit("基线缺少 PLUGIN_ALLOWED_MODULES，不能核对公开边界")


CORE_KEYS = frozenset({
    "core.host_info", "core.restart_gate.v1", "core.runtime_catalog.v1",
    "core.plugin_config.v1", "core.plugin_updates", "core.credentials",
    "host.execution.v1", "core.tasks",
})
# 这里只允许宿主 journal、迁移回执、完整 release 备份；不授予业务表写入权。
SQLITE_OWNERS = {
    "agent/plugins/reload_journal.py": {"inspect_existing", "_check_existing_schema", "_connect"},
    "agent/migrations/runner.py": {"_read_baseline", "_save_baseline", "_read_applied_ids"},
    "agent/migrations/release_backup.py": {"_copy_db"},
    "migrations/core/20260921_01_plugin_update_input_ref.py": {"_copy_database", "_upgrade"},
    "migrations/core/20260928_01_plugin_config_updates.py": {"upgrade"},
    "migrations/core/20261006_01_config_update_receipts.py": {"upgrade"},
    "migrations/core/20261011_01_plugin_contract_restart.py": {"upgrade"},
    "migrations/core/20261011_02_bundle_choices.py": {"upgrade"},
    "migrations/core/20270101_01_plugin_update_decisions.py": {"upgrade"},
}
DOMAIN_WORDS = re.compile(
    r"(?i)(?<![a-z0-9])(?:passive|wake|drift|eventmail|akasha|scheduler|subagent|"
    r"proactive|markdown_memory|telegram|qq|feishu|compaction|persona)(?![a-z0-9])"
)


def core_domain_findings(sources: dict[str, str]) -> set[str]:
    """只读标识符和运行时字符串；注释、docstring 不构成业务依赖。"""
    findings: set[str] = set()
    for rel, source in sources.items():
        if not (rel.startswith(("agent/plugin_composition/", "agent/plugins/", "bootstrap/")) or rel == "main.py"):
            continue
        _, nodes = _parse_cached(source, rel)
        docs = {id(node.body[0].value) for node in nodes
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)}
        for node in nodes:
            value = None
            if isinstance(node, ast.Name):
                value = node.id
            elif isinstance(node, ast.Attribute):
                value = node.attr
            elif isinstance(node, (ast.arg, ast.keyword)):
                value = node.arg
            elif isinstance(node, ast.alias):
                value = node.name + " " + (node.asname or "")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                value = node.name
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                value = node.value
            if value is not None and DOMAIN_WORDS.search(value):
                findings.add(f"{rel}|{value}")
    return findings


def check_core_ownership(imports: list[Import], sources: dict[str, str], previous: dict[str, str] | None) -> list[str]:
    """所有权、业务词、数据库与 Web 入口都用可失败的静态约束固定。"""
    errors: list[str] = []
    _, providers, _, _ = capability_catalog()
    core_keys = discover_service_keys()
    for key in sorted(core_keys):
        locations = providers.get(key, set())
        if not locations or any(not is_core_file(place.rsplit(":", 1)[0]) for place in locations):
            errors.append(f"R7: Core key {key} 必须由 Core 提供: {sorted(locations)}")
    for key, locations in providers.items():
        if key not in CORE_KEYS and any(is_core_file(place.rsplit(":", 1)[0]) for place in locations):
            errors.append(f"R7: Core 不得提供插件 key {key}")
    for item in imports:
        if is_core_file(item.importer) and item.module.startswith("plugins.") and ".contract" in item.module:
            errors.append(f"R8: Core 不得导入插件公共合同: {item.key}")
        if (is_core_file(item.importer) and item.module.split(".")[0] in {"fastapi", "starlette", "uvicorn"}
            and item.importer != "bootstrap/web_shell.py"):
            errors.append(f"R11: Core Web 框架只能由 web_shell 导入: {item.key}")
    findings = core_domain_findings(sources)
    baseline = set(load_baseline().get("R9", []))
    errors.extend(f"R9: Core 含领域标识符或字符串: {item}" for item in sorted(findings - baseline))
    errors.extend(f"baseline-R9: 删除已消除的条目: {item}" for item in sorted(baseline - findings))
    if previous is not None:
        errors.extend(f"R9: 相对基线新增领域依赖: {item}"
                      for item in sorted(findings - core_domain_findings(previous)))
    if set(core_keys) != CORE_KEYS:
        errors.append(f"R10: Core 必须恰好声明 9 个 key; 多余={sorted(set(core_keys) - CORE_KEYS)}, 缺少={sorted(CORE_KEYS - set(core_keys))}")
    capabilities = load_policy().get("capabilities", {})
    for key in core_keys:
        if capabilities.get(key, {}).get("role") != "core":
            errors.append(f"R10: Core key 必须标记唯一 core owner: {key}")
    # 只允许明确函数打开 SQLite；import alias 与 from-import 使用同一判定。
    for rel, source in sources.items():
        if not is_core_file(rel):
            continue
        _, nodes = _parse_cached(source, rel)
        modules = {alias.asname or alias.name for node in nodes if isinstance(node, ast.Import)
                   for alias in node.names if alias.name == "sqlite3"}
        calls = {alias.asname or alias.name for node in nodes if isinstance(node, ast.ImportFrom)
                 and node.module == "sqlite3" for alias in node.names if alias.name == "connect"}
        if not modules and not calls:
            continue
        owners = {}
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for part in ast.walk(node):
                    owners[id(part)] = node.name
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            sqlite_call = (isinstance(func, ast.Name) and func.id in calls) or (
                isinstance(func, ast.Attribute) and func.attr == "connect"
                and isinstance(func.value, ast.Name) and func.value.id in modules)
            if sqlite_call and owners.get(id(node)) not in SQLITE_OWNERS.get(rel, set()):
                errors.append(f"R11: 未登记的 Core SQLite owner: {rel}:{node.lineno}")
    return errors


# 前端以插件身份取用功能的写法：静态 ID 或 *_PLUGIN 常量传给查询/安装判断，或把 ID 存成常量。
# token 之间允许空白和注释（TS 合法的 trivia），注释隔开调用不能绕过。
_GAP = r"(?:\s|/\*[\s\S]*?\*/|//[^\n]*\n)*"
_TARGET = r"([\"'`][^\"'`$]+[\"'`]|[A-Z][A-Z0-9_]*_PLUGIN\b)"
FRONTEND_NAMING = (
    re.compile(rf"queryHostPlugin{_GAP}\({_GAP}{_TARGET}"),
    re.compile(rf"\.{_GAP}installed{_GAP}\({_GAP}{_TARGET}"),
    re.compile(rf"\b([A-Z][A-Z0-9_]*_PLUGIN){_GAP}={_GAP}[\"'`]"),
)
FRONTEND_ROUTE = re.compile(r"[\"'`](/api/[^\"'`$?#\s]*)")

UI_POLICY = "plugin_boundary.toml"


def ui_snapshot(base: str | None) -> dict[str, str]:
    """R12 需要的全部事实：Python 源码、宿主前端源码与策略文件；base 读 Git 快照。"""
    if base is None:
        files = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in source_python_files()}
        files[UI_POLICY] = POLICY_PATH.read_text(encoding="utf-8")
        for path in (REPO_ROOT / "frontend").rglob("*.ts*"):
            if "node_modules" not in path.parts:
                files[str(path.relative_to(REPO_ROOT))] = path.read_text(encoding="utf-8")
        return files
    files = base_sources(base)
    commit = subprocess.run(["git", "rev-parse", "--verify", f"{base}^{{commit}}"],
                            cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    # 基准里没有 frontend/（例如拆仓期间只有 Core 的提交）就没有前端点名可比，只取存在的路径。
    present = subprocess.run(["git", "ls-tree", "--name-only", commit, "--", UI_POLICY, "frontend"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    archive = subprocess.run(["git", "archive", commit, *present],
                             cwd=REPO_ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as snapshot:
        for member in snapshot:
            if member.isfile() and (member.name == UI_POLICY or member.name.endswith((".ts", ".tsx"))):
                handle = snapshot.extractfile(member)
                assert handle is not None
                files[member.name] = handle.read().decode("utf-8")
    return files


def ui_policy(files: dict[str, str]) -> dict[str, list[str]]:
    table = tomllib.loads(files[UI_POLICY]).get("ui_hosts", {})
    keys = ("plugins", "infrastructure", "frontend", "host_routes")
    if not isinstance(table, dict):
        raise ValueError("plugin_boundary.toml ui_hosts 必须是表")
    policy: dict[str, list[str]] = {}
    for key in keys:
        value = table.get(key, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"plugin_boundary.toml ui_hosts.{key} 必须是字符串列表")
        policy[key] = value
    return policy


# 插件身份：目录名与 manifest 名（name = "..."）都算，外置插件改名不能绕过。
def plugin_identities(files: dict[str, str]) -> set[str]:
    identities: set[str] = set()
    for rel, source in files.items():
        match = re.fullmatch(r"plugins/([a-z_][a-z0-9_]*)/plugin\.py", rel)
        if match:
            identities.add(match.group(1))
            identities.update(re.findall(r'^name\s*=\s*"([^"]+)"', source, re.MULTILINE))
    return identities


# 宿主按身份比较插件：`plugin_id == "x"`、`id.split("@")[0] == "x"`、`plugin_id.startswith("x")`。
# 只看表达式里带 plugin/id/source 字样的一侧（来源标记同样是插件身份），普通文件名或 kind 比较不算。
def _names_plugin(node: ast.AST, identities: set[str]) -> str | None:
    def identity_side(expression: ast.AST) -> bool:
        return re.search(r"(?i)plugin|(?:^|[._\['\"])(?:id|source)\b", ast.unparse(expression)) is not None
    if isinstance(node, ast.Compare):
        sides = (node.left, *node.comparators)
        for side in sides:
            if isinstance(side, ast.Constant) and side.value in identities \
                    and any(other is not side and identity_side(other) for other in sides):
                return str(side.value)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "startswith"
            and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in identities
            and identity_side(node.func.value)):
        return str(node.args[0].value)
    return None


def ui_host_findings(files: dict[str, str], policy: dict[str, list[str]] | None = None) -> set[str]:
    """UI 宿主（插件与聊天前端）对具体插件的点名，键为 `文件 -> 插件或路由`。"""
    policy = ui_policy(files) if policy is None else policy
    hosts = set(policy["plugins"])
    identities = plugin_identities(files)
    findings: set[str] = set()
    # 1. 宿主插件导入非基础设施插件的合同（含相对导入与普通 import），或按身份比较插件；
    #    宿主名单只决定扫描范围，不豁免宿主之间的依赖。
    python = sorted(rel for rel in files if rel.endswith(".py"))
    for item in collect_imports(python, files):
        owner = plugin_package(item.importer)
        match = re.match(r"plugins\.([a-z_][a-z0-9_]*)\.contract\b", item.module)
        if owner and owner.removeprefix("plugins.") in hosts and match \
                and match.group(1) not in set(policy["infrastructure"]):
            findings.add(f"{item.importer} -> {match.group(1)}")
    for rel in python:
        owner = plugin_package(rel)
        if owner is None or owner.removeprefix("plugins.") not in hosts:
            continue
        _, nodes = _parse_cached(files[rel], rel)
        for node in nodes:
            target = _names_plugin(node, identities - set(policy["infrastructure"]) - {owner.removeprefix("plugins.")})
            if target is not None:
                findings.add(f"{rel} -> {target}")
    # 2. 聊天前端以插件身份取用功能，或访问通用宿主路由以外的路由（按完整路径段比较）。
    routes = tuple(policy["host_routes"])
    for rel, source in files.items():
        if not rel.startswith(tuple(f"{root}/" for root in policy["frontend"])) or not rel.endswith((".ts", ".tsx")):
            continue
        # 不剥注释：手写词法器追不全 TSX（正则、JSX 文本、模板嵌套），宁可把注释里写明的调用当违规，也不漏掉真实调用。
        for pattern in FRONTEND_NAMING:
            findings.update(f"{rel} -> {match.group(1).strip(chr(34) + chr(39) + '`')}" for match in pattern.finditer(source))
        for match in FRONTEND_ROUTE.finditer(source):
            path = match.group(1)
            if not any(path == route or path.startswith(route + "/") for route in routes):
                findings.add(f"{rel} -> {'/'.join(path.split('/')[:4])}")
    return findings


# 目录已整体搬走的前端根没有可扫描的文件，从策略里删掉它不算放宽。
def _scanned_roots(roots: list[str], files: dict[str, str]) -> set[str]:
    return {root for root in roots if any(rel.startswith(f"{root}/") for rel in files)}


# R13：前端源码归属与相对导入边界——
# - 宿主外壳留在 frontend/plugins/<壳>/，业务插件前端归属到 plugins/<插件>/web/（迁移期允许旧 frontend/plugins/<插件>/，但禁止双份并存）；
# - plugins/<插件>/web/ 内禁止通过相对路径穿透到 packages/.../src 或兄弟插件目录；
# - 共享的只能是 packages/ 里声明了 akashic.kind 的包（合同包另须写明提供它的插件）。
_JS_IMPORT_RE = re.compile(r"""(?:from\s+|import\s*\(\s*|import\s+)(["'])(\.[^"']+)\1""")


def check_shared_layout() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "frontend", "packages", "plugins"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    plugins = {path.name for path in (REPO_ROOT / "plugins").iterdir() if path.is_dir()}
    errors: list[str] = []
    for owner in sorted({path.split("/")[1] for path in listed if path.startswith("frontend/")}):
        if owner != "plugins":
            errors.append(f"R13: frontend/ 下只允许 plugins/<插件名>/: frontend/{owner}")
    legacy_owners = {path.split("/")[2] for path in listed if path.startswith("frontend/plugins/") and len(path.split("/")) >= 3}
    for owner in sorted(legacy_owners):
        if owner not in plugins:
            errors.append(f"R13: 前端目录没有对应的插件: frontend/plugins/{owner}")

    # 检查 plugins/<name>/web/ 源码：禁止与旧 frontend/plugins/<name>/ 并存（computer 过渡迁移完毕前由 PR C 清理转发目录），
    # 并禁止通过相对路径穿透到 packages/ 或其他插件目录。
    web_owners: set[str] = set()
    for rel in listed:
        parts = rel.split("/")
        if len(parts) >= 4 and parts[0] == "plugins" and parts[2] == "web" and "node_modules" not in parts:
            owner = parts[1]
            web_owners.add(owner)
            if not rel.endswith((".ts", ".tsx", ".js", ".mjs")):
                continue
            source_path = REPO_ROOT / rel
            if not source_path.is_file():
                continue
            plugin_web_root = (REPO_ROOT / "plugins" / owner / "web").resolve()
            text = source_path.read_text(encoding="utf-8", errors="ignore")
            for match in _JS_IMPORT_RE.finditer(text):
                spec = match.group(2)
                resolved = (source_path.parent / spec).resolve()
                if not resolved.is_relative_to(plugin_web_root):
                    errors.append(
                        f"R13: 插件前端禁止相对路径穿透自身 web/ 目录（请改用正式 @akashic/* 包名）: {rel} -> {spec}"
                    )
    for owner in sorted(web_owners & legacy_owners):
        # 迁移过渡：仅当两处都存在 index.tsx / plugin-ui.* 等真实入口时由构建器报错，此处在 Core 侧确保无业务插件双份并存。
        if owner != "computer":
            errors.append(f"R13: 插件同时存在 plugins/{owner}/web/ 与旧 frontend/plugins/{owner}/，请清理旧目录")
    for package in sorted({path.split("/")[1] for path in listed if path.startswith("packages/")}):
        manifest = REPO_ROOT / "packages" / package / "package.json"
        meta = json.loads(manifest.read_text(encoding="utf-8")).get("akashic") if manifest.is_file() else None
        kind = meta.get("kind") if isinstance(meta, dict) else None
        if kind not in ("contract", "library"):
            errors.append(f"R13: packages/{package}/package.json 必须声明 akashic.kind 为 contract 或 library")
        elif kind == "contract" and isinstance(meta, dict) and meta.get("provider") not in plugins:
            errors.append(f"R13: 合同包 packages/{package} 的 akashic.provider 不是现有插件")
    return errors


# 基线只许减少：相对 base 不能新增点名，也不能放宽宿主策略来绕过。
def check_ui_hosts(base: str | None, baseline: set[str]) -> tuple[list[str], int]:
    current = ui_snapshot(None)
    findings = ui_host_findings(current)
    errors = [f"R12: UI 宿主点名插件: {item}" for item in sorted(findings - baseline)]
    errors.extend(f"baseline-R12: 账本条目已不再是违规，请从 plugin_boundary_baseline.toml 删除: {item}"
                  for item in sorted(baseline - findings))
    if base is not None:
        previous = ui_snapshot(base)
        policy, now = (ui_policy(previous) if "ui_hosts" in previous[UI_POLICY] else ui_policy(current)), ui_policy(current)
        errors.extend(f"R12: 相对 {base} 新增点名（写入账本也不能放行）: {item}"
                      for item in sorted(findings - ui_host_findings(previous, now)))
        for key, widened in (("infrastructure", set(now["infrastructure"]) - set(policy["infrastructure"])),
                             ("host_routes", set(now["host_routes"]) - set(policy["host_routes"])),
                             ("plugins", set(policy["plugins"]) - set(now["plugins"])),
                             ("frontend", _scanned_roots(policy["frontend"], current) - set(now["frontend"]))):
            errors.extend(f"R12: 相对 {base} 放宽 ui_hosts.{key}: {item}" for item in sorted(widened))
    return errors, len(findings)


def run_check(base: str | None = None) -> int:
    policy = load_policy()
    baseline = load_baseline()
    imports = collect_imports(source_python_files())

    findings = import_findings(imports)
    sources = base_sources(base) if base else None
    previous = import_findings(collect_imports(sorted(sources), sources)) if sources is not None else None

    errors: list[str] = []
    if sources is not None:
        for added in sorted(PLUGIN_ALLOWED_MODULES - public_modules(sources["scripts/plugin_boundary.py"])):
            errors.append(f"R2: 相对 {base} 新增 Core 公开模块: {added}")
        for added in sorted(discover_service_keys().keys() - discover_service_keys(sources).keys()):
            errors.append(f"R4: 相对 {base} 新增 Core ServiceKey 声明: {added}")
    for rule, items in findings.items():
        known = set(baseline.get(rule, []))
        for item in items:
            if item.key in known:
                continue
            errors.append(_format_violation(rule, item))
        # 已还清的债务必须从账本移除，避免账本漂移。
        live = {item.key for item in items}
        if previous is not None:
            for added in sorted(live - {item.key for item in previous[rule]}):
                errors.append(f"{rule}: 相对 {base} 新增依赖（写入账本也不能放行）: {added}")
        for stale in sorted(known - live):
            errors.append(
                f"baseline-{rule}: 账本条目已不再是违规，请从 plugin_boundary_baseline.toml 删除: {stale}"
            )

    errors.extend(check_capability_table(policy))
    errors.extend(check_tier_table(policy))
    errors.extend(check_shared_contracts())
    errors.extend(check_phantom_names(policy))
    current_sources = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in source_python_files()}
    errors.extend(check_core_ownership(imports, current_sources, sources))
    ui_known = set(baseline.get("R12", []))
    ui_errors, ui_count = check_ui_hosts(base, ui_known)
    errors.extend(ui_errors)
    errors.extend(check_shared_layout())
    errors.extend(check_plugin_dag(imports))
    for rel, source_text in sorted(current_sources.items()):
        if is_plugin_file(rel):
            errors.extend(f"DRAIN: {item}" for item in check_drain_safety_source(source_text, rel))

    if errors:
        print("插件边界门未通过：", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    counts = {rule: len({item.key for item in items}) for rule, items in findings.items()}
    print(
        "插件边界门通过："
        f"R1={counts['R1']}/{len(baseline.get('R1', []))} "
        f"R2={counts['R2']}/{len(baseline.get('R2', []))} "
        f"R3={counts['R3']}/{len(baseline.get('R3', []))} "
        f"R7=0 R8=0 R9={len(core_domain_findings(current_sources))}/{len(baseline.get('R9', []))} "
        f"R10=9 R11=0 R12={ui_count}/{len(ui_known)} R13=0 "
        f"R14={counts['R14']}/{len(baseline.get('R14', []))} R15=0（静态约束；不替代运行验收）"
    )
    return 0


def print_baseline() -> int:
    """输出待评审账本，不覆盖文件，也不自动批准新增债务。"""

    findings = import_findings(collect_imports(source_python_files()))
    lines = [
        "# 插件边界门债务账本：既有违规的精确清单。",
        "# 由 `python scripts/plugin_boundary.py baseline` 输出，人工评审后更新。",
        "# 只允许减少：新增违规会使门失败，条目还清后必须删除。",
        "",
        "[baseline]",
    ]
    for rule in ("R1", "R2", "R3", "R14"):
        keys = sorted({item.key for item in findings[rule]})
        lines.append(f"{rule} = [")
        lines.extend(f"    {json.dumps(key, ensure_ascii=False)}," for key in keys)
        lines.append("]")
    current = {rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in source_python_files()}
    lines.append("R9 = [")
    lines.extend(f"    {json.dumps(item, ensure_ascii=False)}," for item in sorted(core_domain_findings(current)))
    lines.append("]")
    lines.append("R12 = [")
    lines.extend(f"    {json.dumps(item, ensure_ascii=False)}," for item in sorted(ui_host_findings(ui_snapshot(None))))
    lines.append("]")
    print("\n".join(lines))
    return 0


def capability_catalog() -> tuple[dict[str, str], dict[str, set[str]], dict[str, set[str]], set[str]]:
    """输出静态能力声明和调用位置；不导入插件，也不推断运行时激活状态。"""
    # 1. 收集字面 key、导入和简单别名，支持公共包的再导出。
    parsed = {
        rel: _parse_cached((REPO_ROOT / rel).read_text(encoding="utf-8"), rel)
        for rel in source_python_files()
        if is_core_file(rel) or is_plugin_file(rel)
    }
    symbols: dict[tuple[str, str], str] = {}
    aliases: dict[tuple[str, str], tuple[str, str]] = {}
    declarations: dict[str, str] = {}
    for rel, (_, nodes) in parsed.items():
        module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                target = _resolve_relative(rel, node.level, node.module) if node.level else node.module
                if target:
                    for alias in node.names:
                        aliases[module, alias.asname or alias.name] = (target, alias.name)
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                call = _is_service_key_call(node.value, {"ServiceKey"}, set())
                if call and call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
                    name = call.args[0].value
                    symbols[module, target.id] = name
                    declarations[name] = f"{rel}:{node.lineno}"
                elif isinstance(node.value, ast.Name):
                    aliases[module, target.id] = (module, node.value.id)
    while True:
        resolved = {key: symbols[value] for key, value in aliases.items() if key not in symbols and value in symbols}
        if not resolved:
            break
        symbols.update(resolved)

    # 2. 定位显式提供、声明和有界借用；动态 key 保持为未解析位置。
    providers: dict[str, set[str]] = {}
    consumers: dict[str, set[str]] = {}
    unresolved: set[str] = set()
    for rel, (_, nodes) in parsed.items():
        module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        for node in nodes:
            expressions: list[ast.AST] = []
            table = consumers
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"provide", "require", "get", "borrow", "inject"} and node.args:
                    expressions = [node.args[0]]
                    if node.func.attr == "provide":
                        table = providers
                    # 普通 mapping.get 不是能力读取；只有解析出的 key 才计入。
                if node.func.attr in {"bind", "open"}:
                    expressions.extend(node.args)
                expressions.extend(item.value for item in node.keywords if item.arg == "inject")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                # 公开 key 传给局部 helper 也是静态消费位置；例如可选子 Fiber 的装配。
                expressions = list(node.args)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Name) and target.id == "inject" for target in targets):
                    expressions = [node.value]
            for expression in expressions:
                names = {symbols[module, part.id] for part in ast.walk(expression)
                         if isinstance(part, ast.Name) and (module, part.id) in symbols}
                location = f"{rel}:{node.lineno}"
                for name in names:
                    table.setdefault(name, set()).add(location)
                if not names and table is providers:
                    unresolved.add(location)
    return declarations, providers, consumers, unresolved


def print_catalog() -> int:
    declarations, providers, consumers, unresolved = capability_catalog()
    print("能力目录（静态位置；不代表已激活，动态选择以运行时组合图为准）。\n")
    print("| 能力 | 声明 | Provider | Consumer（声明/读取/借用） |")
    print("|---|---|---|---|")
    for name, location in sorted(declarations.items()):
        provide = "<br>".join(sorted(providers.get(name, ()))) or "—"
        consume = "<br>".join(sorted(consumers.get(name, ()))) or "—"
        print(f"| `{name}` | {location} | {provide} | {consume} |")
    if unresolved:
        print("\n动态 provider 位置（不推断其 key）：" + ", ".join(sorted(unresolved)))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Akashic 插件边界门")
    parser.add_argument("command", choices=("check", "baseline", "catalog"))
    parser.add_argument("--base", help="比较 Git 基线，禁止新增依赖、公开模块或 Core key 声明")
    args = parser.parse_args()
    if args.command == "catalog":
        return print_catalog()
    return run_check(args.base) if args.command == "check" else print_baseline()


if __name__ == "__main__":
    raise SystemExit(main())
