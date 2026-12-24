"""插件排空安全静态门禁：拦截无界占住排空锁的模式，要求显式 `# SAFETY(drain):` 理由。"""

from __future__ import annotations

import ast
from functools import lru_cache
import io
from pathlib import Path
import re
import sys
import tokenize
import unicodedata

from agent.plugins.static_manifest import PluginSourceCompileError

# Bump when the rules or their prefilter change. Only clean results persist.
DRAIN_SAFETY_RULE_VERSION = 1
_SAFETY_PREFIX_RE = re.compile(r"^#\s*SAFETY\(drain\)(.*)$")
_SAFETY_VALID_RE = re.compile(r"^#\s*SAFETY\(drain\):\s*(\S.*)$")
_SKIP_DIRS = frozenset({"__pycache__", ".venv", "node_modules", ".git"})
_TASK_SPAWNERS = frozenset({"create_task", "ensure_future"})
_STREAM_RESPONSES = frozenset({"StreamingResponse", "EventSourceResponse"})
_TIMEOUT_CONTEXTS = frozenset({"timeout", "timeout_at"})


class PluginDrainSafetyError(PluginSourceCompileError):
    """插件源码违反排空安全门禁。"""


def _call_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    return expr.attr if isinstance(expr, ast.Attribute) else None


def _ref_key(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        prefix = _ref_key(expr.value)
        return f"{prefix}.{expr.attr}" if prefix is not None else expr.attr
    return None


def _is_true_kw(call: ast.Call, name: str) -> bool:
    return any(
        kw.arg == name and isinstance(kw.value, ast.Constant) and kw.value.value is True
        for kw in call.keywords
    )


def _is_non_releasable_scope_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute):
        return False
    if expr.func.attr == "runtime_scope":
        return True
    return expr.func.attr == "call_scope" and not _is_true_kw(expr, "releasable")


def _is_non_releasable_entrypoint_wrap(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "entrypoint"
        and not _is_true_kw(node, "releasable")
    )


def _is_non_releasable_entrypoint_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Attribute) and dec.attr == "entrypoint":
        return True
    return _is_non_releasable_entrypoint_wrap(dec)


def _is_bounded_timeout_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call) or _call_name(expr.func) not in _TIMEOUT_CONTEXTS:
        return False
    first = expr.args[0] if expr.args else next((kw.value for kw in expr.keywords if kw.arg == "delay"), None)
    return not (isinstance(first, ast.Constant) and first.value is None)


def _contains_async_wait(node: ast.AST) -> bool:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, (ast.Await, ast.AsyncFor, ast.AsyncWith)) or _contains_async_wait(child):
            return True
    return False


def _collect_safety_comments(source: str, label: str) -> tuple[set[int], set[int], list[str]]:
    justified: set[int] = set()
    comment_lines: set[int] = set()
    errors: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type != tokenize.COMMENT:
            continue
        line_no = tok.start[0]
        comment_lines.add(line_no)
        text = tok.string.strip()
        if _SAFETY_PREFIX_RE.match(text) is None:
            continue
        valid = _SAFETY_VALID_RE.match(text)
        if valid is None or len(valid.group(1).strip()) < 4:
            errors.append(f"{label}:{line_no}: DRAIN003: `# SAFETY(drain):` 必须写明具体保护的状态写入与有界结束条件")
            continue
        justified.add(line_no)
    return justified, comment_lines, errors


def check_drain_safety_source(source: str, label: str, *, compiled: bool = False) -> tuple[str, ...]:
    """Check drain rules. Only callers that verified these bytes may skip syntax checks."""
    return _check_source(source, label, compiled, DRAIN_SAFETY_RULE_VERSION)


@lru_cache(maxsize=512)
def _check_source(source: str, label: str, compiled: bool, rule_version: int) -> tuple[str, ...]:
    """Share checks only within the same rule version and syntax contract."""
    normalized = source.lstrip("\ufeff")
    # Python normalizes identifiers, including full-width spellings of entrypoint.
    names = unicodedata.normalize("NFKC", normalized)
    # DRAIN001 requires entrypoint. DRAIN002 requires one of these three anchors.
    anchored = any(name in names for name in ("runtime_scope", "call_scope", "entrypoint"))
    justified: set[int] = set()
    comment_lines: set[int] = set()
    errors: list[str] = []
    try:
        # DRAIN003 also applies to comments with no protected statement.
        if "SAFETY(drain)" in normalized or re.search(r"\r(?!\n)", normalized):
            justified, comment_lines, errors = _collect_safety_comments(normalized, label)
        # An encoding cookie can make compile(bytes) see different text from ast.parse(str).
        if not anchored and compiled and not re.search(r"coding[:=]", normalized):
            return tuple(errors)
        tree = ast.parse(normalized, filename=label)
    except (SyntaxError, tokenize.TokenError, UnicodeError) as error:
        raise PluginSourceCompileError(f"插件源码无法编译: {label}") from error
    if not anchored:
        return tuple(errors)
    lines = normalized.splitlines() if justified else []

    def is_justified(*targets: int) -> bool:
        if not justified:
            return False
        for target in targets:
            cursor = target - 1
            while cursor >= 1:
                if cursor in justified:
                    return True
                raw = lines[cursor - 1].strip() if cursor <= len(lines) else ""
                if not raw or cursor in comment_lines or raw.startswith("@"):
                    cursor -= 1
                    continue
                break
        return False

    entrypoint_func_names: set[str] = set()
    entrypoint_callable_refs: set[str] = set()
    for node in ast.walk(tree):
        if _is_non_releasable_entrypoint_wrap(node) and isinstance(node, ast.Call):
            op = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "operation"), None)
            if op is not None and (name := _call_name(op)) is not None:
                entrypoint_func_names.add(name)
        elif isinstance(node, ast.Assign) and _is_non_releasable_entrypoint_wrap(node.value):
            for target in node.targets:
                if (ref := _ref_key(target)) is not None:
                    entrypoint_callable_refs.add(ref)
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_non_releasable_entrypoint_wrap(node.value):
            if (ref := _ref_key(node.target)) is not None:
                entrypoint_callable_refs.add(ref)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_non_releasable_entrypoint_decorator(dec) for dec in node.decorator_list):
                entrypoint_func_names.add(node.name)
                entrypoint_callable_refs.add(node.name)

    def walk_block(stmts: list[ast.stmt], *, drain_anchors: tuple[int, ...], in_timeout: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                anchors = (stmt.lineno,) if stmt.name in entrypoint_func_names else ()
                walk_block(stmt.body, drain_anchors=anchors, in_timeout=False)
            elif isinstance(stmt, ast.ClassDef):
                walk_block(stmt.body, drain_anchors=(), in_timeout=False)
            else:
                walk_node(stmt, drain_anchors=drain_anchors, in_timeout=in_timeout)

    def walk_node(node: ast.AST, *, drain_anchors: tuple[int, ...], in_timeout: bool) -> None:
        if isinstance(node, (ast.With, ast.AsyncWith)):
            next_anchors, next_timeout = drain_anchors, in_timeout
            for item in node.items:
                if _is_non_releasable_scope_call(item.context_expr):
                    next_anchors = (*next_anchors, node.lineno)
                if _is_bounded_timeout_call(item.context_expr):
                    next_timeout = True
                walk_expr(item.context_expr, stmt_lineno=node.lineno, drain_anchors=drain_anchors)
            walk_block(node.body, drain_anchors=next_anchors, in_timeout=next_timeout)
            return

        if isinstance(node, ast.While):
            walk_expr(node.test, stmt_lineno=node.lineno, drain_anchors=drain_anchors)
            if (
                drain_anchors and not in_timeout
                and isinstance(node.test, ast.Constant) and node.test.value is True
                and _contains_async_wait(node) and not is_justified(node.lineno, *drain_anchors)
            ):
                errors.append(
                    f"{label}:{node.lineno}: DRAIN002: 排空保护区（entrypoint/runtime_scope/call_scope）内禁止无 "
                    "asyncio.timeout 约束的 `while True` 异步循环；常驻读取请改用 `ctx.spawn()`、`ctx.read_scope()` "
                    "或 `ctx.read_entrypoint()`，确需有界写排空保护请在上一行声明 `# SAFETY(drain): <理由>`"
                )
            walk_block(node.body, drain_anchors=drain_anchors, in_timeout=in_timeout)
            walk_block(node.orelse, drain_anchors=drain_anchors, in_timeout=in_timeout)
            return

        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                walk_block([child], drain_anchors=drain_anchors, in_timeout=in_timeout)
            elif isinstance(child, ast.expr):
                walk_expr(child, stmt_lineno=getattr(node, "lineno", 1), drain_anchors=drain_anchors)
            else:
                walk_node(child, drain_anchors=drain_anchors, in_timeout=in_timeout)

    def walk_expr(expr: ast.expr, *, stmt_lineno: int, drain_anchors: tuple[int, ...]) -> None:
        if isinstance(expr, ast.Call):
            callee = _call_name(expr.func)
            if callee in _TASK_SPAWNERS:
                arg = expr.args[0] if expr.args else next((kw.value for kw in expr.keywords if kw.arg == "coro"), None)
                spawns_entrypoint = isinstance(arg, ast.Call) and (
                    _is_non_releasable_entrypoint_wrap(arg.func) or (_ref_key(arg.func) in entrypoint_callable_refs)
                )
                if spawns_entrypoint and not is_justified(expr.lineno, stmt_lineno, *drain_anchors):
                    errors.append(
                        f"{label}:{expr.lineno}: DRAIN001: 禁止把 `ctx.entrypoint` 交给 `{callee}`"
                        "（脱离 Fiber 任务表会占住排空锁导致卸载死锁）；后台任务请改用 `await ctx.spawn(..., name=...)`，"
                        "只读入口请改用 `ctx.read_entrypoint(...)`，确需有界写排空保护请声明 `# SAFETY(drain): <理由>`"
                    )
            if drain_anchors and callee in _STREAM_RESPONSES and not is_justified(expr.lineno, stmt_lineno, *drain_anchors):
                errors.append(
                    f"{label}:{expr.lineno}: DRAIN002: 排空保护区内禁止构造 `{callee}` 长流响应；"
                    "展示流请走 `ctx.read_scope()` 或 Dashboard GET 只读路由，确需排空保护请声明 `# SAFETY(drain): <理由>`"
                )
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                walk_expr(child, stmt_lineno=stmt_lineno, drain_anchors=drain_anchors)
            elif isinstance(child, ast.keyword):
                walk_expr(child.value, stmt_lineno=stmt_lineno, drain_anchors=drain_anchors)

    walk_block(tree.body, drain_anchors=(), in_timeout=False)
    return tuple(errors)


def collect_plugin_drain_safety_errors(code_dir: Path, *, root_label: Path | None = None) -> list[str]:
    """扫描插件目录下全部 Python 源码并返回排空安全违规列表。"""
    errors: list[str] = []
    base = root_label or code_dir
    for source_path in sorted(code_dir.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in source_path.parts):
            continue
        label = source_path.relative_to(base).as_posix() if source_path.is_relative_to(base) else str(source_path)
        try:
            text = source_path.read_text(encoding="utf-8")
        except UnicodeError as error:
            raise PluginSourceCompileError(f"插件源码无法编译: {label}") from error
        errors.extend(check_drain_safety_source(text, label))
    return errors


def check_plugin_drain_safety(code_dir: Path) -> None:
    """校验插件目录的排空安全；违规抛出 PluginDrainSafetyError。"""
    violations = collect_plugin_drain_safety_errors(code_dir)
    if violations:
        raise PluginDrainSafetyError("插件排空安全检查未通过:\n" + "\n".join(violations))


def main(argv: list[str] | None = None) -> int:
    targets = [Path(arg) for arg in (sys.argv[1:] if argv is None else argv)]
    if not targets:
        print("用法: python -m agent.plugins.drain_safety <path>...", file=sys.stderr)
        return 2
    violations: list[str] = []
    for target in targets:
        resolved = target.resolve()
        if resolved.is_file():
            violations.extend(check_drain_safety_source(resolved.read_text(encoding="utf-8"), str(target)))
        elif resolved.is_dir():
            violations.extend(collect_plugin_drain_safety_errors(resolved, root_label=resolved.parent))
        else:
            print(f"路径不存在: {target}", file=sys.stderr)
            return 2
    for item in violations:
        print(item, file=sys.stderr)
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
