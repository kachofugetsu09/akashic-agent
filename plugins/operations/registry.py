"""OperationRegistry：统一注册、正交扩展解析、动态自省与两阶段执行。"""
from __future__ import annotations

import asyncio
import logging

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import json
import re
from typing import cast

from agent.plugin_composition import CompositionError, Context, Effect, FiberState
from agent.plugin_composition.runtime_catalog import RUNTIME_CATALOG
from plugins.ledger.contract import OwnerWrite

from .contract import (
    ActorKind,
    CliNodeHandle,
    ExtensionSpec,
    OperationRequest,
    OperationResult,
    OperationSpec,
    OptionSpec,
    cli_node_key,
)

logger = logging.getLogger(__name__)

_Fingerprint = tuple[str, str | None, tuple[str, ...]]
_ID_CONFLICT = OperationResult(False, "该请求 ID 已用于另一条调用；换一个 ID 重试", error_code="conflict")

_IDENT = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")


@dataclass(frozen=True, slots=True)
class _RegisteredOp:
    owner: str
    spec: OperationSpec
    context: Context


@dataclass(frozen=True, slots=True)
class _RegisteredExt:
    owner: str
    spec: ExtensionSpec
    context: Context


def _coerce_value(opt: OptionSpec, raw: str) -> object:
    if opt.value_type == "json":
        try:
            return json.loads(raw)
        except json.JSONDecodeError as err:
            # 不回显原值：JSON 参数可能是凭据。
            raise ValueError(f"选项 --{opt.name} 需要 JSON 值（第 {err.lineno} 行第 {err.colno} 列解析失败）") from None
    if opt.value_type == "bool":
        if raw.lower() in ("true", "1", "yes"):
            return True
        if raw.lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"选项 --{opt.name} 需要布尔值 (true/false)，收到 {raw!r}")
    if opt.value_type == "int":
        try:
            return int(raw)
        except ValueError as err:
            raise ValueError(f"选项 --{opt.name} 需要整数，收到 {raw!r}") from err
    if opt.choices and raw not in opt.choices:
        raise ValueError(f"选项 --{opt.name} 仅允许 [{', '.join(opt.choices)}]，收到 {raw!r}")
    return raw


def _parse_flags(tokens: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if not token.startswith("--") or len(token) <= 2:
            raise ValueError(f"无法识别的参数: {token!r}（请使用 --key value 格式）")
        body = token[2:]
        if "=" in body:
            key, val, idx = *body.split("=", 1), idx + 1
        elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            key, val, idx = body, tokens[idx + 1], idx + 2
        else:
            key, val, idx = body, "true", idx + 1
        if key in parsed:
            raise ValueError(f"选项重复: --{key}")
        parsed[key] = val
    return parsed


def _opt_view(opt: OptionSpec, prefix: str = "") -> dict[str, object]:
    return {
        "flag": f"--{prefix}{opt.name}",
        "type": opt.value_type,
        "required": opt.required,
        "choices": list(opt.choices),
        "set_once": opt.set_once,
        "description": opt.description,
    }


class OperationRegistry:
    """进程内 Operation 总线；所有注册经 Context.effect 托管，卸载即自动清理。"""

    def __init__(self) -> None:
        self._ops: dict[str, _RegisteredOp] = {}
        self._by_path: dict[tuple[str, ...], str] = {}
        self._exts: list[_RegisteredExt] = []
        # 回执与进行中的调用都绑定调用指纹（身份、会话、argv）：换身份或换参数不能借同一 ID 取结果。
        self._receipts: dict[str, tuple[_Fingerprint, OperationResult]] = {}
        self._inflight: dict[str, tuple[_Fingerprint, asyncio.Future[OperationResult]]] = {}
        self._catalog_ctx: Context | None = None
        self._changed = asyncio.Event()

    def _notify_changed(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    async def bind_runtime_catalog(self, ctx: Context) -> None:
        def attach() -> object:
            self._catalog_ctx = ctx
            return lambda: setattr(self, "_catalog_ctx", None) if self._catalog_ctx is ctx else None

        _ = await ctx.effect(attach, label="operations:runtime-catalog")

    def _is_updating(self) -> bool:
        ctx = self._catalog_ctx
        if ctx is None or ctx.fiber.state is not FiberState.ACTIVE:
            return False
        try:
            with ctx.call_scope(releasable=True), ctx.borrow(RUNTIME_CATALOG) as read_catalog:
                return bool(read_catalog is not None and read_catalog(ctx).get("updating"))
        except CompositionError:
            return False

    async def _resolve_active_op(self, path: tuple[str, ...]) -> _RegisteredOp | None:
        deadline = asyncio.get_running_loop().time() + 5.0
        while True:
            op_id = self._by_path.get(path)
            entry = self._ops.get(op_id) if op_id is not None else None
            if entry is not None and entry.context.fiber.state is FiberState.ACTIVE:
                return entry
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0 or (entry is None and not self._is_updating()):
                return entry
            waiter = self._changed
            with suppress(TimeoutError):
                await asyncio.wait_for(waiter.wait(), timeout=min(0.05, remaining))

    async def register(self, ctx: Context, spec: OperationSpec) -> Effect:
        if not spec.path or any(_IDENT.fullmatch(seg) is None for seg in spec.path):
            raise ValueError(f"无效的 CLI 路径: {spec.path!r}")
        if spec.operation_id in self._ops or spec.path in self._by_path:
            raise ValueError(f"重复注册 operation 或路径: {spec.operation_id}")
        entry = _RegisteredOp(owner=ctx.runtime.plugin_id, spec=spec, context=ctx)
        unhook = ctx.on_admission_closed(self._notify_changed)

        def attach() -> object:
            self._ops[spec.operation_id] = entry
            self._by_path[spec.path] = spec.operation_id
            self._notify_changed()

            def detach() -> None:
                unhook()
                if self._ops.get(spec.operation_id) is entry:
                    self._ops.pop(spec.operation_id, None)
                if self._by_path.get(spec.path) == spec.operation_id:
                    self._by_path.pop(spec.path, None)
                self._notify_changed()

            return detach

        effect = await ctx.effect(attach, label=f"operation:{spec.operation_id}")
        _ = await ctx.provide(
            cli_node_key(".".join(spec.path)),
            CliNodeHandle(operation_id=spec.operation_id, path=spec.path),
        )
        return effect

    async def extend(self, ctx: Context, spec: ExtensionSpec) -> Effect:
        if _IDENT.fullmatch(spec.namespace) is None:
            raise ValueError(f"无效的扩展命名空间: {spec.namespace!r}")
        if (spec.target_operation is None) == (spec.extension_point is None):
            raise ValueError("扩展必须且只能指定 target_operation 或 extension_point 之一")
        for existing in self._exts:
            if (
                existing.spec.target_operation == spec.target_operation
                and existing.spec.extension_point == spec.extension_point
                and existing.spec.namespace == spec.namespace
            ):
                raise ValueError(f"扩展命名空间冲突: {spec.namespace}")
        entry = _RegisteredExt(owner=ctx.runtime.plugin_id, spec=spec, context=ctx)

        def attach() -> object:
            self._exts.append(entry)
            return lambda: self._exts.remove(entry) if entry in self._exts else None

        target = spec.target_operation or f"point:{spec.extension_point}"
        return await ctx.effect(attach, label=f"operation-ext:{spec.namespace}->{target}")

    def _extensions_for(self, spec: OperationSpec) -> tuple[_RegisteredExt, ...]:
        points = set(spec.extension_points)
        return tuple(
            ext for ext in self._exts
            if ext.spec.target_operation == spec.operation_id
            or (ext.spec.extension_point is not None and ext.spec.extension_point in points)
        )

    def _visible(self, spec: OperationSpec, actor: ActorKind) -> bool:
        return actor == "user" or spec.audience != "user_only"

    def describe(self, path: tuple[str, ...] = (), *, actor: ActorKind = "agent") -> dict[str, object]:
        rows = []
        for op in sorted(self._ops.values(), key=lambda item: item.spec.path):
            if not self._visible(op.spec, actor) or (path and op.spec.path[: len(path)] != path):
                continue
            rows.append({
                "operation_id": op.spec.operation_id,
                "path": list(op.spec.path),
                "summary": op.spec.summary,
                "owner": op.owner,
                "options": [_opt_view(o) for o in op.spec.options],
                "extensions": [
                    {
                        "namespace": ext.spec.namespace,
                        "owner": ext.owner,
                        "options": [_opt_view(o, f"{ext.spec.namespace}.") for o in ext.spec.options],
                    }
                    for ext in self._extensions_for(op.spec)
                ],
            })
        return {"operations": rows}

    # 渐进式 help：按命令路径逐层展开。没写到命令时只列下一层（分组一行、命令一句话），写到具体命令才给参数。
    def render_help(self, path: tuple[str, ...] = (), *, actor: ActorKind = "agent") -> str:
        ops = cast(list[dict[str, object]], self.describe(path, actor=actor)["operations"])
        if not ops:
            return f"未找到匹配命令: {' '.join(path)}" if path else "当前没有可用命令。"
        leaf = [item for item in ops if tuple(cast(list[str], item["path"])) == path]
        if leaf and len(ops) == 1:
            return _render_command(leaf[0])
        # 1. 按下一层名字归拢：直接是命令的给一句话说明，下面还有命令的列出子命令名。
        children: dict[str, list[dict[str, object]]] = {}
        for item in ops:
            full = cast(list[str], item["path"])
            if len(full) > len(path):
                children.setdefault(full[len(path)], []).append(item)
        prefix = " ".join(path)
        title = f"{prefix} 下的命令" if path else "命令分组"
        lines = [f"{title}（`help {prefix + ' ' if prefix else ''}<名字>` 逐层展开，写到具体命令时列出参数）："]
        for name, items in sorted(children.items()):
            lines.append(_render_child(path + (name,), items))
        # 2. 当前路径本身也是命令时（同时有子命令），把它的参数附在最后。
        if leaf:
            lines.append("")
            lines.append(_render_command(leaf[0]))
        return "\n".join(lines)

    def receipt(self, request_id: str) -> OperationResult | None:
        saved = self._receipts.get(request_id)
        return None if saved is None else saved[1]

    async def invoke(
        self, argv: list[str], *, actor: ActorKind,
        session_id: str | None = None, request_id: str | None = None,
    ) -> OperationResult:
        if not request_id:
            return await self._invoke(argv, actor=actor, session_id=session_id, request_id=None)
        fingerprint: _Fingerprint = (actor, session_id, tuple(argv))
        # 1. 已完成：同一调用重放回执；同 ID 换了调用就是冲突。
        saved = self._receipts.get(request_id)
        if saved is not None:
            return saved[1] if saved[0] == fingerprint else _ID_CONFLICT
        # 2. 进行中：同一调用等同一个结果，不重复执行副作用。
        running = self._inflight.get(request_id)
        if running is not None:
            return await asyncio.shield(running[1]) if running[0] == fingerprint else _ID_CONFLICT
        # 3. 首次：执行并记下回执。
        future: asyncio.Future[OperationResult] = asyncio.get_running_loop().create_future()
        self._inflight[request_id] = (fingerprint, future)
        try:
            result = await self._invoke(argv, actor=actor, session_id=session_id, request_id=request_id)
            self._receipts[request_id] = (fingerprint, result)
            future.set_result(result)
            return result
        except BaseException as err:
            future.set_exception(err)
            _ = future.exception()
            raise
        finally:
            _ = self._inflight.pop(request_id, None)

    async def _invoke(
        self, argv: list[str], *, actor: ActorKind, session_id: str | None, request_id: str | None,
    ) -> OperationResult:
        if not argv or argv[0] in ("help", "--help", "-h"):
            return OperationResult(True, self.render_help(tuple(argv[1:]), actor=actor))
        if argv[0] == "describe":
            data = self.describe(tuple(argv[1:]), actor=actor)
            return OperationResult(True, json.dumps(data, ensure_ascii=False, indent=2), data=data)
        if argv[0] == "receipt" and len(argv) == 2:
            # 只有原调用者（同身份、同会话）能取回执。
            saved = self._receipts.get(argv[1])
            if saved is None or saved[0][:2] != (actor, session_id):
                return OperationResult(False, f"未找到回执: {argv[1]}", error_code="not_found")
            return saved[1]

        split = next((i for i, tok in enumerate(argv) if tok.startswith("--")), len(argv))
        path, flag_tokens = tuple(argv[:split]), argv[split:]
        if "--help" in flag_tokens:
            return OperationResult(True, self.render_help(path, actor=actor))
        entry = await self._resolve_active_op(path)
        if entry is None:
            return OperationResult(False, f"未知命令: {' '.join(path)}", error_code="unknown_operation")
        op_id, spec = entry.spec.operation_id, entry.spec
        if not self._visible(spec, actor):
            return OperationResult(False, f"命令仅限用户操作: {' '.join(path)}", error_code="forbidden")

        try:
            raw_flags = _parse_flags(flag_tokens)
            exts = self._extensions_for(spec)
            ext_map = {ext.spec.namespace: ext for ext in exts}
            main_opts = {o.name: o for o in spec.options}
            args: dict[str, object] = {}
            ext_args: dict[str, dict[str, object]] = {ns: {} for ns in ext_map}
            for key, raw_val in raw_flags.items():
                if "." in key:
                    ns, opt_name = key.split(".", 1)
                    if ns not in ext_map:
                        raise ValueError(f"未知扩展命名空间: --{key}")
                    ext_opts = {o.name: o for o in ext_map[ns].spec.options}
                    if opt_name not in ext_opts:
                        raise ValueError(f"扩展 {ns} 不支持选项: --{key}")
                    ext_args[ns][opt_name] = _coerce_value(ext_opts[opt_name], raw_val)
                else:
                    if key not in main_opts:
                        raise ValueError(f"未知选项: --{key}")
                    args[key] = _coerce_value(main_opts[key], raw_val)
            for opt in spec.options:
                if opt.name not in args:
                    if opt.required:
                        raise ValueError(f"缺少必填选项: --{opt.name}")
                    if opt.default is not None:
                        args[opt.name] = opt.default
            for ns, ext in ext_map.items():
                for opt in ext.spec.options:
                    if opt.name not in ext_args[ns]:
                        if opt.required:
                            raise ValueError(f"缺少必填扩展选项: --{ns}.{opt.name}")
                        if opt.default is not None:
                            ext_args[ns][opt.name] = opt.default
        except ValueError as err:
            return OperationResult(False, str(err), error_code="invalid_arguments")

        active = tuple((ext, ext_args[ext.spec.namespace]) for ext in exts if ext_args.get(ext.spec.namespace))

        # 主操作确定目标后，仅收集带值扩展的联合写入，由主 owner 一次提交。
        async def stage(target: Mapping[str, object]) -> tuple[OwnerWrite, ...]:
            writes: list[OwnerWrite] = []
            for ext, vals in active:
                if ext.spec.stage is not None:
                    async with ext.context.runtime_scope():
                        write = await ext.spec.stage(req, vals, target)
                    if write is not None:
                        writes.append(write)
            return tuple(writes)

        req = OperationRequest(
            operation_id=spec.operation_id, actor=actor, session_id=session_id,
            request_id=request_id, args=args,
            extensions={ext.spec.namespace: vals for ext, vals in active}, stage=stage,
        )
        for ext, vals in active:
            if ext.spec.validate is None:
                continue
            try:
                async with ext.context.runtime_scope():
                    await ext.spec.validate(req, vals)
            except Exception as err:
                return OperationResult(False, f"扩展 {ext.spec.namespace} 校验失败: {err}", error_code="validation_failed")
        try:
            # 处理函数在注册者自己的作用域里运行：它的能力借用与 owner 身份不经总线转手。
            for attempt in range(2):
                try:
                    async with entry.context.runtime_scope():
                        result = await entry.spec.handler(req)
                    break
                except CompositionError as err:
                    if attempt == 0 and err.code in {"OWNER_UNAVAILABLE", "STALE_ACTIVATION"}:
                        resolved = await self._resolve_active_op(path)
                        if resolved is not None and resolved is not entry:
                            entry = resolved
                            continue
                    raise
        except (ValueError, LookupError, PermissionError) as err:
            return OperationResult(False, str(err) or type(err).__name__, error_code="rejected")
        except Exception as err:
            # 能力不可用等意外失败如实回给调用方，不让一次 self 调用拖垮工具循环。
            logger.exception("operation %s 执行失败", op_id)
            return OperationResult(False, f"{type(err).__name__}: {err}", error_code="failed")
        if not result.ok:
            return result
        ext_outputs: dict[str, object] = {}
        for ext, vals in active:
            if ext.spec.apply is not None:
                async with ext.context.runtime_scope():
                    applied = await ext.spec.apply(req, result, vals)
                if applied is not None:
                    ext_outputs[ext.spec.namespace] = applied
        final = (
            OperationResult(True, result.summary, data={**dict(result.data), "extensions": ext_outputs}, parts=result.parts)
            if ext_outputs else result
        )
        return final


# 一个下层条目：正好是一条命令时给说明与必填参数；下面还有命令时列出下一层名字。
def _render_child(path: tuple[str, ...], items: list[dict[str, object]]) -> str:
    label = " ".join(path)
    exact = [item for item in items if tuple(cast(list[str], item["path"])) == path]
    if exact and len(items) == 1:
        required = [cast(str, opt["flag"]) for opt in cast(list[dict[str, object]], exact[0]["options"]) if opt.get("required")]
        return f"  {label}{' ' + ' '.join(f'{flag} …' for flag in required) if required else ''} — {exact[0]['summary']}"
    names = sorted({cast(list[str], item["path"])[len(path)] for item in items if len(cast(list[str], item["path"])) > len(path)})
    shown = "、".join(names[:8]) + (f" 等 {len(names)} 项" if len(names) > 8 else "")
    return f"  {label} … — {len(items)} 个命令：{shown}"


# 一条命令的完整用法：说明、主参数与扩展参数。
def _render_command(item: dict[str, object]) -> str:
    lines = [f"{' '.join(cast(list[str], item['path']))} — {item['summary']}"]
    all_opts = list(cast(list[dict[str, object]], item["options"]))
    for ext in cast(list[dict[str, object]], item["extensions"]):
        all_opts.extend(cast(list[dict[str, object]], ext["options"]))
    for opt in all_opts:
        tag = " [set-once]" if opt["set_once"] else ""
        need = " [必填]" if opt.get("required") else ""
        lines.append(f"  {opt['flag']} ({opt['type']}){need}{tag}: {opt['description']}")
    if not all_opts:
        lines.append("  （无参数）")
    return "\n".join(lines)
