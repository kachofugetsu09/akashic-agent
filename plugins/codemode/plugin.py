from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from concurrent.futures import Future
from contextlib import asynccontextmanager
import json
import threading
from pathlib import Path
from time import monotonic
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from quickjs_rs import Runtime
from quickjs_rs import errors as qjs_errors
from quickjs_rs.threading import ThreadWorker

from agent.plugin_composition import Context
from plugins.ledger.contract import ContentPart, json_value
from plugins.tools.contract import (
    TOOLS,
    BoundTool,
    CallSource,
    NestedToolScope,
    Result,
    current_nested_tool_scope,
)

api_version = 3
name = "codemode"
version = "1.1.0"
desc = "在隔离 JS 沙箱中一次编写并执行组合多个已获授工具的脚本（pi Code Mode）"
inject = (TOOLS,)

# JS 跑在 QuickJS 里（quickjs-rs：编译成 WebAssembly 由 wasmtime 执行），不需要 Node；
# 每次调用一个全新的运行时，放在专用线程上执行，死循环只会被 CPU 期限打断，不会卡住 Core 的事件循环。
_PRELUDE = Path(__file__).resolve().with_name("prelude.js").read_text(encoding="utf-8")
_MAX_OUTPUT_CHARS = 40_000
_MEMORY_LIMIT = 64 * 1024 * 1024
_retiring: set[asyncio.Task[None]] = set()


class CodemodeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: str = Field(
        min_length=1,
        max_length=65_536,
        description=(
            "在隔离 JS 沙箱中执行的 async 函数体代码。"
            "支持 `await tools.<tool_name>(args)`（返回 `{ ok, outcome, text, artifacts }`）、"
            "`tools.list()`、`tools.describe(name)`、`sleep(ms)`、`console.log(...)`、`collectArtifact(id)` 与 `return`。"
        ),
    )
    timeout_ms: int = Field(
        default=60_000,
        ge=1_000,
        le=300_000,
        description="整段脚本的硬超时时间（毫秒），默认 60000，上限 300000。",
    )
    max_calls: int = Field(
        default=40,
        ge=1,
        le=100,
        description="本次脚本最多允许发起的嵌套工具调用次数，默认 40。",
    )


def _summarize_nested_result(result: Result) -> dict[str, object]:
    text_parts: list[str] = []
    artifacts: list[str] = []
    for part in result.parts:
        if part.kind == "text":
            text_parts.append(str(part.value))
        elif part.kind == "artifact_ref":
            artifacts.append(str(part.value))
    return {
        "ok": result.outcome == "success",
        "outcome": result.outcome,
        "text": "\n".join(text_parts),
        "artifacts": artifacts,
    }


def _truncate_text(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    return f"{text[:head]}\n\n... [已截断 {len(text) - head - tail} 字符] ...\n\n{text[-tail:]}"


# 嵌套工具调用的桥：JS 线程只投递请求，主循环里的分发任务按当前会话上下文执行 scope.call。
# 结束（脚本返回、超时、被取消）时 abort：还在等的工具调用与 sleep 立刻以错误返回，之后的调用直接失败。
# 不去取消 JS 本身——quickjs-rs 取消时会清掉 CPU 期限再跑 finally；让脚本带着期限自己跑完，死循环照样会被打断。
class _HostBridge:
    def __init__(self, scope: NestedToolScope, max_calls: int, loop: asyncio.AbstractEventLoop) -> None:
        self._scope = scope
        self._max_calls = max_calls
        self._loop = loop
        self._requests: asyncio.Queue[tuple[str, str, Future[str]]] = asyncio.Queue()
        self._tasks: set[asyncio.Task[None]] = set()
        self._replies: set[Future[str]] = set()
        self._lock = threading.Lock()
        self.aborted = ""
        # 顶层脚本出结果时由 __done 填上最终一帧，调用方以它为准，不等后台剩下的 JS 回调。
        self.finished: asyncio.Future[str] = loop.create_future()
        self.calls = 0
        self.allowed_artifacts: set[str] = set()

    # 在 JS 线程上执行：计数，把请求交给主循环，等它回结果。
    # quickjs-rs 会把宿主抛出的异常一律抹成“Host function failed”，所以失败以 {"__hostError": 原因} 返回，由 prelude.js 在 JS 里抛出。
    async def call_from_js(self, tool_name: str, raw_args: str) -> str:
        with self._lock:
            if self.aborted:
                return _host_error(self.aborted)
            if self.calls >= self._max_calls:
                return _host_error(f"Exceeded max_calls limit ({self._max_calls})")
            self.calls += 1
            reply: Future[str] = Future()
            self._replies.add(reply)
            # 入队和 abort 在同一把锁下：abort 之后不会再有新请求进队列。
            _ = self._loop.call_soon_threadsafe(self._requests.put_nowait, (tool_name, raw_args, reply))
        try:
            return await asyncio.wrap_future(reply)
        finally:
            with self._lock:
                self._replies.discard(reply)

    # 在 JS 线程上执行：分段睡，结束时最多再等 50ms 就返回。
    async def sleep(self, ms: float) -> None:
        end = monotonic() + max(0.0, float(ms)) / 1000.0
        while not self.aborted and (left := end - monotonic()) > 0:
            await asyncio.sleep(min(left, 0.05))

    # 回包的唯一出口：多个线程可能同时想完成同一个 reply，在锁里判断加设置。
    def _complete(self, reply: Future[str], value: str) -> None:
        with self._lock:
            if not reply.done():
                reply.set_result(value)

    # 在 JS 线程上执行：顶层脚本出结果，交出最终一帧并结束桥。
    def done(self, frame: str) -> None:
        self.abort("脚本已结束")
        _ = self._loop.call_soon_threadsafe(lambda: None if self.finished.done() else self.finished.set_result(frame))

    # 任意线程可调：此后的调用直接失败，在等的调用立刻收到错误，主循环上的分发任务取消。
    def abort(self, reason: str) -> None:
        with self._lock:
            if self.aborted:
                return
            self.aborted = reason
            for reply in self._replies:
                if not reply.done():
                    reply.set_result(_host_error(reason))
        _ = self._loop.call_soon_threadsafe(self._cancel_tasks)

    def _cancel_tasks(self) -> None:
        for task in list(self._tasks):
            _ = task.cancel()

    # 在主循环上执行：逐个取请求，并发执行，直到被取消。
    async def serve(self) -> None:
        while True:
            tool_name, raw_args, reply = await self._requests.get()
            task = asyncio.create_task(self._dispatch(tool_name, raw_args, reply))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _dispatch(self, tool_name: str, raw_args: str, reply: Future[str]) -> None:
        if self.aborted or reply.done():
            return
        try:
            parsed = cast(object, json.loads(raw_args))
            tool_args = cast(Mapping[str, object], parsed) if isinstance(parsed, Mapping) else {}
            summary = _summarize_nested_result(await self._scope.call(tool_name, tool_args))
            self.allowed_artifacts.update(cast(list[str], summary["artifacts"]))
            outcome = json.dumps(summary, ensure_ascii=False)
        except asyncio.CancelledError:
            self._complete(reply, _host_error(self.aborted or "cancelled"))
            raise
        except Exception as exc:
            outcome = _host_error(str(exc) or type(exc).__name__)
        self._complete(reply, outcome)


def _host_error(reason: str) -> str:
    return json.dumps({"__hostError": reason}, ensure_ascii=False)


# 在 JS 线程上执行：建运行时、注入预置脚本、跑用户代码；脚本里的异常由预置的 __finish 收成一帧。
async def _evaluate(code: str, tools_meta: str, bridge: _HostBridge, timeout_s: float) -> dict[str, object]:
    with Runtime(memory_limit=_MEMORY_LIMIT) as runtime, runtime.new_context(timeout=timeout_s) as ctx:
        _ = ctx.register("__toolsMeta", lambda: tools_meta, is_async=False)
        _ = ctx.register("__call", bridge.call_from_js, is_async=True)
        _ = ctx.register("__sleep", bridge.sleep, is_async=True)
        # 顶层脚本一出结果就结束桥：没被 await 的工具调用与 sleep 不再拖住返回（与旧 runner 一致）。
        _ = ctx.register("__done", bridge.done, is_async=False)
        # 末尾补 void 0：预置脚本最后一句是赋函数，求值结果不能带回 Python。
        _ = ctx.eval(_PRELUDE + "\nvoid 0;", filename="codemode-prelude.js")
        wrapped = (
            "await (async () => { try { return __finish(true, await (async () => {\n"
            f"{code}"
            "\n})()); } catch (error) { return __finish(false, error); } })()"
        )
        try:
            raw = await ctx.eval_async(wrapped, filename="codemode-script.js", timeout=timeout_s)
        except qjs_errors.JSError as error:
            # 语法错误在进入 try 之前就抛出，这里补成同样的一帧。
            return {"ok": False, "error": str(error), "logs": [], "collectedArtifacts": []}
    return cast(dict[str, object], json.loads(str(raw)))


# JS 可能还在跑（finally 之类，CPU 期限仍有效），放到后台等它结束再关线程，不让调用方等。
def _retire(worker: ThreadWorker, job: asyncio.Future[dict[str, object]], server: asyncio.Task[None]) -> None:
    # 等 job 时用 shield：关闭流程取消这个收尾任务时，取消不能传给 quickjs-rs（它会清掉 CPU 期限再跑 finally），
    # JS 带着期限自己结束；被取消就不再等 worker 关闭，线程随 JS 结束后空闲。
    async def finish() -> None:
        try:
            _ = await asyncio.shield(asyncio.gather(job, return_exceptions=True))
        except asyncio.CancelledError:
            return
        finally:
            _ = server.cancel()
        await worker.aclose()
    task = asyncio.create_task(finish())
    _retiring.add(task)
    task.add_done_callback(_retiring.discard)


def _error(text: str) -> Result:
    return Result("error", (ContentPart("text", text),))


async def _run_js_sandbox(scope: NestedToolScope, args: CodemodeInput) -> Result:
    # 1. 准备工具清单与桥，桥的分发任务在当前上下文里创建，嵌套调用沿用本会话的作用域。
    tools_meta = json.dumps([
        {
            "name": ref.name,
            "owner": ref.owner,
            "description": str(ref.description.get("description") or ""),
            "parameters": json_value(ref.description.get("parameters") or {}),
        }
        for ref in sorted(scope.tools.values(), key=lambda item: item.name)
    ], ensure_ascii=False)
    bridge = _HostBridge(scope, args.max_calls, asyncio.get_running_loop())
    server = asyncio.create_task(bridge.serve())
    worker = ThreadWorker(name="codemode")
    timeout_s = args.timeout_ms / 1000.0
    started = monotonic()
    # 2. 墙钟期限管住“等工具”的时间，运行时自己的期限管住 JS 占用 CPU 的时间。
    job = worker.run_async(_evaluate(args.code, tools_meta, bridge, timeout_s))
    try:
        async with asyncio.timeout(timeout_s):
            _ = await asyncio.wait({job, bridge.finished}, return_when=asyncio.FIRST_COMPLETED)
        frame = cast(dict[str, object], json.loads(bridge.finished.result())) if bridge.finished.done() else job.result()
    except (TimeoutError, qjs_errors.InterruptError):
        return _error(f"codemode 脚本执行超时 ({args.timeout_ms}ms)")
    except qjs_errors.MemoryLimitError:
        return _error(f"codemode 脚本超出内存上限 ({_MEMORY_LIMIT // (1024 * 1024)}MB)")
    except qjs_errors.QuickJSError as error:
        return _error(f"codemode 执行失败 ({int((monotonic() - started) * 1000)}ms): {error}")
    finally:
        bridge.abort(f"codemode 脚本执行超时 ({args.timeout_ms}ms)")
        _retire(worker, job, server)
    # 3. 按原有格式汇报：调用次数、耗时、日志、返回值与错误；产物只收本次调用真正返回过的。
    return _render(frame, bridge, int((monotonic() - started) * 1000))


def _render(frame: Mapping[str, object], bridge: _HostBridge, elapsed_ms: int) -> Result:
    ok = bool(frame.get("ok"))
    logs = cast(list[object], frame.get("logs") or [])
    ret_val = frame.get("result")
    error_msg = frame.get("error")
    collected = [
        aid for aid in cast(list[object], frame.get("collectedArtifacts") or [])
        if isinstance(aid, str) and aid in bridge.allowed_artifacts
    ]
    sections = [f"codemode {'ok' if ok else 'error'} | calls={bridge.calls} | elapsed={elapsed_ms}ms"]
    if logs:
        sections.append("Logs:\n" + "\n".join(str(x) for x in logs))
    if ret_val is not None:
        sections.append("Return:\n" + json.dumps(ret_val, ensure_ascii=False, indent=2))
    if not ok and error_msg:
        sections.append(f"Error:\n{error_msg}")
    parts: list[ContentPart] = [ContentPart("text", _truncate_text("\n\n".join(sections)))]
    parts.extend(ContentPart("artifact_ref", aid) for aid in collected)
    return Result("success" if ok else "error", tuple(parts))


class CodemodeTool:
    idempotent = False

    async def prepare(
        self, arguments: Mapping[str, object], source: CallSource | None = None
    ) -> Mapping[str, object] | str:
        _ = source
        try:
            return CodemodeInput.model_validate(json_value(arguments)).model_dump(mode="json")
        except ValidationError as error:
            return str(error)

    async def invoke(self, key: str, arguments: Mapping[str, object]) -> Result:
        _ = key
        scope = current_nested_tool_scope()
        if scope is None:
            return Result("error", (ContentPart("text", "codemode 只能由当前会话工具菜单内调用"),))
        parsed = CodemodeInput.model_validate(json_value(arguments))
        return await _run_js_sandbox(scope, parsed)

    async def query(self, key: str) -> Result | None:
        _ = key
        return None


async def apply(ctx: Context) -> None:
    catalog = ctx.require(TOOLS)
    _ = await catalog.declare_group(ctx, always_on=True, description=desc)

    @asynccontextmanager
    async def open_tool(_state: Mapping[str, object]) -> AsyncIterator[BoundTool]:
        yield CodemodeTool()

    _ = await catalog.register(
        ctx,
        name="codemode",
        description=(
            "在隔离 JS 沙箱中一次编写并执行组合多个已获授工具的脚本，减少多轮模型往返。"
            "脚本内支持 `await tools.<tool_name>(args)`（返回 `{ ok, outcome, text, artifacts }`）、"
            "`tools.list()`、`tools.describe(name)`、`sleep(ms)`、`console.log(...)`、`collectArtifact(id)` 与 `return`。"
            "适合多步手机操控（解析 UI 树 `snapshot_ref`/`node_id` 连续操作）、批量查询或数据整理。"
        ),
        parameters=CodemodeInput.model_json_schema(),
        open=open_tool,
        idempotent=False,
        parallel=False,
        icon="code-2",
    )
