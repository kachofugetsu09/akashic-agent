"""会话规模探测：同一工具循环在短会话与长会话上的每轮 harness 开销应当相同。

两份 workspace 都用小上下文窗口，让压缩照常发生、模型窗口大小一致；唯一差别是窗口之外的历史长度。
每轮开销取 mock 上「上一个响应写完 → 下一个请求到达」的间隔，覆盖输出解码、工具执行、结果提交与下一次请求组装。
长会话中位数 / 短会话中位数超过阈值即失败：说明某一步随会话总长线性增长。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from prepare import MOCK_PORT, Side, build_distribution, environment, install_and_configure, side_paths

_READY_TIMEOUT_S = 180.0


# 插件资源目录安装后只读；重跑前先恢复写权限再删除。
def _remove(path: Path) -> None:
    def writable(function: object, target: str, error: BaseException) -> None:
        for parent in (Path(target).parent, Path(target)):
            if parent.exists():
                parent.chmod(parent.stat().st_mode | 0o700)
        shutil.rmtree(target) if Path(target).is_dir() else Path(target).unlink()

    if path.exists():
        shutil.rmtree(path, onexc=writable)


@dataclass
class _Mock:
    """零延迟 OpenAI 兼容 mock：带 LOOP 指令的请求按指令次数连续调用 shell，其余请求（摘要、标题）回一段正文。"""

    issued: dict[str, int] = field(default_factory=dict)
    # 指令 -> 刚发出、尚未见到结果的调用 ID；下一请求必须以它的成功结果结尾。
    pending: dict[str, str] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)
    last_finished: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    # 返回本次应发出的流式分片；同一指令的计数在服务端累加，压缩改写窗口也不会重来。
    def reply(self, body: dict[str, Any]) -> Iterator[dict[str, object]]:
        messages = cast(list[dict[str, Any]], body.get("messages") or [])
        tools = cast(list[dict[str, Any]], body.get("tools") or [])
        # 摘要可能引用 LOOP 原文。按检查点协议应答，不消费工具轮次或待确认的调用。
        if not tools and any(
            _text(m.get("content")).lstrip().startswith(("[Source messages]", "[Previous summary]"))
            for m in messages if m.get("role") == "user"
        ):
            yield {"role": "assistant", "content": "## Goal\n- Run the shell loop and verify each tick."}
            yield {"finish": "stop"}
            return
        names = [str(t["function"]["name"]) for t in tools if "function" in t]
        shell = next((name for name in names if name.endswith("shell")), None)
        loop = next((_text(m.get("content")) for m in reversed(messages)
                     if m.get("role") == "user" and "LOOP:" in _text(m.get("content"))), None)
        with self.lock:
            done = self.issued.get(loop or "", 0)
            rounds = 0 if loop is None else int(loop.split("LOOP:", 1)[1].split(":", 1)[0])
            if loop is not None and shell is not None:
                self._check_result(loop, messages)
            if loop is not None and shell is not None and done < rounds:
                self.issued[loop] = done + 1
                call_id = f"call_{uuid.uuid4().hex[:12]}"
                self.pending[loop] = call_id
                args = json.dumps({"command": "printf 'tick-%s' ok", "description": "tick"})
                yield {"role": "assistant", "tool_calls": [{"index": 0, "id": call_id,
                       "type": "function", "function": {"name": shell, "arguments": args}}]}
                yield {"finish": "tool_calls"}
                return
        yield {"role": "assistant", "content": f"summary of {done} ticks"}
        yield {"finish": "stop"}

    # 上一次调用必须真实执行成功：失败、缺失或错配的结果会让测得的开销失真，整次测量判为无效。
    def _check_result(self, loop: str, messages: list[dict[str, Any]]) -> None:
        expected = self.pending.pop(loop, None)
        if expected is None:
            return
        last = messages[-1] if messages else {}
        content = _text(last.get("content"))
        if last.get("role") != "tool" or last.get("tool_call_id") != expected or "tick-ok" not in content:
            self.failures.append(f"{expected}: {last.get('role')} {content[:200]}")

    # 只统计工具循环内的间隔：上一个响应写完到下一个请求到达。
    def arrived(self, at: float) -> None:
        with self.lock:
            if self.last_finished is not None:
                self.gaps.append(at - self.last_finished)

    def finished(self, at: float) -> None:
        with self.lock:
            self.last_finished = at

    def reset(self) -> None:
        with self.lock:
            self.gaps.clear()
            self.last_finished = None


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return ""


def _serve(mock: _Mock) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            data = json.dumps({"object": "list", "data": [{"id": "llm-mock", "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            _ = self.wfile.write(data)

        def do_POST(self) -> None:
            arrived = time.perf_counter()
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            looping = False
            for delta in mock.reply(body):
                finish = delta.pop("finish", None)
                looping = looping or "tool_calls" in delta
                row = {"id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": "llm-mock",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self._chunk(f"data: {json.dumps(row)}\n\n".encode())
            self._chunk(b"data: [DONE]\n\n")
            self._chunk(b"")
            if looping:
                mock.arrived(arrived)
                mock.finished(time.perf_counter())

        def _chunk(self, data: bytes) -> None:
            _ = self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", MOCK_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _Gateway:
    """一个 workspace 上的 gateway 进程；exec 客户端经它驱动整轮对话。"""

    def __init__(self, side: Side, workspace: Path, log: Path):
        self.side, self.workspace = side, workspace
        self.args = ["--config", str(side.state / "config.toml"), "--workspace", str(workspace)]
        self.log = log.open("ab")
        self.process = subprocess.Popen([sys.executable, str(side.root / "main.py"), "gateway", *self.args],
                                        stdout=self.log, stderr=self.log)
        started = time.perf_counter()
        while not (workspace / "akashic.sock").exists():
            if self.process.poll() is not None or time.perf_counter() - started > _READY_TIMEOUT_S:
                raise RuntimeError(f"gateway 未就绪，见 {log}")
            time.sleep(0.05)

    # 跑一整轮 LOOP；返回会话 ID，供后续在同一会话上继续。
    def loop(self, rounds: int, session: str | None) -> str:
        prompt = f"LOOP:{rounds}:{uuid.uuid4().hex}"
        target = ["--new"] if session is None else ["--session", session]
        result = subprocess.run([sys.executable, str(self.side.root / "main.py"), "exec", *target, "--final-only",
                                 *self.args, prompt], capture_output=True, text=True)
        if result.returncode != 0 or f"summary of {rounds} ticks" not in result.stdout:
            raise RuntimeError(f"exec 失败: {result.returncode}\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
        if session is not None:
            return session
        for line in (result.stdout + result.stderr).splitlines():
            if '"message.submitting"' in line:
                return str(json.loads(line)["session_id"])
        raise RuntimeError("exec 输出里没有会话 ID")

    # gateway 进程（含已回收子进程）累计 CPU 秒：延迟会被并行与等待掩盖，CPU 直接反映每轮做了多少功。
    def cpu_seconds(self) -> float:
        fields = Path(f"/proc/{self.process.pid}/stat").read_text().rsplit(")", 1)[1].split()
        return sum(int(value) for value in fields[11:15]) / os.sysconf("SC_CLK_TCK")

    def close(self) -> None:
        self.process.send_signal(signal.SIGTERM)
        _ = self.process.wait(timeout=60)
        self.log.close()


@dataclass(frozen=True)
class _Size:
    name: str
    seed_rounds: int


# 先灌出指定长度的会话，再在同一会话上测一段工具循环；返回每轮间隔（毫秒）与 gateway 每轮 CPU（毫秒）。
def _measure(side: Side, mock: _Mock, work: Path, size: _Size, rounds: int, warmup: int) -> tuple[list[float], float]:
    workspace = work / size.name
    _remove(workspace)
    _ = shutil.copytree(side.template, workspace)
    gateway = _Gateway(side, workspace, work / f"{size.name}-gateway.log")
    try:
        session = gateway.loop(size.seed_rounds, None)
        _ = gateway.loop(warmup, session)
        mock.reset()
        cpu = gateway.cpu_seconds()
        _ = gateway.loop(rounds, session)
        cpu = gateway.cpu_seconds() - cpu
        if mock.failures:
            raise RuntimeError(f"{size.name} 有 {len(mock.failures)} 次工具调用没有成功结果：\n" + "\n".join(mock.failures[:5]))
        return [gap * 1000 for gap in mock.gaps], cpu * 1000 / rounds
    finally:
        gateway.close()


def _head(root: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def _summary(name: str, measured: tuple[list[float], float]) -> dict[str, float | str | int]:
    ordered = sorted(measured[0])
    return {"name": name, "rounds": len(ordered), "p50_ms": statistics.median(ordered),
            "p90_ms": ordered[int(len(ordered) * 0.9)], "mean_ms": statistics.fmean(ordered), "cpu_ms": measured[1]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--root", type=Path, required=True)
    _ = parser.add_argument("--work", type=Path, required=True)
    # 两档都要超过上下文窗口：只有长会话触发压缩时，摊销 CPU 之比量到的是有无压缩而不是长度。
    _ = parser.add_argument("--small", type=int, default=800, help="短会话预灌工具轮数")
    _ = parser.add_argument("--large", type=int, default=4000, help="长会话预灌工具轮数")
    _ = parser.add_argument("--rounds", type=int, default=120)
    _ = parser.add_argument("--warmup", type=int, default=20)
    _ = parser.add_argument("--context-window", type=int, default=64_000)
    _ = parser.add_argument("--max-ratio", type=float, default=1.3)
    _ = parser.add_argument("--max-cpu-ratio", type=float, default=1.3)
    _ = parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    # 1. 构建发行版并装出小窗口模板；mock 全程在线。
    work = Path(args.work).resolve()
    side = side_paths(Path(args.root), work / "side")
    mock = _Mock()
    server = _serve(mock)
    try:
        # 模板固定了插件发行版与窗口：被测提交或参数变了就不能复用，避免混合版本测量。
        stamp = json.dumps({"head": _head(side.root), "context_window": args.context_window})
        stamp_path = work / "side/template.stamp"
        if side.template.exists() and (not stamp_path.exists() or stamp_path.read_text() != stamp):
            raise SystemExit(f"{work} 里的模板来自别的提交或参数，换一个新的 --work 目录")
        if not side.template.exists():
            _remove(side.state)
            side.state.parent.mkdir(parents=True, exist_ok=True)
            build_distribution(side)
            side.state.mkdir()
            os.environ.update(environment(side))
            sys.path[:0] = [str(side.root), str(side.root / "sdk/python/src")]
            asyncio.run(install_and_configure(side, context_window=args.context_window))
            _ = stamp_path.write_text(stamp)
        os.environ.update(environment(side))

        # 2. 短会话与长会话各测一次，只有预灌长度不同。
        results = [_summary(size.name, _measure(side, mock, work, size, args.rounds, args.warmup))
                   for size in (_Size("small", args.small), _Size("large", args.large))]
    finally:
        server.shutdown()

    # 3. 中位数之比衡量规模相关性；绝对值随机器变化，只看比值。
    # 每轮 CPU 按整段摊销，包含压缩等偶发重活：延迟中位数看不到的按长度计费由它判定。
    ratio = float(results[1]["p50_ms"]) / float(results[0]["p50_ms"])
    cpu_ratio = float(results[1]["cpu_ms"]) / float(results[0]["cpu_ms"])
    passed = ratio <= args.max_ratio and cpu_ratio <= args.max_cpu_ratio
    verdict = "通过" if passed else "失败：每轮开销随会话长度增长"
    lines = ["<!-- harness-scaling -->", "### 会话规模探测", "",
             f"长会话（预灌 {args.large} 轮）与短会话（预灌 {args.small} 轮）每轮工具循环之比："
             f"延迟 p50 **{ratio:.2f}**（上限 {args.max_ratio}），gateway CPU **{cpu_ratio:.2f}**"
             f"（上限 {args.max_cpu_ratio}），{verdict}", "",
             "| 会话 | 轮数 | p50 ms | p90 ms | 均值 ms | CPU ms/轮 |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['rounds']} | {r['p50_ms']:.1f} | {r['p90_ms']:.1f} | {r['mean_ms']:.1f} | {r['cpu_ms']:.1f} |"
              for r in results]
    report = "\n".join(lines) + "\n"
    print(report)
    if args.report is not None:
        _ = Path(args.report).write_text(report)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
