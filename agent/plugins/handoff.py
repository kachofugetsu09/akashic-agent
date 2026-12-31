"""Local retirement of one selection. No graph lease or manager slot while waiting."""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import NamedTuple, cast

from agent.plugin_composition.context import Context, Fiber


def public_id(value: str | None) -> str | None:
    return value if value and re.fullmatch(r"[a-zA-Z0-9_.:@-]{1,96}", value) else None


def _identity(value: str | None) -> str:
    return "external" if value is None else public_id(value) or "[redacted]"


class HandoffResult(NamedTuple):
    """只用原始请求 ID 匹配回执，跨边界展示独立的脱敏摘要。"""
    update_id: str | None
    summary: dict[str, object]


@contextmanager
def reserve_retirement(branch: tuple[Fiber, ...]) -> Iterator[None]:
    """Close the race between the final check and asynchronous disposal."""
    with ExitStack() as stack:
        managed = Fiber.managed_tasks(branch)
        for fiber in branch:
            stack.enter_context(fiber.reserve_retirement(managed=managed))
        yield


@dataclass
class Handoff:
    # 有制品但缺前置条件的包没有可选输入，只需等待旧代安全退出。
    input_ref: str | None
    update_id: str | None
    config_request_id: str | None
    task: asyncio.Task[None] = field(init=False)
    branch: tuple[Fiber, ...] = ()
    batch: tuple[asyncio.Future[None], ...] = ()
    rounds: int = 0
    timed_out: bool = False
    started: float = field(default_factory=time.monotonic)
    overdue: bool = False
    stage: str = "核对选择"
    outcome: str = "active"
    reservation: ExitStack = field(default_factory=ExitStack)
    limited: set[Context] = field(default_factory=set)
    paused: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    def pause(self) -> None:
        self.paused.set_result(None)
        self.paused = asyncio.get_running_loop().create_future()

    def defer(self, branch: tuple[Fiber, ...]) -> bool:
        """Snapshot permits synchronously. Recheck the actual branch on every admission."""
        self.branch = branch
        calls = tuple(Fiber.handoff_calls(branch))
        self.batch = tuple(call.handoff_waiter() for _, call, _ in calls)
        if not self.batch:
            return False
        # Give two overlapping batches open admission. Preserve continuations of
        # the admitted calls even when they enter a different contended owner.
        if self.rounds >= 2 and not self.timed_out:
            admitted = frozenset(call for _, call, _ in calls)
            for fiber, _, _ in calls:
                if fiber.context not in self.limited:
                    self.reservation.enter_context(fiber.reserve_retirement(admitted))
                    self.limited.add(fiber.context)
        self.rounds += 1
        self.pause()
        return True

    async def wait(self) -> None:
        if self.batch:
            _ = await asyncio.wait(self.batch)
            self.batch = ()

    async def join_ready(self) -> None:
        """An idle observer can join a ready continuation, never a new batch of callers."""
        if any(not waiter.done() for waiter in self.batch):
            return
        _ = await asyncio.wait((self.task, self.paused), return_when=asyncio.FIRST_COMPLETED)

    def summary(self, phase: str) -> dict[str, object]:
        return {
            "update_id": public_id(self.update_id),
            "input_ref": self.input_ref, "phase": phase, "overdue": self.overdue,
            "timed_out": self.timed_out, "elapsed_ms": int((time.monotonic() - self.started) * 1000),
        }

    def view(self, plugin_id: str, *, disabled: bool) -> dict[str, object]:
        """One pass over actual permits. Count each task once, show its oldest permit per Fiber."""
        now = time.monotonic()
        tasks: set[asyncio.Task[object]] = set()
        seen: set[tuple[int, asyncio.Task[object]]] = set()
        groups: dict[tuple[int, str, str, str], dict[str, object]] = {}
        truncated = False
        for fiber, call, task in Fiber.handoff_calls(self.branch):
            fid = fiber.fiber_id
            if (fid, task) in seen:
                continue
            tasks.add(task)
            seen.add((fid, task))
            key = (fid, _identity(call.origin), _identity(call.caller), _identity(call.kind))
            if key not in groups:
                if len(groups) >= 8:
                    truncated = True
                    continue
                groups[key] = {
                    "plugin_id": _identity(None if fiber.runtime is None else fiber.runtime.plugin_id),
                    "fiber_id": fid, "origin": key[1], "caller": key[2], "kind": key[3],
                    "held_ms": int((now - call.started) * 1000), "calls": 0,
                }
            group = groups[key]
            group["calls"] = cast(int, group["calls"]) + 1
        phase = "drain_timeout" if self.timed_out else "limiting_writes" if self.limited else "waiting_calls"
        then = "关闭旧版本" if disabled else "启用新版本"
        message = f"{plugin_id} 正在{then}"
        if groups:
            first = next(iter(groups.values()))
            message = (f"{plugin_id} 在等 {len(tasks)} 个调用结束，"
                       f"包括 {first['plugin_id']}#{first['fiber_id']} 的 {first['kind']}。"
                       f"请先结束当前调用，宿主会自动{then}")
        return {
            **self.summary(phase if tasks else "resuming"), "in_flight_calls": len(tasks),
            "blockers": list(groups.values()), "truncated": truncated, "message": message,
        }
