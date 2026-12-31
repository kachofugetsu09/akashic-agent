"""Local retirement of one selection. No graph lease or manager slot while waiting."""
from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field

from agent.plugin_composition.context import Context, Fiber


@contextmanager
def reserve_retirement(branch: tuple[Fiber, ...]) -> Iterator[None]:
    """Close the race between the final check and asynchronous disposal."""
    with ExitStack() as stack:
        for fiber in branch:
            stack.enter_context(fiber.reserve_retirement())
        yield


@dataclass
class Handoff:
    input_ref: str
    update_id: str | None
    config_request_id: str | None
    task: asyncio.Task[None] = field(init=False)
    branch: tuple[Fiber, ...] = ()
    batch: tuple[asyncio.Future[None], ...] = ()
    rounds: int = 0
    timed_out: bool = False
    reservation: ExitStack = field(default_factory=ExitStack)
    limited: set[Context] = field(default_factory=set)
    paused: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())

    def pause(self) -> None:
        self.paused.set_result(None)
        self.paused = asyncio.get_running_loop().create_future()

    def defer(self, branch: tuple[Fiber, ...]) -> bool:
        """Snapshot permits synchronously. Recheck the actual branch on every admission."""
        self.branch = branch
        waiters: list[asyncio.Future[None]] = []
        for fiber, call, _ in Fiber.handoff_calls(branch):
            waiters.append(call.handoff_waiter())
            # Give two overlapping batches open admission. Then limit fresh writers
            # on the contended activations only. Retains and reads can still enter.
            if self.rounds >= 2 and not self.timed_out and fiber.context not in self.limited:
                self.reservation.enter_context(fiber.reserve_retirement())
                self.limited.add(fiber.context)
        self.batch = tuple(waiters)
        if not self.batch:
            return False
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
