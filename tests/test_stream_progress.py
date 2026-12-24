"""在可控时钟的真实事件循环中验证 HTTP 逐行读取。"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
from contextvars import Context

import httpx
import pytest

from core.net.http import StreamProgress


class ClockLoop(asyncio.SelectorEventLoop):
    offset = 0.0

    def __init__(self) -> None:
        super().__init__()
        self.timers: list[asyncio.TimerHandle] = []

    def time(self) -> float:
        return super().time() + self.offset

    def call_at(self, when: float, callback: Callable[..., object], *args: object,
                context: Context | None = None) -> asyncio.TimerHandle:
        timer = super().call_at(when, callback, *args, context=context)
        self.timers.append(timer)
        return timer


@pytest.fixture
def loop() -> Iterator[ClockLoop]:
    clock = ClockLoop()
    with asyncio.Runner(loop_factory=lambda: clock):
        yield clock


def test_buffered_http_lines_and_eof_need_no_timer(loop: ClockLoop) -> None:
    async def consume() -> None:
        response = httpx.Response(200, content=b"data: x\n\n" * 300)
        lines = StreamProgress(10).read(response.aiter_lines())
        assert [line async for line in lines] == ["data: x", ""] * 300
        assert not loop.timers

    loop.run_until_complete(consume())


@pytest.mark.parametrize("advance", [False, True])
def test_heartbeats_share_budget_but_consumer_time_is_free(loop: ClockLoop, advance: bool) -> None:
    async def upstream() -> AsyncIterator[str]:
        for line in (": pulse", ": pulse", "data"):
            await asyncio.sleep(0)
            loop.offset += 4
            yield line

    async def consume() -> None:
        progress = StreamProgress(10)
        lines = progress.read(upstream())
        for _ in range(2):
            assert await anext(lines) == ": pulse"
            assert all(timer.cancelled() for timer in loop.timers)
            loop.offset += 100
            await asyncio.sleep(0)
        if advance:
            progress.advance()
            assert await anext(lines) == "data"
            with pytest.raises(StopAsyncIteration):
                _ = await anext(lines)
        else:
            with pytest.raises(TimeoutError):
                _ = await anext(lines)

    loop.run_until_complete(consume())


@pytest.mark.parametrize("cancel", [False, True])
def test_pending_read_unwinds_on_timeout_or_external_cancel(loop: ClockLoop, cancel: bool) -> None:
    async def consume() -> None:
        waiting = loop.create_future()
        closed = asyncio.Event()

        async def upstream() -> AsyncIterator[str]:
            try:
                await waiting
                yield "unexpected"
            finally:
                closed.set()

        async def read() -> str:
            return await anext(StreamProgress(10).read(upstream()))

        task = loop.create_task(read())
        await asyncio.sleep(0)
        assert len(loop.timers) == 1
        if cancel:
            _ = task.cancel("consumer stopped")
            with pytest.raises(asyncio.CancelledError, match="consumer stopped"):
                _ = await task
            assert loop.timers[0].cancelled()
        else:
            loop.offset += 11
            with pytest.raises(TimeoutError):
                _ = await task
        assert closed.is_set() and waiting.cancelled()

    loop.run_until_complete(consume())


def test_future_failure_can_be_handled_then_suspend_again(loop: ClockLoop) -> None:
    async def upstream() -> AsyncIterator[str]:
        failed = loop.create_future()
        _ = loop.call_soon(failed.set_exception, ValueError("retry"))
        try:
            await failed
        except ValueError:
            await asyncio.sleep(0)
        result: asyncio.Future[str] = loop.create_future()
        _ = loop.call_soon(result.set_result, "ok")
        yield await result
        await asyncio.sleep(0)
        raise httpx.ReadError("disconnect")

    async def consume() -> None:
        lines = StreamProgress(10).read(upstream())
        assert await anext(lines) == "ok"
        assert len(loop.timers) == 1 and loop.timers[0].cancelled()
        with pytest.raises(httpx.ReadError, match="disconnect"):
            _ = await anext(lines)
        assert all(timer.cancelled() for timer in loop.timers)

    loop.run_until_complete(consume())


def test_empty_budget_never_pulls_upstream(loop: ClockLoop) -> None:
    async def upstream() -> AsyncIterator[str]:
        pytest.fail("read started without budget")
        yield ""

    with pytest.raises(TimeoutError):
        _ = loop.run_until_complete(anext(StreamProgress(0).read(upstream())))
