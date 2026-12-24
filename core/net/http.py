from __future__ import annotations

import asyncio
import random
import logging
import math
import os
import ssl
from functools import lru_cache
import re
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from collections.abc import AsyncIterator, Callable, Coroutine, Generator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import coroutine
from typing import Any, Literal
from urllib.parse import urljoin

import certifi
import httpx


logger = logging.getLogger(__name__)


def redact_http_urls(text: str) -> str:
    """Remove URL credentials, queries and fragments from diagnostic text."""
    def clean_url(match: re.Match[str]) -> str:
        try:
            url = httpx.URL(match.group())
        except httpx.InvalidURL:
            return "[URL]"
        return str(url.copy_with(username="", password="", query=None, fragment=None))

    return re.sub(r"https?://[^\s<>\"']+", clean_url, text, flags=re.IGNORECASE)


def http_error_detail(error: Exception, *, secrets: tuple[str, ...] = ()) -> str:
    """Describe the real HTTP failure chain without URL credentials or supplied secrets."""
    # 1. Keep nested transport and OS errors, including empty wrapper messages.
    details: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = redact_http_urls(str(current))
        details.append(f"{type(current).__name__}: {message}" if message else type(current).__name__)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    # 2. Some providers include a key outside the URL in their error text.
    detail = " <- ".join(details)
    for secret in secrets:
        if secret:
            detail = detail.replace(secret, "[redacted]")
    return detail


def retry_after_time(value: str | None) -> float | None:
    """在收到响应时把秒数或 HTTP 日期转换成固定的下一次允许时间。"""
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
        except (ValueError, TypeError, OverflowError):
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(time.time(), date.timestamp())
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return time.time() + seconds


@lru_cache(maxsize=1)
def _bundle_context(bundle: str, stamp: tuple[int, ...]) -> ssl.SSLContext:
    return httpx.create_ssl_context(trust_env=False)


def default_ssl_context(*, trust_env: bool = True) -> ssl.SSLContext:
    """Share the default CA bundle for HTTP/1.1 clients. Callers must not customize it."""
    # Explicit CA locations and key logs can change between clients, even at the same path.
    if os.environ.get("SSLKEYLOGFILE") or (
        trust_env and (os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"))
    ):
        return httpx.create_ssl_context(trust_env=trust_env)
    bundle = certifi.where()
    info = os.stat(bundle)
    return _bundle_context(bundle, (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns))


class HttpClient:
    """首个请求才建客户端；持有者显式关闭，配置检查不创建网络资源。"""

    def __init__(self, create: Callable[[], httpx.AsyncClient]) -> None:
        self._create = create
        self._client: httpx.AsyncClient | None = None
        self._closed = False

    def client(self) -> httpx.AsyncClient:
        if self._closed:
            raise RuntimeError("HTTP 连接已关闭")
        if self._client is None:
            self._client = self._create()
        return self._client

    async def aclose(self) -> None:
        self._closed = True
        if self._client is not None:
            await self._client.aclose()


async def _next_line(lines: AsyncIterator[str]) -> str:
    """将 anext 返回的可等待对象统一包装为支持 send 和 throw 的协程。"""
    return await anext(lines)


@coroutine
def _resume_read(read: Coroutine[Any, Any, str], pending: Any) -> Generator[Any, Any, str]:
    """把每次挂起交给当前任务处理，包括裸 yield。"""
    try:
        while True:
            try:
                value = yield pending
            except GeneratorExit:
                read.close()
                raise
            except BaseException as error:
                # 把取消和 Future 异常传回原等待点。
                pending = read.throw(error)
            else:
                pending = read.send(value)
    except StopIteration as done:
        return done.value


class StreamProgress:
    """只累计等待上游的时间，由协议消费者确认有效进展。"""

    def __init__(self, timeout: float) -> None:
        self._timeout = timeout
        self._remaining = timeout

    def advance(self) -> None:
        self._remaining = self._timeout

    async def read(self, lines: AsyncIterator[str]) -> AsyncIterator[str]:
        """心跳不续期，解析和下游回调不消耗上游等待预算。"""
        loop = asyncio.get_running_loop()
        while True:
            if self._remaining <= 0:
                raise TimeoutError("stream progress timeout")
            started = loop.time()
            try:
                # 1. 缓冲行和同步结束无需定时器。
                read = _next_line(lines)
                try:
                    pending = read.send(None)
                except StopIteration as done:
                    line = done.value
                else:
                    # 2. 期限从读取开始计算，在交给消费者之前结束。
                    async with asyncio.timeout_at(started + self._remaining):
                        line = await _resume_read(read, pending)
            except StopAsyncIteration:
                return
            self._remaining -= loop.time() - started
            # 同一轮事件循环中，就绪任务可能先于已到期的定时器执行。
            if self._remaining <= 0:
                raise TimeoutError("stream progress timeout")
            yield line


async def finish_response(lines: AsyncIterator[str]) -> None:
    """协议已确认成功后收尾 HTTP 正文；异常尾流最多占用 10 ms。"""
    try:
        async with asyncio.timeout(0.01):
            async for _ in lines:
                pass
    except (TimeoutError, httpx.HTTPError) as error:
        # 结果已经完整；放弃连接复用，stream 退出时关闭该连接。
        logger.debug("响应已完成，尾流未结束，关闭连接: %s", type(error).__name__)


HttpProfile = Literal["external_default", "local_service"]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    retry_statuses: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
    base_delay_s: float = 0.3
    max_delay_s: float = 1.5
    jitter_ratio: float = 0.2


@dataclass(frozen=True)
class RequestBudget:
    total_timeout_s: float


@dataclass
class HttpRequester:
    client: httpx.AsyncClient
    retry_policy: RetryPolicy
    default_timeout_s: float
    default_budget: RequestBudget
    sleep: Any = asyncio.sleep

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        content: bytes | str | None = None,
        json: Any = None,
        follow_redirects: bool = False,
        timeout_s: float | None = None,
        budget: RequestBudget | None = None,
    ) -> httpx.Response:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (
            budget.total_timeout_s
            if budget is not None
            else self.default_budget.total_timeout_s
        )
        attempts = max(1, self.retry_policy.max_attempts)
        last_error: Exception | None = None
        response: httpx.Response | None = None
        method = method.upper()

        for attempt in range(1, attempts + 1):
            remaining = max(0.0, deadline - loop.time())
            if remaining <= 0:
                break
            try:
                response = await self.client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    content=content,
                    json=json,
                    follow_redirects=follow_redirects,
                    timeout=min(timeout_s or self.default_timeout_s, remaining),
                )
                if not self._should_retry_response(response, attempt, attempts):
                    return response
                _ = await response.aread()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt >= attempts:
                    raise

            sleep_s = min(
                self._backoff_seconds(attempt), max(0.0, deadline - loop.time())
            )
            if sleep_s <= 0:
                continue
            await self.sleep(sleep_s)

        if last_error is not None:
            raise last_error
        if response is None:
            raise httpx.TimeoutException("request budget exhausted")
        return response

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return await self.request("POST", url, **kwargs)

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        content: bytes | str | None = None,
        json: Any = None,
        timeout_s: float | None = None,
        budget: RequestBudget | None = None,
        validate_redirects: bool = False,
        max_redirects: int = 5,
    ) -> AsyncIterator[httpx.Response]:
        """逐跳请求并以流式 response 暴露 body，调用方负责消费有界内容。"""

        loop = asyncio.get_running_loop()
        deadline = loop.time() + (
            budget.total_timeout_s
            if budget is not None
            else self.default_budget.total_timeout_s
        )
        attempts = max(1, self.retry_policy.max_attempts)
        current_url = url
        redirects = 0
        method = method.upper()
        attempt = 1
        while True:
            remaining = max(0.0, deadline - loop.time())
            if remaining <= 0:
                raise httpx.TimeoutException("request budget exhausted")
            try:
                async with self.client.stream(
                    method,
                    current_url,
                    headers=headers,
                    params=params,
                    content=content,
                    json=json,
                    follow_redirects=False,
                    timeout=min(timeout_s or self.default_timeout_s, remaining),
                ) as response:
                    if (
                        response.status_code in self.retry_policy.retry_statuses
                        and attempt < attempts
                    ):
                        attempt += 1
                    elif (
                        validate_redirects
                        and 300 <= response.status_code < 400
                        and response.headers.get("location")
                    ):
                        if redirects >= max(0, max_redirects):
                            raise httpx.TooManyRedirects(
                                f"redirect hop limit exceeded: {max_redirects}"
                            )
                        location = response.headers["location"]
                        current_url = urljoin(current_url, location)
                        redirects += 1
                        continue
                    else:
                        yield response
                        return
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt >= attempts:
                    raise
                attempt += 1

            sleep_s = min(
                self._backoff_seconds(attempt), max(0.0, deadline - loop.time())
            )
            if sleep_s > 0:
                await self.sleep(sleep_s)

        raise httpx.TimeoutException("request budget exhausted")

    def _should_retry_response(
        self,
        response: httpx.Response,
        attempt: int,
        attempts: int,
    ) -> bool:
        return (
            attempt < attempts
            and response.status_code in self.retry_policy.retry_statuses
        )

    def _backoff_seconds(self, attempt: int) -> float:
        delay = min(
            self.retry_policy.max_delay_s,
            self.retry_policy.base_delay_s * (2 ** max(0, attempt - 1)),
        )
        jitter = delay * self.retry_policy.jitter_ratio
        return max(0.0, delay + random.uniform(-jitter, jitter))


@dataclass
class SharedHttpResources:
    external_default: HttpRequester = field(init=False)
    local_service: HttpRequester = field(init=False)
    _clients: list[httpx.AsyncClient] = field(
        init=False,
        default_factory=list[httpx.AsyncClient],
    )
    _closed: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        # 两个客户端的 TLS 信任配置相同，共用一次 CA 加载。
        ssl_context = default_ssl_context()
        external_client = httpx.AsyncClient(
            verify=ssl_context,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        local_client = httpx.AsyncClient(
            verify=ssl_context,
            trust_env=False,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        )
        self._clients = [external_client, local_client]
        self.external_default = HttpRequester(
            client=external_client,
            retry_policy=RetryPolicy(max_attempts=3),
            default_timeout_s=30.0,
            default_budget=RequestBudget(total_timeout_s=45.0),
        )
        self.local_service = HttpRequester(
            client=local_client,
            retry_policy=RetryPolicy(
                max_attempts=2, base_delay_s=0.15, max_delay_s=0.3
            ),
            default_timeout_s=5.0,
            default_budget=RequestBudget(total_timeout_s=8.0),
        )

    async def aclose(self) -> None:
        """按逆序关闭共享客户端，并汇总所有清理失败。"""

        if self._closed:
            return

        # 1. 按既有关闭顺序关闭全部客户端
        errors: list[Exception] = []
        for client in reversed(self._clients):
            try:
                await client.aclose()
            except Exception as exc:
                errors.append(exc)

        # 2. 标记生命周期终止并暴露全部清理失败
        self._closed = True
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise ExceptionGroup("shared HTTP client cleanup failed", errors)

    @property
    def closed(self) -> bool:
        return self._closed


_default_shared_http_resources: SharedHttpResources | None = None


def configure_default_shared_http_resources(
    resources: SharedHttpResources,
) -> None:
    global _default_shared_http_resources
    _default_shared_http_resources = resources


def clear_default_shared_http_resources(
    resources: SharedHttpResources | None = None,
) -> None:
    global _default_shared_http_resources
    if resources is None or _default_shared_http_resources is resources:
        _default_shared_http_resources = None


def get_default_shared_http_resources() -> SharedHttpResources:
    resources = _default_shared_http_resources
    if resources is None:
        raise RuntimeError("shared http resources not configured")
    return resources


def get_default_http_requester(profile: HttpProfile) -> HttpRequester:
    resources = get_default_shared_http_resources()
    return getattr(resources, profile)
