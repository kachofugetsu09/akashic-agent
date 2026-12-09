from __future__ import annotations

import asyncio
import logging
from collections.abc import MutableMapping
from contextlib import suppress
from typing import Any
from urllib.parse import parse_qs, urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Match

from agent.plugin_composition import CompositionError, Context, FiberState
from agent.plugin_composition.diagnostics import plugin_entrypoint
from plugins.ui.contract import UI, DashboardBinding, UiRegistry, WebUiCatalog

logger = logging.getLogger(__name__)


class LiveDashboardMiddleware:
    """Route each request through the listener and original owner Context."""

    def __init__(self, app: object, context: Context, registry: UiRegistry) -> None:
        self._app, self._context, self._registry = app, context, registry

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self._app(scope, receive, send)  # type: ignore[operator]
            return

        headers = Headers(scope=scope)
        try:
            identity = (
                _websocket_request_identity(scope)
                if scope_type == "websocket"
                else _web_request_identity(headers)
            )
        except RuntimeError as error:
            logger.warning("Web UI 请求身份解析失败: path=%s error=%s", scope.get("path"), error)
            await _reject_web_request(409, "stale_catalog", scope, receive, send)
            return

        dashboard_path = str(scope.get("path", "")).startswith("/api/dashboard/")
        if scope_type == "websocket" and identity is None:
            if dashboard_path:
                await _reject_web_request(403, "forbidden_contract", scope, receive, send)
                return
            await self._app(scope, receive, send)  # type: ignore[operator]
            return
        if (
            scope_type == "websocket"
            and identity is not None
            and not _same_origin_websocket(headers)
        ):
            await _reject_web_request(403, "forbidden_contract", scope, receive, send)
            return
        if (
            identity is None
            and dashboard_path
            and headers.get("sec-fetch-site") in {"same-origin", "same-site"}
        ):
            await _reject_web_request(403, "forbidden_contract", scope, receive, send)
            return

        ui_context, registry = self._context, self._registry
        if ui_context.fiber.state is not FiberState.ACTIVE:
            if identity is not None:
                await _reject_web_request(409, "stale_catalog", scope, receive, send)
                return
            await _reject_web_request(503, "ui_unavailable", scope, receive, send)
            return

        captured = None
        binding = None
        route = None
        ui_passthrough = False
        rejection: tuple[int, str] | None = None
        try:
            async with ui_context.runtime_scope():
                ui_context.require_runtime_identity(UI, registry)
                catalog = registry.catalog()
                if identity is not None and not _web_request_matches(ui_context.generation_id, catalog, identity):
                    rejection = (409, "stale_catalog")
                else:
                    binding = _matching_binding(registry.bindings(), scope)
                    if binding is None:
                        if identity is not None:
                            rejection = (403, "forbidden_contract")
                        else:
                            ui_passthrough = True
                    elif (binding.has_web and identity is None
                          and not (scope_type == "http" and scope.get("method") in {"GET", "HEAD"}
                                   and scope.get("path") in binding.navigation_paths)):
                        rejection = (403, "forbidden_contract")
                    elif identity is not None and binding.plugin_id != identity[2]:
                        rejection = (403, "forbidden_contract")
                    else:
                        route = next(
                            route for route in binding.routes
                            if route.matches(scope)[0] is Match.FULL
                        )
                        if scope_type == "websocket":
                            async with binding.context.runtime_scope():
                                captured = binding.context.capture_runtime_scope()
        except CompositionError as error:
            if error.code in {"OWNER_UNAVAILABLE", "STALE_ACTIVATION", "INACTIVE_SERVICE"}:
                rejection = (409, "stale_catalog")
            else:
                raise
        if rejection is not None:
            await _reject_web_request(*rejection, scope, receive, send)
            return
        if ui_passthrough:
            if scope_type == "http" and scope.get("method") in {"GET", "HEAD"}:
                await _run_read_http(ui_context, lambda tracked: self._app(scope, receive, tracked), scope, receive, send)  # type: ignore[operator,arg-type]
            else:
                async with ui_context.runtime_scope():
                    await self._app(scope, receive, send)  # type: ignore[operator]
            return
        if scope_type == "websocket":
            assert captured is not None
            assert binding is not None
            await _run_dashboard_websocket(binding, scope, receive, send, captured)
            return
        assert binding is not None
        assert route is not None
        if scope_type == "http" and scope.get("method") in {"GET", "HEAD"}:
            async def run_bound(tracked_send: Any) -> None:
                with plugin_entrypoint(
                    plugin_id=binding.plugin_id, generation_id=binding.generation_id,
                    fiber=binding.plugin_id, operation="dashboard.http", entrypoint=route.path,
                ):
                    await binding.app(scope, receive, tracked_send)

            await _run_read_http(binding.context, run_bound, scope, receive, send)
            return
        async with binding.context.runtime_scope():
            with plugin_entrypoint(
                plugin_id=binding.plugin_id,
                generation_id=binding.generation_id,
                fiber=binding.plugin_id,
                operation=f"dashboard.{scope_type}",
                entrypoint=route.path,
            ):
                await binding.app(scope, receive, send)


async def _run_read_http(
    owner_context: Context,
    run_app: Any,
    scope: dict[str, Any],
    receive: Any,
    send: Any,
) -> None:
    """运行无副作用 Dashboard GET/HEAD 请求；owner 卸载时在协议边界即时收尾。"""
    started = False
    fixed_length = False

    async def tracked_send(message: MutableMapping[str, Any]) -> None:
        nonlocal started, fixed_length
        is_start = message.get("type") == "http.response.start"
        has_len = is_start and any(
            bytes(k).lower() == b"content-length" for k, _ in message.get("headers", ())
        )
        await send(message)
        if is_start:
            started = True
            fixed_length = has_len

    read_scope = None
    try:
        async with owner_context.read_scope() as entered:
            read_scope = entered
            await run_app(tracked_send)
    except CompositionError as error:
        if not started and error.code in {"OWNER_UNAVAILABLE", "STALE_ACTIVATION", "INACTIVE_SERVICE"}:
            await _reject_web_request(409, "stale_catalog", scope, receive, send)
            return
        raise
    except asyncio.CancelledError:
        if read_scope is None or not read_scope.consume_unload_cancel():
            raise
        if not started:
            await _reject_web_request(409, "stale_catalog", scope, receive, send)
            return
        if fixed_length:
            raise RuntimeError("Dashboard 静态固定长度响应在换代期间中断") from None
        with suppress(OSError, RuntimeError):
            await send({"type": "http.response.body", "body": b"", "more_body": False})


async def _run_dashboard_websocket(
    binding: DashboardBinding,
    scope: dict[str, Any],
    receive: Any,
    send: Any,
    captured: Any,
) -> None:
    """Keep one captured owner scope until the socket application exits."""

    closed = False
    app_scope_entered = False
    owner_withdrawn = False
    app_cancelled = False
    monitor_cancelled = False
    caller_cancelled = False
    errors: list[BaseException] = []

    async def tracked_send(message: MutableMapping[str, Any]) -> None:
        nonlocal closed
        if message.get("type") == "websocket.close":
            closed = True
        await send(message)

    async def run_app() -> None:
        nonlocal app_scope_entered
        async with captured:
            app_scope_entered = True
            with plugin_entrypoint(
                plugin_id=binding.plugin_id,
                generation_id=binding.generation_id,
                fiber=binding.plugin_id,
                operation="dashboard.websocket",
            ):
                await binding.app(scope, receive, tracked_send)

    app_coro = run_app()
    app_task: asyncio.Task[None] | None = None
    monitor_task: asyncio.Task[None] | None = None

    async def monitor() -> None:
        nonlocal owner_withdrawn
        await captured.wait_admission_closed()
        owner_withdrawn = True
        cancel_app_once()

    def cancel_app_once() -> None:
        nonlocal app_cancelled
        if app_task is not None and not app_task.done() and not app_cancelled:
            app_cancelled = True
            app_task.cancel()

    def cancel_monitor_once() -> None:
        nonlocal monitor_cancelled
        if monitor_task is not None and not monitor_task.done() and not monitor_cancelled:
            monitor_cancelled = True
            monitor_task.cancel()

    try:
        monitor_coro = monitor()
        try:
            app_task = asyncio.create_task(app_coro, name="dashboard-websocket")
        except BaseException:
            app_coro.close()
            monitor_coro.close()
            raise
        try:
            monitor_task = asyncio.create_task(monitor_coro, name="dashboard-websocket-drain")
        except BaseException:
            monitor_coro.close()
            cancel_app_once()
            raise
        try:
            done, _ = await asyncio.wait(
                (app_task, monitor_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if app_task in done:
                cancel_monitor_once()
            else:
                cancel_app_once()
        except asyncio.CancelledError:
            caller_cancelled = True
            cancel_monitor_once()
            cancel_app_once()
        except BaseException as error:
            errors.append(error)
    except asyncio.CancelledError:
        caller_cancelled = True
        cancel_monitor_once()
        cancel_app_once()
    except BaseException as error:
        errors.append(error)
    finally:
        cancel_monitor_once()
        cancel_app_once()
        if monitor_task is not None:
            interrupted, error = await _consume_task(monitor_task)
            caller_cancelled = caller_cancelled or interrupted
            if error is not None:
                errors.append(error)
        if app_task is not None:
            interrupted, error = await _consume_task(app_task)
            caller_cancelled = caller_cancelled or interrupted
            if error is not None:
                errors.append(error)
        if not app_scope_entered:
            try:
                await captured.close()
            except asyncio.CancelledError:
                caller_cancelled = True
            except BaseException as error:
                errors.append(error)
        if owner_withdrawn and not closed:
            wire_coro = tracked_send({
                "type": "websocket.close",
                "code": 1012,
                "reason": "plugin generation changed",
            })
            try:
                close_task = asyncio.create_task(
                    wire_coro, name="dashboard-websocket-wire-close",
                )
            except asyncio.CancelledError:
                wire_coro.close()
                caller_cancelled = True
            except BaseException as error:
                wire_coro.close()
                errors.append(error)
            else:
                interrupted, error = await _consume_task(close_task)
                caller_cancelled = caller_cancelled or interrupted
                if error is not None:
                    errors.append(error)
    if errors:
        if len(errors) == 1:
            raise errors[0]
        raise BaseExceptionGroup("Dashboard WebSocket 子任务失败", errors)
    if caller_cancelled:
        raise asyncio.CancelledError


async def _consume_task(task: asyncio.Task[object]) -> tuple[bool, BaseException | None]:
    """Join one child and retain caller cancellation plus child failure."""

    interrupted = False
    current = asyncio.current_task()
    if current is None:
        raise RuntimeError("Dashboard WebSocket cleanup 必须运行在 Task 中")
    cancellation_count = current.cancelling()
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            next_count = current.cancelling()
            if next_count > cancellation_count:
                interrupted = True
                cancellation_count = next_count
            continue
        except BaseException:
            if not task.done():
                raise
    if task.cancelled():
        return interrupted, None
    return interrupted, task.exception()


def _matching_binding(
    bindings: tuple[DashboardBinding, ...], scope: dict[str, Any],
) -> DashboardBinding | None:
    for binding in bindings:
        if any(route.matches(scope)[0] is Match.FULL for route in binding.routes):
            return binding
    return None


def _web_request_identity(headers: Headers) -> tuple[str, str, str, str] | None:
    values = (
        headers.get("x-akashic-web-snapshot", ""),
        headers.get("x-akashic-web-catalog", ""),
        headers.get("x-akashic-web-module", ""),
        headers.get("x-akashic-web-generation", ""),
    )
    if not any(values):
        return None
    if not all(values):
        raise RuntimeError("Web UI 请求身份不完整")
    return values


def _websocket_request_identity(
    scope: dict[str, Any],
) -> tuple[str, str, str, str] | None:
    try:
        query = parse_qs(
            bytes(scope.get("query_string", b"")).decode("ascii"),
            keep_blank_values=True,
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise RuntimeError("Web UI WebSocket 请求身份无效") from error
    names = (
        "__akashic_web_snapshot",
        "__akashic_web_catalog",
        "__akashic_web_module",
        "__akashic_web_generation",
    )
    values = tuple(query.get(name, []) for name in names)
    if not any(values):
        return None
    if any(len(value) != 1 or not value[0] or len(value[0]) > 256 for value in values):
        raise RuntimeError("Web UI WebSocket 请求身份不完整")
    return tuple(value[0] for value in values)  # type: ignore[return-value]


def _same_origin_websocket(headers: Headers) -> bool:
    origin = headers.get("origin")
    host = headers.get("host")
    if not origin or not host:
        return False
    parsed = urlsplit(origin)
    return (
        parsed.scheme in {"http", "https"}
        and parsed.username is None
        and parsed.password is None
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
        and parsed.netloc.casefold() == host.casefold()
    )


def _web_request_matches(
    snapshot: str,
    catalog: WebUiCatalog,
    identity: tuple[str, str, str, str],
) -> bool:
    snapshot_id, catalog_id, plugin_id, generation_id = identity
    return (
        snapshot == snapshot_id
        and catalog.identity == catalog_id
        and any(
            item.plugin_id == plugin_id and item.generation_id == generation_id
            for item in catalog.modules
        )
    )


async def _web_error(
    status: int,
    code: str,
    scope: dict[str, Any],
    receive: Any,
    send: Any,
) -> None:
    headers = {"X-Akashic-Web-Stale": "1"} if code == "stale_catalog" else None
    await JSONResponse(
        {"code": code}, status_code=status, headers=headers,
    )(scope, receive, send)


async def _reject_web_request(
    status: int,
    code: str,
    scope: dict[str, Any],
    receive: Any,
    send: Any,
) -> None:
    if scope.get("type") == "websocket":
        await send({
            "type": "websocket.close",
            "code": 4409 if code == "stale_catalog" else 4403,
            "reason": code,
        })
        return
    await _web_error(status, code, scope, receive, send)
