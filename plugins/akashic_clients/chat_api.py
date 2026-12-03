from __future__ import annotations

import gzip
import hashlib
import json
import re
import secrets
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Protocol, cast
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from core.common.file_io import run_file_io

from .chat_service import ChatService
from .client_diagnostics import register_client_diagnostics
from .services import ChatRequestError
from .static import current_chat_build, current_runtime_commit, register_basic_page, register_chat_assets
from plugins.ui.contract import PluginUiSlot, PromptShutdownServer, accepts_gzip_header
from .navigation import NavigationPreferences, PinUpdate
from .notifications import NotificationFeed, NotificationRequest, notification_events
from .read_marks import ReadMarks
from .session_activity import follow_session_activity
from .services import (
    ActiveSessionsFollowPort,
    MessageCatalogPort as MessageCatalog,
    MessageDisplayReader,
    PluginUiPluginUnavailable,
    PluginUiProvider,
    PluginUiQueryOverloaded,
    PluginUiQueryTimeout,
    PluginUiRpcExecutionError,
    PluginUiRpcInvalidRequest,
    PluginUiStaleRevision,
    SessionAdminPort,
)
from .services import ArtifactStorePort as ChannelAttachmentArtifactStore
from .web_chat import MAX_UPLOAD_BYTES, WebChatChannel


class WebPluginUiQueryPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    plugin_id: str = Field(min_length=1, max_length=128)
    plugin_revision: str = Field(min_length=1, max_length=128)
    method: str = Field(pattern=r"^[a-z][a-z0-9_.-]{0,255}$")
    payload: dict[str, object]
    slot: PluginUiSlot | None = None
    session_id: str | None = Field(default=None, max_length=512)
    turn_id: str | None = Field(default=None, max_length=128)


class RenameSessionRequest(BaseModel):
    """标题覆盖请求：空串或全空白清除覆盖；长度上限与服务端合同一致。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    title: str = Field(default="", max_length=512)


class WebUiProvider(Protocol):
    async def bootstrap(self) -> bytes: ...

    async def state(self) -> dict[str, str | bool]: ...

    async def module_asset(self, plugin_id: str, sha256: str) -> str: ...


# bootstrap 载荷按目录身份缓存(plugins/ui/plugin.py);同一载荷的 gzip 结果也缓存。
# plugin-ui 模块同样按内容哈希(sha256 参数即内容指纹)缓存压缩结果。
# 容量覆盖当前目录的模块数量加 bootstrap,内容更新后旧条目随即被淘汰。
_gzip_cache: dict[str, bytes] = {}


def _gzip_cached(payload_sha256: str, payload: bytes) -> bytes:
    body = _gzip_cache.get(payload_sha256)
    if body is None:
        body = gzip.compress(payload, compresslevel=6, mtime=0)
        _gzip_cache[payload_sha256] = body
        while len(_gzip_cache) > 24:
            del _gzip_cache[next(iter(_gzip_cache))]
    return body


_JSON_GZIP_MIN_BYTES = 1024


async def _json_response(request: Request, payload: dict[str, object]) -> Response:
    """弱网下会话目录与消息页 JSON 体积较大，客户端声明支持 gzip 时按需压缩。"""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    headers = {"Vary": "Accept-Encoding"}
    if len(raw) >= _JSON_GZIP_MIN_BYTES and accepts_gzip_header(request.headers.get("accept-encoding", "")):
        body = await run_file_io(lambda: gzip.compress(raw, compresslevel=5, mtime=0))
        headers["Content-Encoding"] = "gzip"
        return Response(content=body, media_type="application/json", headers=headers)
    return Response(content=raw, media_type="application/json", headers=headers)


class ReadMarkUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(min_length=1, max_length=512)
    seq: int = Field(ge=-1)


_EPHEMERAL_DOWNLOAD_TTL_S = 120.0
_EPHEMERAL_DOWNLOAD_MAX_ITEMS = 16
_EPHEMERAL_DOWNLOAD_MAX_ITEM_BYTES = 20 * 1024 * 1024
_EPHEMERAL_DOWNLOAD_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_EPHEMERAL_DOWNLOAD_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_EPHEMERAL_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def _safe_download_filename(filename: str) -> str:
    clean = Path(filename).name.replace('"', "").replace("\r", "").replace("\n", "").strip()
    return clean or "download.png"


def _attachment_disposition(filename: str) -> str:
    safe = _safe_download_filename(filename)
    encoded = quote(safe, safe="")
    if encoded != safe:
        ascii_fallback = safe.encode("ascii", "ignore").decode("ascii").strip() or "download.png"
        return f'attachment; filename="{ascii_fallback}"; filename*=utf-8\'\'{encoded}'
    return f'attachment; filename="{safe}"'


def create_chat_app(
    *,
    workspace: Path,
    channel: WebChatChannel,
    navigation: NavigationPreferences | None = None,
    check_scope: Callable[[str, str], Awaitable[None]] | None = None,
    read_marks: ReadMarks | None = None,
    message_display: MessageDisplayReader | None = None,
    plugin_ui_provider: PluginUiProvider | None = None,
    plugin_ui_scope: Callable[[], Any] | None = None,
    web_ui_provider: WebUiProvider | None = None,
    messages: MessageCatalog | None = None,
    reply_status: Callable[[str], AsyncGenerator[dict[str, object], None]] | None = None,
    follow_active_sessions: ActiveSessionsFollowPort | None = None,
    message_scope: Callable[[], Any] | None = None,
    session_admin_scope: Callable[[], Any] | None = None,
    artifact_store: ChannelAttachmentArtifactStore | None = None,
    chat: ChatService | None = None,
) -> FastAPI:
    if messages is not None and message_scope is not None:
        raise ValueError("chat API 不能同时绑定直接消息 provider 与 request scope")
    if plugin_ui_provider is not None and plugin_ui_scope is not None:
        raise ValueError("chat API 不能同时绑定直接 Plugin UI provider 与 request scope")
    if messages is not None:
        channel.bind_message_readers(messages, reply_status)
    if message_display is not None:
        channel.bind_message_display(message_display)
    if artifact_store is not None:
        channel.bind_artifact_store(artifact_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        yield

    app = FastAPI(title="Akashic Chat API", lifespan=lifespan)
    app.state.workspace = workspace
    app.state.channel = channel
    ephemeral_downloads: dict[str, tuple[bytes, str, str, float]] = {}

    def _prune_ephemeral_downloads(now: float) -> int:
        expired = [key for key, item in ephemeral_downloads.items() if now >= item[3]]
        for key in expired:
            del ephemeral_downloads[key]
        return sum(len(item[0]) for item in ephemeral_downloads.values())

    @asynccontextmanager
    async def open_message_catalog() -> AsyncGenerator[MessageCatalog, None]:
        """Hold the message catalog only while one HTTP operation is running."""

        if message_scope is not None:
            async with message_scope() as catalog:
                yield cast(MessageCatalog, catalog)
            return
        if messages is None:
            raise HTTPException(status_code=503, detail="会话日志不可用")
        yield messages

    async def session_activity_stream() -> AsyncGenerator[dict[str, object], None]:
        """短借目录后独立跟随；订阅不持有请求 scope 或消息写权限。"""
        async def reply_activity() -> AsyncGenerator[frozenset[str] | None, None]:
            if follow_active_sessions is None:
                yield None
                return
            async with aclosing(follow_active_sessions()) as frames:
                async for frame in frames:
                    yield frame

        marks = await ready_read_marks()
        async with open_message_catalog() as catalog:
            heads = catalog.follow(prefix=f"{channel.name}:", visibility="listed", poll_interval=60)
        async with aclosing(follow_session_activity(
            heads, reply_activity(), prefix=f"{channel.name}:", reads=None if marks is None else marks.follow(),
        )) as frames:
            async for frame in frames:
                yield frame

    # 首次使用时以当时的会话水位为基线；之后出现的新会话从头算未读。
    async def ready_read_marks() -> ReadMarks | None:
        if read_marks is None:
            return None
        if not read_marks.has_baseline():
            read_marks.ensure_baseline(await NotificationFeed(open_message_catalog, prefix=f"{channel.name}:").baseline())
        return read_marks

    if messages is not None or message_scope is not None:
        channel.bind_session_activity(session_activity_stream)

    @asynccontextmanager
    async def open_session_admin() -> AsyncGenerator[SessionAdminPort, None]:
        """会话软删/恢复是显式数据管理操作，只在一次 HTTP 操作内借用窄端口。"""

        if session_admin_scope is None:
            raise HTTPException(status_code=503, detail="会话管理暂不可用")
        async with session_admin_scope() as admin:
            yield cast(SessionAdminPort, admin)

    # 会话目录、消息、置顶与附件的领域逻辑在 ChatService；路由只做 HTTP 适配。
    service = chat or ChatService(channel=channel, open_catalog=open_message_catalog, open_admin=open_session_admin,
                                  navigation=navigation, check_scope=check_scope)

    @app.exception_handler(ChatRequestError)
    async def chat_request_error(_request: Request, error: ChatRequestError) -> JSONResponse:
        return JSONResponse({"detail": error.detail}, status_code=error.status)

    static_dir = Path(__file__).resolve().parent / "static/chat"
    register_chat_assets(app, static_dir)
    register_basic_page(app)
    register_client_diagnostics(app, workspace)

    async def current_assistant_name() -> str:
        if web_ui_provider is None:
            return "Akashic"
        try:
            state = await web_ui_provider.state()
        except RuntimeError:
            return "Akashic"
        raw_name = state.get("assistantName")
        return raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "Akashic"

    @app.get("/api/shell/state")
    async def client_state() -> dict[str, object]:
        try:
            async with open_message_catalog():
                ready = True
        except RuntimeError:
            ready = False
        return {"status": "ready" if ready else "unavailable",
                "configured": True, "chatReady": ready,
                "build": await current_chat_build(static_dir),
                "commit": await current_runtime_commit()}

    @app.get("/api/chat/health")
    async def chat_health() -> dict[str, str]:
        try:
            async with open_message_catalog():
                return {"status": "ready"}
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail="聊天请求接纳不可用") from error

    @app.get("/api/chat/web-ui/bootstrap")
    async def web_ui_bootstrap(request: Request) -> Response:
        if web_ui_provider is None:
            raise HTTPException(status_code=503, detail="Web 插件界面服务不可用")
        try:
            payload = await web_ui_provider.bootstrap()
        except RuntimeError as error:
            raise HTTPException(
                status_code=503,
                detail="Web 插件界面服务暂不可用",
            ) from error
        # 每次仍读取当前 snapshot；只有完整响应字节相同才复用浏览器缓存。
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        compressed = accepts_gzip_header(request.headers.get("accept-encoding", ""))
        etag = f'"{payload_sha256}{"-gzip" if compressed else ""}"'
        headers = {
            "Cache-Control": "private, no-cache",
            "ETag": etag,
            "Vary": "Accept-Encoding",
            "X-Content-Type-Options": "nosniff",
        }
        # 压缩代理可能把强 ETag 改为弱 ETag；GET 的条件校验按弱比较匹配。
        validators = request.headers.get("if-none-match", "").split(",")
        if any(value.strip().removeprefix("W/") in {"*", etag} for value in validators):
            return Response(status_code=304, headers=headers)
        # 目录字节是 JSON 内嵌的压缩模块,线上约 1MB;gzip 后约剩 1/4。
        # 强 ETag 区分编码；固定 gzip 时间戳，让相同载荷跨进程仍得到相同字节。
        body = payload
        if compressed:
            # 首次压缩约 35ms,排水到文件 worker,不占用事件循环;命中缓存的线程往返可忽略。
            body = await run_file_io(lambda: _gzip_cached(payload_sha256, payload))
            headers["Content-Encoding"] = "gzip"
        return Response(content=body, media_type="application/json", headers=headers)

    @app.get("/api/chat/web-ui/module")
    async def web_ui_module(
        request: Request,
        plugin_id: str = Query(..., min_length=1, max_length=128),
        sha256: str = Query(..., pattern=r"^[0-9a-f]{64}$"),
    ) -> Response:
        if web_ui_provider is None:
            raise HTTPException(status_code=503, detail="Web 插件界面服务不可用")
        try:
            content = await web_ui_provider.module_asset(plugin_id, sha256)
        except KeyError:
            # 目录换代或摘要篡改都按不存在处理;页面由 stale 核对流程刷新。
            raise HTTPException(status_code=404, detail="Web 模块不存在或已更新") from None
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "Vary": "Accept-Encoding",
            "X-Content-Type-Options": "nosniff",
        }
        # 模块字节以 sha256 参数为内容指纹且 immutable;接受 gzip 时送缓存的压缩变体。
        body: str | bytes = content
        if accepts_gzip_header(request.headers.get("accept-encoding", "")):
            body = await run_file_io(lambda: _gzip_cached(sha256, content.encode("utf-8")))
            headers["Content-Encoding"] = "gzip"
        return Response(content=body, media_type="text/javascript", headers=headers)

    @app.get("/api/chat/web-ui/state")
    async def web_ui_state() -> Response:
        if web_ui_provider is None:
            raise HTTPException(status_code=503, detail="Web 插件界面服务不可用")
        try:
            state = await web_ui_provider.state()
        except RuntimeError as error:
            raise HTTPException(
                status_code=503,
                detail="Web 插件界面服务暂不可用",
            ) from error
        return Response(
            content=json.dumps(state, ensure_ascii=False, separators=(",", ":")),
            media_type="application/json",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.get("/api/chat/sessions")
    async def list_sessions(
        request: Request,
        page_size: int = Query(50, ge=1, le=200),
        after_time: str | None = Query(default=None),
        after_key: str | None = Query(default=None),
    ) -> Response:
        payload = await service.list_sessions(page_size=page_size, after_time=after_time, after_key=after_key)
        return await _json_response(request, payload)

    @app.post("/api/chat/sessions/{session_key:path}/delete")
    async def delete_session(session_key: str) -> dict[str, object]:
        """软删当前聊天目录中的会话；幂等，消息物理保留，可随时恢复。"""

        return await service.set_deleted(session_key, deleted=True)

    @app.post("/api/chat/sessions/{session_key:path}/undelete")
    async def undelete_session(session_key: str) -> dict[str, object]:
        """恢复已软删的会话；幂等，只清除 deleted_at 标记。"""

        return await service.set_deleted(session_key, deleted=False)

    @app.post("/api/chat/sessions/{session_key:path}/rename")
    async def rename_session(session_key: str, payload: RenameSessionRequest) -> dict[str, object]:
        """覆盖会话显示标题；空标题清除覆盖回到首条消息推导，幂等。"""
        return await service.rename(session_key, payload.title)

    @app.post("/api/chat/notifications/stream")
    async def notification_stream(payload: NotificationRequest) -> StreamingResponse:
        feed = NotificationFeed(open_message_catalog, prefix=f"{channel.name}:", default_title=current_assistant_name)
        cursor = await feed.baseline() if payload.cursor is None else payload.cursor
        marks = await ready_read_marks()
        return StreamingResponse(
            notification_events(feed, cursor, reads=None if marks is None else marks.read_all,
                                read_events=payload.read_events and marks is not None),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/sessions/read")
    async def mark_session_read(payload: ReadMarkUpdate) -> dict[str, object]:
        marks = await ready_read_marks()
        if marks is None:
            raise HTTPException(status_code=503, detail="已读状态暂不可用")
        if not payload.session_id.startswith(f"{channel.name}:"):
            raise HTTPException(status_code=400, detail="只能标记本通道的会话")
        # 水位不超过已提交消息，避免客户端把尚未出现的消息提前标为已读。
        async with open_message_catalog() as catalog:
            try:
                reader = catalog.reader(payload.session_id)
                deleted = await reader.deleted_async()
                head = await reader.head_async()
            except (KeyError, ValueError) as error:
                raise HTTPException(status_code=404, detail="会话不存在") from error
            if deleted:
                raise HTTPException(status_code=404, detail="会话不存在")
        seq = await marks.mark(payload.session_id, min(payload.seq, head))
        return {"session_id": payload.session_id, "seq": seq}

    @app.get("/api/chat/navigation/pins")
    async def navigation_pins() -> JSONResponse:
        return JSONResponse(await service.read_pins(), headers={"Cache-Control": "no-store"})

    @app.post("/api/chat/navigation/pins")
    async def update_navigation_pin(request: PinUpdate) -> dict[str, object]:
        return await service.update_pin(kind=request.kind, id=request.id, pinned=request.pinned)

    @app.get("/api/chat/plugin-ui/catalog")
    async def plugin_ui_catalog(
        protocol: int = Query(1, ge=1, le=3),
    ) -> dict[str, object]:
        if plugin_ui_scope is not None:
            async with plugin_ui_scope() as provider:
                return await provider.catalog(protocol=protocol)
        return await _require_plugin_ui_provider(plugin_ui_provider).catalog(protocol=protocol)

    @app.get("/api/chat/plugin-ui/files/{plugin_id}/{plugin_revision}/{bundle_sha256}/{rel_path:path}")
    async def plugin_ui_file_asset(
        request: Request,
        plugin_id: str,
        plugin_revision: str,
        bundle_sha256: str,
        rel_path: str,
    ) -> Response:
        if not (1 <= len(plugin_id) <= 128) or not (1 <= len(plugin_revision) <= 128):
            raise HTTPException(status_code=400, detail="插件标识或版本无效")
        if len(bundle_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in bundle_sha256):
            raise HTTPException(status_code=400, detail="插件资产摘要无效")
        if not rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
            raise HTTPException(status_code=400, detail="插件资产路径无效")
        try:
            if plugin_ui_scope is not None:
                async with plugin_ui_scope() as provider:
                    asset = await provider.file_asset(
                        plugin_id,
                        plugin_revision,
                        bundle_sha256,
                        rel_path,
                    )
            else:
                asset = await _require_plugin_ui_provider(plugin_ui_provider).file_asset(
                    plugin_id,
                    plugin_revision,
                    bundle_sha256,
                    rel_path,
                )
        except (PluginUiPluginUnavailable, PluginUiStaleRevision) as error:
            raise _plugin_ui_http_error(error) from error
        raw_content = asset["content"]
        if not isinstance(raw_content, (bytes, bytearray)):
            raise HTTPException(status_code=500, detail="插件资产字节无效")
        content_bytes = bytes(raw_content)
        file_sha256 = str(asset["sha256"])
        media_type = str(asset["media_type"])
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "Vary": "Accept-Encoding",
            "X-Content-Type-Options": "nosniff",
        }
        body = content_bytes
        if accepts_gzip_header(request.headers.get("accept-encoding", "")):
            body = await run_file_io(lambda: _gzip_cached(file_sha256, content_bytes))
            headers["Content-Encoding"] = "gzip"
        return Response(
            content=body,
            media_type=media_type,
            headers=headers,
        )

    @app.get("/api/chat/plugin-ui/asset")
    async def plugin_ui_asset(
        request: Request,
        plugin_id: str = Query(..., min_length=1, max_length=128),
        plugin_revision: str = Query(..., min_length=1, max_length=128),
        kind: Literal["module", "stylesheet"] = Query(...),
        sha256: str = Query(..., pattern=r"^[0-9a-f]{64}$"),
    ) -> Response:
        try:
            if plugin_ui_scope is not None:
                async with plugin_ui_scope() as provider:
                    asset = await provider.asset(
                        plugin_id,
                        plugin_revision,
                        kind,
                        sha256,
                    )
            else:
                asset = await _require_plugin_ui_provider(plugin_ui_provider).asset(
                    plugin_id,
                    plugin_revision,
                    kind,
                    sha256,
                )
        except (PluginUiPluginUnavailable, PluginUiStaleRevision) as error:
            raise _plugin_ui_http_error(error) from error
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "Vary": "Accept-Encoding",
        }
        # 模块字节以 sha256 参数为内容指纹且 immutable;接受 gzip 时送缓存的压缩变体。
        content = str(asset["content"])
        body: str | bytes = content
        if accepts_gzip_header(request.headers.get("accept-encoding", "")):
            body = await run_file_io(lambda: _gzip_cached(sha256, content.encode("utf-8")))
            headers["Content-Encoding"] = "gzip"
        return Response(
            content=body,
            media_type="text/javascript" if kind == "module" else "text/css",
            headers=headers,
        )

    @app.post("/api/chat/plugin-ui/query")
    async def plugin_ui_query(
        request: WebPluginUiQueryPayload,
    ) -> dict[str, object]:
        try:
            encoded = json.dumps(
                request.payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except ValueError as error:
            raise HTTPException(status_code=400, detail="插件参数不是有效 JSON") from error
        if len(encoded) > 64 * 1024:
            raise HTTPException(status_code=413, detail="插件参数超过 64 KiB")
        # 插件按 session_id 读写会话数据；入口先把它限定在本通道，插件不必各自重做通道授权。
        if request.session_id and not request.session_id.startswith(f"{channel.name}:"):
            raise HTTPException(status_code=400, detail="插件查询只能指向本通道的会话")
        try:
            if plugin_ui_scope is not None:
                async with plugin_ui_scope() as provider:
                    return await provider.query(
                        request.plugin_id,
                        request.plugin_revision,
                        request.method,
                        request.payload,
                        session_id=request.session_id,
                        turn_id=request.turn_id,
                    )
            return await _require_plugin_ui_provider(plugin_ui_provider).query(
                request.plugin_id,
                request.plugin_revision,
                request.method,
                request.payload,
                session_id=request.session_id,
                turn_id=request.turn_id,
            )
        except (
            PluginUiPluginUnavailable,
            PluginUiStaleRevision,
            PluginUiQueryOverloaded,
            PluginUiQueryTimeout,
            PluginUiRpcInvalidRequest,
            PluginUiRpcExecutionError,
        ) as error:
            raise _plugin_ui_http_error(error) from error

    @app.get("/api/chat/sessions/{session_key:path}/messages")
    async def list_messages(
        session_key: str,
        request: Request,
        page_size: int = Query(50, ge=1, le=200),
        before_seq: int | None = Query(default=None, ge=0),
        through_seq: int | None = Query(default=None, ge=-1),
        after_seq: int | None = Query(default=None, ge=-1),
    ) -> Response:
        payload = await service.list_messages(
            session_key,
            page_size=page_size,
            before_seq=before_seq,
            through_seq=through_seq,
            after_seq=after_seq,
        )
        return await _json_response(request, payload)

    # 会话内查找：服务端按完整历史匹配正文，返回命中消息的位置与摘要，前端据此预览并跳转。
    # 空查询只建好索引（打开查找框时预热，长会话首建约半秒，输入完成前就绪）。
    @app.get("/api/chat/sessions/{session_key:path}/search")
    async def search_messages(
        session_key: str,
        request: Request,
        q: str = Query(default="", max_length=200),
        limit: int = Query(200, ge=1, le=500),
    ) -> Response:
        payload = await service.search_messages(session_key, q=q, limit=limit)
        return await _json_response(request, payload)

    @app.websocket("/ws")
    async def chat_ws(websocket: WebSocket, watch_sessions: bool = False) -> None:
        await channel.handle_websocket(websocket, watch_sessions=watch_sessions)

    @app.post("/api/chat/uploads")
    async def upload_file(
        request: Request,
        filename: str = Query(default="upload.bin"),
    ) -> dict[str, object]:
        declared_length = request.headers.get("content-length")
        if declared_length is not None:
            try:
                declared = int(declared_length)
                if declared < 0:
                    raise ValueError("负数")
                if declared > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="上传内容超过 50MB 限制")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Content-Length 非法") from exc
        return await service.save_upload(request.stream(), filename)

    @app.get("/api/chat/artifacts/{artifact_id}")
    async def read_artifact(artifact_id: str, request: Request) -> Response:
        artifact = await service.read_artifact(artifact_id)
        data, media_type, filename = artifact.data, artifact.media_type, artifact.filename
        headers: dict[str, str] = {}
        if filename:
            safe_filename = Path(filename).name.replace('"', "").replace("\r", "").replace("\n", "")
            if safe_filename:
                encoded_filename = quote(safe_filename, safe="")
                headers["Content-Disposition"] = (
                    f"inline; filename*=utf-8''{encoded_filename}"
                    if encoded_filename != safe_filename
                    else f'inline; filename="{safe_filename}"'
                )
        # Any attachment can be opened as a document, including XHTML and XML.
        headers["Content-Security-Policy"] = "sandbox allow-scripts"
        headers["X-Content-Type-Options"] = "nosniff"
        # 附件按 ID 只插入不覆盖（ledger artifact_store），同一 ID 内容永不变，ID 即强校验值。
        # 每次仍经入口鉴权再回 304：退出登录后浏览器缓存里的附件不能绕过登录直接读出。
        etag = f'"{artifact_id}"'
        headers["Cache-Control"] = "private, no-cache"
        headers["ETag"] = etag
        if etag in (item.strip() for item in request.headers.get("if-none-match", "").split(",")):
            return Response(status_code=304, headers={"Cache-Control": headers["Cache-Control"], "ETag": etag})
        return Response(
            content=data,
            media_type=media_type or "application/octet-stream",
            headers=headers,
        )

    @app.post("/api/chat/downloads")
    async def create_ephemeral_download(
        request: Request,
        filename: str = Query(default="download.png"),
    ) -> dict[str, str]:
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type not in _EPHEMERAL_DOWNLOAD_TYPES:
            raise HTTPException(status_code=415, detail="不支持的下载文件类型")
        declared_length = request.headers.get("content-length")
        if declared_length is not None:
            try:
                declared = int(declared_length)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Content-Length 非法") from exc
            if declared < 0:
                raise HTTPException(status_code=400, detail="Content-Length 非法")
            if declared > _EPHEMERAL_DOWNLOAD_MAX_ITEM_BYTES:
                raise HTTPException(status_code=413, detail="下载文件超过 20MB 限制")
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > _EPHEMERAL_DOWNLOAD_MAX_ITEM_BYTES:
                raise HTTPException(status_code=413, detail="下载文件超过 20MB 限制")
            chunks.append(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="下载内容为空")
        data = b"".join(chunks)
        now = time.monotonic()
        pool_bytes = _prune_ephemeral_downloads(now)
        while ephemeral_downloads and (
            len(ephemeral_downloads) >= _EPHEMERAL_DOWNLOAD_MAX_ITEMS
            or pool_bytes + len(data) > _EPHEMERAL_DOWNLOAD_MAX_TOTAL_BYTES
        ):
            oldest_key = next(iter(ephemeral_downloads))
            pool_bytes -= len(ephemeral_downloads[oldest_key][0])
            del ephemeral_downloads[oldest_key]
        token = secrets.token_urlsafe(24)
        safe_name = _safe_download_filename(filename)
        ephemeral_downloads[token] = (data, media_type, safe_name, now + _EPHEMERAL_DOWNLOAD_TTL_S)
        return {"url": f"/api/chat/downloads/{token}", "filename": safe_name}

    @app.get("/api/chat/downloads/{token}")
    async def read_ephemeral_download(token: str) -> Response:
        if _EPHEMERAL_TOKEN_RE.fullmatch(token) is None:
            raise HTTPException(status_code=404, detail="下载链接不存在或已过期")
        _ = _prune_ephemeral_downloads(time.monotonic())
        item = ephemeral_downloads.get(token)
        if item is None:
            raise HTTPException(status_code=404, detail="下载链接不存在或已过期")
        data, media_type, safe_name, _expires_at = item
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": _attachment_disposition(safe_name),
                "Content-Security-Policy": "sandbox",
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, no-store",
            },
        )

    return app


def build_chat_server(
    *,
    workspace: Path,
    channel: WebChatChannel,
    navigation: NavigationPreferences | None = None,
    check_scope: Callable[[str, str], Awaitable[None]] | None = None,
    read_marks: ReadMarks | None = None,
    message_display: MessageDisplayReader | None = None,
    plugin_ui_provider: PluginUiProvider | None = None,
    plugin_ui_scope: Callable[[], Any] | None = None,
    web_ui_provider: WebUiProvider | None = None,
    messages: MessageCatalog | None = None,
    reply_status: Callable[[str], AsyncGenerator[dict[str, object], None]] | None = None,
    follow_active_sessions: ActiveSessionsFollowPort | None = None,
    message_scope: Callable[[], Any] | None = None,
    session_admin_scope: Callable[[], Any] | None = None,
    artifact_store: ChannelAttachmentArtifactStore | None = None,
    chat: ChatService | None = None,
    uds: str,
) -> uvicorn.Server:
    config = uvicorn.Config(
        create_chat_app(
            workspace=workspace,
            channel=channel,
            navigation=navigation,
            check_scope=check_scope,
            read_marks=read_marks,
            message_display=message_display,
            plugin_ui_provider=plugin_ui_provider,
            plugin_ui_scope=plugin_ui_scope,
            web_ui_provider=web_ui_provider,
            messages=messages,
            reply_status=reply_status,
            follow_active_sessions=follow_active_sessions,
            message_scope=message_scope,
            session_admin_scope=session_admin_scope,
            artifact_store=artifact_store,
            chat=chat,
        ),
        uds=uds,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=30,
        timeout_graceful_shutdown=10,
    )
    return ChatApiServer(config)


ChatApiServer = PromptShutdownServer


def _require_plugin_ui_provider(
    provider: PluginUiProvider | None,
) -> PluginUiProvider:
    if provider is None:
        raise HTTPException(status_code=503, detail="插件界面服务不可用")
    return provider


def _plugin_ui_http_error(error: Exception) -> HTTPException:
    if isinstance(error, PluginUiPluginUnavailable):
        return HTTPException(status_code=404, detail={
            "code": "plugin_ui_unavailable", "message": "此插件界面已卸载或暂不可用。",
        })
    if isinstance(error, PluginUiStaleRevision):
        return HTTPException(status_code=409, detail={
            "code": "plugin_ui_stale_revision", "message": "插件界面版本已变更。",
        })
    if isinstance(error, PluginUiQueryOverloaded):
        return HTTPException(status_code=429, detail=str(error))
    if isinstance(error, PluginUiQueryTimeout):
        return HTTPException(status_code=504, detail=str(error))
    if isinstance(error, PluginUiRpcInvalidRequest):
        return HTTPException(status_code=400, detail=str(error))
    return HTTPException(status_code=502, detail=str(error))
