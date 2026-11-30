from __future__ import annotations

import html as html_escape
import logging
from collections.abc import Callable
from pathlib import Path
import re

from fastapi import FastAPI, Request
from fastapi.responses import Response
from core.common.file_io import run_file_io
from plugins.ui.contract import CompressedStaticFiles, UiBranding

logger = logging.getLogger(__name__)

_DASHBOARD_ACCESS_PREFIXES = ("/api/dashboard", "/assets")

# 与聊天制品同一缓存合同(plugins/akashic_clients/static.py):Vite 产物文件名内嵌
# 内容哈希,命中后永久缓存;稳定 URL(sdk、入口 HTML)不设显式头部,保持既有行为。
_HASHED_ASSET = re.compile(r"/assets/[^/]*-[\w-]{8}\.[\w]+$")
# 导入映射给 SDK 垫片带上内容版本（frontend/plugins/ui/dashboard/vite.config.ts）；带版本的地址内容不变。
_SDK_SHIM = re.compile(r"^/dashboard/assets/sdk/[\w-]+\.js$")


def _is_dashboard_access_record(record: logging.LogRecord) -> bool:
    args = record.args
    if not isinstance(args, tuple) or len(args) < 3:
        return False
    path = args[2]
    if not isinstance(path, str):
        return False
    return path == "/" or any(
        path.startswith(prefix) for prefix in _DASHBOARD_ACCESS_PREFIXES
    )


# dashboard 会频繁轮询，访问日志只在 debug 模式保留。
class _DashboardAccessLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not _is_dashboard_access_record(record):
            return True
        debug_enabled = logging.getLogger().isEnabledFor(
            logging.DEBUG
        ) or logging.getLogger("uvicorn.access").isEnabledFor(logging.DEBUG)
        if not debug_enabled:
            return False
        record.levelno = logging.DEBUG
        record.levelname = "DEBUG"
        return True


def _install_dashboard_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if any(
        isinstance(filter_, _DashboardAccessLogFilter)
        for filter_ in access_logger.filters
    ):
        return
    access_logger.addFilter(_DashboardAccessLogFilter())


def create_dashboard_app(static_dir: Path, *, branding: Callable[[], UiBranding] | None = None) -> FastAPI:
    """只读取固定代码制品中的构建资产；缺少入口时明确返回不可用。"""
    app = FastAPI(title="Akashic Dashboard API")

    @app.middleware("http")
    async def static_cache_contract(request: Request, call_next):
        # 只给带内容哈希的产物补永久缓存(与聊天制品同一合同):没有显式头部时浏览器
        # 启发式缓存在构建稍旧后就失效,暖启动会把约 1MB 的入口、运行时与字体整份重取。
        # 稳定 URL(入口 HTML、不带版本的 sdk)保持既有行为:实测改为 no-cache 后,模块图
        # 每个稳定分块都要等一次 304 才执行,慢链路下暖启动反而慢约 20%。它们没有 Last-Modified,
        # 浏览器也做不了启发式缓存,照样每次 304;所以导入映射里的 sdk 带内容版本,按版本永久缓存。
        response = await call_next(request)
        path = request.url.path
        if _HASHED_ASSET.search(path) or (_SDK_SHIM.match(path) and request.query_params.get("v")):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response

    # Vite 构建产物被 gitignore，新 clone 或 CI 环境可能没有该目录。
    # 挂载时不写代码目录，避免 app 创建依赖构建是否执行；
    # dashboard_index() 会在入口文件缺失时报告错误。
    app.mount("/dashboard/assets", CompressedStaticFiles(directory=static_dir, check_dir=False),
              name="dashboard-public-assets")
    app.mount(
        "/assets",
        CompressedStaticFiles(directory=static_dir, check_dir=False),
        name="dashboard-assets",
    )
    # Vite 会在 /assets 下生成带内容哈希的资源 URL,因此直接原样提供 index.html;
    # 哈希产物由上面的中间件永久缓存,稳定 URL 保持既有行为。
    @app.get("/")
    @app.get("/dashboard")
    @app.get("/dashboard/")
    async def dashboard_index() -> Response:
        index_file = static_dir / "index.html"
        try:
            html = await run_file_io(lambda: index_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Response(
                content="Dashboard 前端尚未构建，请先运行 `npm run build`。",
                media_type="text/plain; charset=utf-8",
                status_code=503,
            )
        if branding is not None:
            current = branding()
            if current.assistant_name and current.assistant_name != "Akashic":
                safe = html_escape.escape(current.assistant_name, quote=False)
                html = html.replace("<title>Akashic Dashboard</title>", f"<title>{safe} Dashboard</title>", 1)
        return Response(content=html, media_type="text/html")

    return app
