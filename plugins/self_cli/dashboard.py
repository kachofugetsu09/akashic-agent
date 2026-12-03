"""毛坯页的操作入口：浏览器以用户身份调用 Self-CLI 操作表，只收同源请求。"""
from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from agent.plugin_composition.requests import RequestContext
from plugins.operations.contract import OPERATIONS_V1

from .plugin import SelfInvokeParams, result_view

inject = (OPERATIONS_V1,)


# 没有模块身份可核对，只认本站页面发起的请求（终端走 Gateway）。
# 1. 浏览器给了 Fetch Metadata（HTTPS 与本机地址）时，必须是 same-origin。
# 2. 普通局域网 HTTP 不发 Fetch Metadata：改核 Origin 与外壳写入的 Host，与登录 guard 的同源规则一致。
def require_same_origin(request: Request) -> None:
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        allowed = site == "same-origin"
    else:
        origin, host = request.headers.get("origin"), request.headers.get("x-akashic-host")
        parsed = urlsplit(origin or "")
        allowed = parsed.scheme in {"http", "https"} and bool(host) and parsed.netloc.casefold() == str(host).casefold()
    if not allowed:
        raise HTTPException(403, "只接受本站页面发起的请求")


def register(app: FastAPI, context: RequestContext) -> None:
    @app.post("/api/self/invoke", dependencies=[Depends(require_same_origin)])
    async def invoke(call: SelfInvokeParams) -> JSONResponse:
        registry = context.require(OPERATIONS_V1)
        res = await registry.invoke(call.argv, actor="user", session_id=call.session_id, request_id=call.request_id)
        return JSONResponse(result_view(res), headers={"Cache-Control": "no-store"})
