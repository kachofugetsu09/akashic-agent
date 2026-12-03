"""毛坯页的操作入口：浏览器以用户身份调用 Self-CLI 操作表，只收同源请求。"""
from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from agent.plugin_composition.requests import RequestContext
from plugins.operations.contract import OPERATIONS_V1

from .plugin import SelfInvokeParams, result_view

inject = (OPERATIONS_V1,)


# 1. 没有模块身份可核对，只认同源页面发起的请求；跨站表单与非浏览器客户端一律拒绝（终端走 Gateway）。
def require_same_origin(request: Request) -> None:
    if request.headers.get("sec-fetch-site") != "same-origin":
        raise HTTPException(403, "只接受本站页面发起的请求")


def register(app: FastAPI, context: RequestContext) -> None:
    @app.post("/api/self/invoke", dependencies=[Depends(require_same_origin)])
    async def invoke(call: SelfInvokeParams) -> JSONResponse:
        registry = context.require(OPERATIONS_V1)
        res = await registry.invoke(call.argv, actor="user", session_id=call.session_id, request_id=call.request_id)
        return JSONResponse(result_view(res), headers={"Cache-Control": "no-store"})
