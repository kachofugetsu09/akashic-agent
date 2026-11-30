"""助手身份的 Dashboard 配置路由，供设置表单与 Self-CLI 镜像共同指向。"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from plugins.ui.contract import Configuration

from .plugin import SETTINGS, normalize_identity_values

inject = (SETTINGS,)


class ConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(min_length=1, max_length=128)
    expected_input: str = Field(pattern=r"^[0-9a-f]{64}$")
    values: dict[str, object]


def register(app: FastAPI, context: object) -> None:
    def settings() -> Configuration:
        return context.require(SETTINGS)  # type: ignore[attr-defined]

    @app.get("/api/dashboard/assistant_identity/config")
    async def read_config():
        return await settings().read()

    @app.post("/api/dashboard/assistant_identity/config")
    async def save_config(request: ConfigRequest):
        try:
            payload = normalize_identity_values(request.values)
            return await settings().save(request.request_id, request.expected_input, payload)
        except ValidationError as error:
            raise HTTPException(422, error.errors(include_input=False, include_url=False, include_context=False)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/dashboard/assistant_identity/config/receipts/{request_id}")
    async def read_receipt(request_id: str):
        try:
            return settings().receipt(request_id)
        except KeyError as error:
            raise HTTPException(404, "配置回执不存在") from error
