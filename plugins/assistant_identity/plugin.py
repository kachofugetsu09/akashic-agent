"""助手显示身份接入点：支持设置表单与 Self-CLI 改名，并向 UI、Prompt 与其他插件广播。"""
from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agent.plugin_composition import Context, ServiceKey
from agent.plugin_composition.plugin_config import PLUGIN_CONFIG
from plugins.operations.contract import (
    OPERATIONS_V1,
    OperationRequest,
    OperationResult,
    OperationSpec,
    OptionSpec,
)
from plugins.ui.contract import SETTINGS_SLOT, UI, Configuration, ModelSettings

from .contract import ASSISTANT_IDENTITY, DEFAULT_ASSISTANT_NAME

api_version = 3
name = "assistant_identity"
version = "1.0.0"
desc = "自定义助手显示名称与外壳身份"
inject = (PLUGIN_CONFIG,)

SETTINGS = ServiceKey[Configuration]("assistant_identity.settings.v1")
_FIELDS = ("name", "expose_on_login")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default=DEFAULT_ASSISTANT_NAME, max_length=40)
    expose_on_login: bool = False

    @field_validator("name", mode="before")
    @classmethod
    def _clean_name(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
            raise ValueError("助手名称不能包含换行或控制字符")
        return stripped or DEFAULT_ASSISTANT_NAME


class _Identity:
    def __init__(self, config: Config) -> None:
        self._config = config

    def name(self) -> str:
        return self._config.name

    def expose_on_login(self) -> bool:
        return self._config.expose_on_login


def normalize_identity_values(raw: Mapping[str, object]) -> dict[str, object]:
    """Settings 与 Self-CLI 共享字段规范化：字面默认名也清除显式覆盖。"""
    payload = dict(raw)
    if "name" in payload and payload["name"] is not None:
        if not isinstance(payload["name"], str):
            raise ValueError("助手名称必须是字符串")
        stripped = payload["name"].strip()
        payload["name"] = "" if stripped == DEFAULT_ASSISTANT_NAME else stripped
    return payload


async def apply(ctx: Context) -> None:
    config = Config.model_validate(ctx.config)
    _ = await ctx.provide(ASSISTANT_IDENTITY, _Identity(config))

    settings = ModelSettings(ctx, Config, _FIELDS)
    _ = await ctx.provide(SETTINGS, settings)

    async def bind_ui(child: Context) -> None:
        ui = child.require(UI)
        _ = await ui.register_branding(
            child,
            assistant_name=config.name,
            expose_on_login=config.expose_on_login,
        )
        _ = await ui.register(
            child,
            web="web_module.js",
            dashboard=lambda: import_module(".dashboard", __package__),
            requires=("shell.settings-plugins.v1",),
            contract_digests=SETTINGS_SLOT,
            configuration_key=SETTINGS,
        )

    _ = await ctx.inject((UI, SETTINGS), bind_ui, name="ui")

    async def register_ops(child: Context) -> None:
        async def show(_req: OperationRequest) -> OperationResult:
            data = await settings.read()
            values = data.get("values") if isinstance(data, dict) else None
            current_name = (
                values.get("name")
                if isinstance(values, dict) and isinstance(values.get("name"), str) and values.get("name")
                else config.name
            )
            return OperationResult(True, f"当前助手名称为「{current_name}」", data=data)

        async def update(req: OperationRequest) -> OperationResult:
            if "name" not in req.args and "expose_on_login" not in req.args:
                return OperationResult(
                    False,
                    "请至少提供 --name 或 --expose_on_login",
                    error_code="invalid_arguments",
                )
            current = await settings.read()
            expected_input = str(current["input_ref"])
            raw_payload: dict[str, object] = {}
            if "name" in req.args:
                raw_payload["name"] = str(req.args["name"])
            if "expose_on_login" in req.args:
                raw_payload["expose_on_login"] = bool(req.args["expose_on_login"])
            try:
                payload = normalize_identity_values(raw_payload)
            except ValueError as error:
                return OperationResult(False, str(error), error_code="invalid")
            request_id = req.request_id or uuid4().hex
            try:
                data = await settings.save(request_id, expected_input, payload)
            except ValidationError as error:
                detail = error.errors(include_input=False, include_url=False, include_context=False)
                return OperationResult(False, str(detail), error_code="invalid")
            except ValueError as error:
                return OperationResult(False, str(error), error_code="invalid")
            next_name = str(payload["name"]) if "name" in payload else config.name
            shown_name = next_name or DEFAULT_ASSISTANT_NAME
            return OperationResult(
                True,
                f"助手名称已提交为「{shown_name}」，后台生效中（request_id={request_id}；可用 identity receipt 查询生效状态）",
                data=data,
            )

        async def receipt(req: OperationRequest) -> OperationResult:
            try:
                data = settings.receipt(str(req.args["request_id"]))
            except KeyError:
                return OperationResult(False, "配置回执不存在", error_code="not_found")
            return OperationResult(True, "助手身份配置回执已读取", data=data)

        operations = child.require(OPERATIONS_V1)
        _ = await operations.register(
            child,
            OperationSpec(
                "assistant_identity.show",
                ("identity", "show"),
                "读取当前助手显示名称与登录页曝光设置",
                ctx.entrypoint(show),
                mirrors=("http:assistant_identity:GET /api/dashboard/assistant_identity/config",),
            ),
        )
        _ = await operations.register(
            child,
            OperationSpec(
                "assistant_identity.set",
                ("identity", "set"),
                "修改助手显示名称（留空或传 Akashic 恢复默认）或登录页显示开关",
                ctx.entrypoint(update),
                options=(
                    OptionSpec("name", "新的助手显示名称（≤40 字；留空或 Akashic 恢复默认）"),
                    OptionSpec("expose_on_login", "是否在未登录的 Web 登录页显示该名称", value_type="bool"),
                ),
                mirrors=("http:assistant_identity:POST /api/dashboard/assistant_identity/config",),
            ),
        )
        _ = await operations.register(
            child,
            OperationSpec(
                "assistant_identity.receipt",
                ("identity", "receipt"),
                "读取助手身份设置保存回执",
                ctx.entrypoint(receipt),
                options=(OptionSpec("request_id", "保存回执的 request_id", required=True),),
                mirrors=("http:assistant_identity:GET /api/dashboard/assistant_identity/config/receipts/{request_id}",),
            ),
        )

    _ = await ctx.inject((OPERATIONS_V1,), register_ops, name="operations")
