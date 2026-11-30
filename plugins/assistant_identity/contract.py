"""助手显示身份的公开合同：其他插件只读当前展示名与登录页开关，不直接写入配置。"""
from __future__ import annotations

from typing import Protocol

from agent.plugin_composition import ServiceKey

DEFAULT_ASSISTANT_NAME = "Akashic"


class AssistantIdentity(Protocol):
    def name(self) -> str: ...

    def expose_on_login(self) -> bool: ...


ASSISTANT_IDENTITY = ServiceKey[AssistantIdentity]("assistant_identity.v1")
