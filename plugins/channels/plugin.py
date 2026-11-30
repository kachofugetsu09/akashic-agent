"""显式选择的 Channel provider。"""
from agent.plugin_composition import Context
from agent.plugin_composition.host import HOST_INFO
from plugins.assistant_identity.contract import ASSISTANT_IDENTITY, DEFAULT_ASSISTANT_NAME
from plugins.channels.contract import CHANNELS
from plugins.ledger.contract import (
    INPUT_CUSTODY, CHANNEL_IDENTITY, CHANNEL_ATTACHMENT_IMPORT, CHANNEL_ATTACHMENT_READ,
)
from .provider import PluginChannels

api_version = 3
name = "channels"
version = "1.0.0"
desc = "连接、接纳、原 binding 发送与持久输入恢复"
inject = (HOST_INFO, INPUT_CUSTODY, CHANNEL_IDENTITY, CHANNEL_ATTACHMENT_IMPORT, CHANNEL_ATTACHMENT_READ)


async def apply(ctx: Context) -> None:
    from plugins.onboarding.contract import ONBOARDING, Ability, PreviewLine
    async def contribute(child: Context):
        with child.borrow(ASSISTANT_IDENTITY) as identity:
            assistant_name = identity.name() if identity is not None else DEFAULT_ASSISTANT_NAME
        await child.require(ONBOARDING).group(child, "channels", "聊天渠道", Ability(
            pitch="在聊天软件里找到它",
            benefit=f"在手机上直接给 {assistant_name} 发消息，不用打开网页；主动消息也会发到这里。",
            preview=(PreviewLine("你 · Telegram", "帮我记一下，周五下午三点看牙。"),
                     PreviewLine(assistant_name, "记下了：周五 15:00 看牙。前一天晚上提醒你？")),
            # 要先在聊天软件里建机器人，默认不带新手进去。
            default_on=False,
        ))
    await ctx.inject((ONBOARDING,), contribute, name="onboarding")

    """目录和连接生命周期由普通 provider 实例拥有。"""
    channels = PluginChannels(ctx)
    await ctx.provide(CHANNELS, channels)
