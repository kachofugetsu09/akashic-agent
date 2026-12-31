"""从附件加载到 Chat Completions 请求，按消息来源验证图片归属。"""
from datetime import UTC, datetime
import hashlib
from io import BytesIO
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

from PIL import Image
import pytest

from plugins.context.api import check_summary
from plugins.ledger.contract import (
    AttachmentKind, AttachmentRef, CallRef, ContentPart, Input, Message, Output, ToolCall, ToolResult,
)
from plugins.models.content import load_artifacts, render_content
from plugins.models.contract import BoundModelDescriptor, CapabilitySources, ModelCapabilities
from plugins.models.projection import MessageProjection
from plugins.openai_compatible.driver import _BoundChat


@pytest.mark.parametrize("vision", [True, False])
async def test_agy_tool_and_reply_images_do_not_become_uploads(vision: bool) -> None:
    buf = BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    raw = buf.getvalue()
    reader = AsyncMock()
    reader.acquire.return_value.read_bytes.return_value = raw
    refs = [
        AttachmentRef(artifact_id=name, kind=AttachmentKind.IMAGE, filename=name,
                      media_type="image/png", size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        for name in ("phone_screen.png", "001.png")
    ]
    artifacts = await load_artifacts(reader, refs, accepts_images=vision, current_artifact_ids=frozenset())
    descriptor = BoundModelDescriptor(
        "binding", "snapshot", 1, "model", "connection", "openai-compatible", "1", "auth",
        "agy-tui/gemini-4-hydrogen", "chat", None,
        ModelCapabilities(input_modalities=("text", "image") if vision else ("text",)),
        CapabilitySources(), "digest",
    )
    model: Any = SimpleNamespace(descriptor=descriptor)
    projection = MessageProjection(
        model, source="chat", tool_name=str, check_summary=check_summary, read_call=lambda _: {},
        render_content=lambda part: render_content(part, artifacts=artifacts),
    )
    driver = _BoundChat(Mock(), Mock(), descriptor, Mock(), Mock())
    history: list[Message] = []

    def append(body: Input | Output | ToolResult) -> None:
        seq = len(history)
        history.append(Message(str(seq), "session", seq, datetime.now(UTC), "test", "chat", body))

    def wire() -> list[dict[str, Any]]:
        request = projection.render(tuple(history), after_seq=-1)
        return json.loads(driver._encode_rows(request.messages, "", False))

    def images(rows: list[dict[str, Any]]) -> list[str]:
        return [
            block["image_url"]["url"] for row in rows for block in row["content"]
            if block["type"] == "image_url"
        ]

    screen = ContentPart("artifact_ref", refs[0].artifact_id)
    meme = ContentPart("artifact_ref", refs[1].artifact_id)
    append(Input((ContentPart("text", "查看屏幕"),)))
    append(Output((ToolCall("phone_action", {}), ToolCall("other", {})), "continue"))
    append(ToolResult(CallRef("1", 0), "success", (screen,)))
    append(ToolResult(CallRef("1", 1), "success", (ContentPart("text", "ok"),)))
    active = wire()
    assert [row["role"] for row in active] == ["user", "assistant", "tool", "tool"] + (["user"] if vision else [])
    if vision:
        label, image = active[-1]["content"]
        assert active[2]["tool_call_id"] in label["text"]
        assert image["image_url"]["url"].startswith("data:image/")
    else:
        assert "image_status" in str(active[2])

    append(Output((ContentPart("text", "看过了"),), "complete"))
    append(Input((ContentPart("text", "收到"),)))
    followup = wire()
    assert "phone_screen.png" in str(followup[2])
    assert not images(followup)

    append(Output((ContentPart("text", "好的"), meme), "complete"))
    append(Input((ContentPart("text", "继续"),)))
    followup = wire()
    assert "001.png" in str(followup[-2])
    assert not images(followup)
    assert followup[-1] == {"role": "user", "content": [{"type": "text", "text": "继续"}]}

    # 用户引用同一张图片时，只有用户的那次引用携带像素。
    append(Input((meme,)))
    upload = wire()
    assert not images(upload[:-1])
    assert upload[-1]["role"] == "user"
    assert images(upload) == images(active)
