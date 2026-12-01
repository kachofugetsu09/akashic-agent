"""Ledger 的值、读写授权与同库事务合同；实现随插件 generation 生灭。"""
from __future__ import annotations

import base64
import io
import json
import math
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from dataclasses import astuple, dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, TypeVar, cast, overload, runtime_checkable

from agent.plugin_composition.context import Context
from agent.plugin_composition.effect import Effect
from agent.plugin_composition.model import ServiceKey
from core.common.frozen_json import freeze_json, json_value

if TYPE_CHECKING:
    from pydantic import BaseModel

_T = TypeVar("_T")


MAX_METADATA_BYTES = 64 * 1024


def freeze_metadata(value: Mapping[str, object]) -> Mapping[str, object]:
    """附加信息只接受有界 JSON 对象；插件内部结构不参与消息类型校验。"""
    if not isinstance(value, Mapping):
        raise TypeError("消息 metadata 必须是 JSON 对象")
    frozen = cast(Mapping[str, object], freeze_json(value))
    if not frozen:
        # 空对象没有命名空间和字节预算问题；大多数消息走这条快路径。
        return frozen
    if any(not key for key in frozen):
        raise ValueError("消息 metadata 命名空间不能为空")
    # JSON 编码同时固定字节预算；不按 Python 对象大小或字符数计算。
    payload = json.dumps(frozen, default=_json_container, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    if len(payload.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("消息 metadata 超过 64 KiB")
    return frozen


def _json_container(value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, object], value))
    raise TypeError("消息 metadata 包含非 JSON 值")


@dataclass(frozen=True, slots=True)
class ContentPart:
    """内容类型及其不可变载荷；具体 schema 由声明该类型的能力校验。"""

    kind: str
    value: object

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind or self.kind == "tool_call":
            raise ValueError("内容类型不能为空")
        object.__setattr__(self, "value", freeze_json(self.value))


@dataclass(frozen=True, slots=True)
class ContentReferences:
    """内容检查声明的耐久链接；附件保留正文出现次序和重复项。"""

    binding_ids: tuple[str, ...] = ()
    artifact_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for values in (self.binding_ids, self.artifact_ids):
            if not isinstance(values, tuple) or any(
                not isinstance(value, str) or not value for value in values
            ):
                raise TypeError("内容引用必须是非空 ID 的 tuple")


@dataclass(frozen=True, slots=True)
class ToolCall:
    binding_id: str
    arguments: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.binding_id, str) or not self.binding_id:
            raise ValueError("工具调用必须固定 binding_id")
        if not isinstance(self.arguments, Mapping):
            raise TypeError("工具参数必须是 JSON 对象")
        object.__setattr__(self, "arguments", freeze_json(self.arguments))


@dataclass(frozen=True, slots=True)
class CallRef:
    message_id: str
    part_index: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.message_id, str)
            or not self.message_id
            or type(self.part_index) is not int
            or self.part_index < 0
        ):
            raise ValueError("调用引用需要 message_id 和非负 part_index")


type Part = ContentPart | ToolCall


@dataclass(frozen=True, slots=True)
class Input:
    parts: tuple[ContentPart, ...]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        if any(not isinstance(part, ContentPart) for part in parts):
            raise TypeError("Input 只能包含内容块")
        object.__setattr__(self, "parts", parts)


@dataclass(frozen=True, slots=True)
class Output:
    parts: tuple[Part, ...]
    finish: Literal["continue", "complete", "quiet"]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        if any(not isinstance(part, (ContentPart, ToolCall)) for part in parts):
            raise TypeError("Output 只能包含内容块或工具调用")
        object.__setattr__(self, "parts", parts)
        if self.finish not in {"continue", "complete", "quiet"}:
            raise ValueError("Output finish 无效")
        if self.finish != "continue" and any(
            isinstance(part, ToolCall) for part in self.parts
        ):
            raise ValueError("含工具调用的 Output 必须是 continue")


@dataclass(frozen=True, slots=True)
class ToolResult:
    # 仅持久化解码器记录旧表示；运行时 outcome 仍遵守当前值域。
    _legacy_unknown: bool = field(default=False, init=False, repr=False, compare=False)
    call_ref: CallRef
    outcome: Literal["success", "denied", "error", "interrupted"]
    parts: tuple[ContentPart, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.call_ref, CallRef):
            raise TypeError("工具结果需要有效的调用引用")
        parts = tuple(self.parts)
        if any(not isinstance(part, ContentPart) for part in parts):
            raise TypeError("ToolResult 只能包含内容块")
        object.__setattr__(self, "parts", parts)
        if self.outcome not in {"success", "denied", "error", "interrupted"}:
            raise ValueError("ToolResult outcome 无效")


@dataclass(frozen=True, slots=True)
class Control:
    action: Literal["pause", "resume", "abandon", "failure"]
    through_seq: int
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.action not in {"pause", "resume", "abandon", "failure"}:
            raise ValueError("Control action 无效")
        if type(self.through_seq) is not int or self.through_seq < 0:
            raise ValueError("Control through_seq 必须非负")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("Control reason 必须是文本")


type Body = Input | Output | ToolResult | Control


@dataclass(frozen=True, slots=True, weakref_slot=True)
class Message:
    """一条已接纳事实；作者、来源与消息用途分别表达独立信息。"""

    message_id: str
    session_id: str
    seq: int
    recorded_at: datetime
    author: str
    source: str
    body: Body
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "metadata", freeze_metadata(self.metadata))
        except (TypeError, ValueError) as error:
            raise type(error)(
                f"Session {self.session_id} Message {self.message_id} metadata 损坏: {error}"
            ) from error
        if not (
            isinstance(self.message_id, str) and self.message_id
            and isinstance(self.session_id, str) and self.session_id
            and isinstance(self.author, str) and self.author
            and isinstance(self.source, str) and self.source
        ):
            raise ValueError("消息身份、Session、作者和来源不能为空")
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("消息 seq 必须非负")
        if (
            not isinstance(self.recorded_at, datetime)
            or self.recorded_at.utcoffset() is None
        ):
            raise ValueError("消息接纳时间必须包含时区")
        if not isinstance(self.body, (Input, Output, ToolResult, Control)):
            raise TypeError("消息 body 类型无效")
        if isinstance(self.body, Control) and self.body.through_seq >= self.seq:
            raise ValueError("Control 只能指向之前的已接纳前缀")


def body_to_dict(body: Body) -> dict[str, object]:
    """返回当前运行时消息字段，供展示和上下文使用。"""
    data: dict[str, object]
    if isinstance(body, Control):
        data = {
            "kind": "control",
            "action": body.action,
            "through_seq": body.through_seq,
            "reason": body.reason,
        }
    else:
        parts: list[dict[str, object]] = [
            (
                {
                    "kind": "tool_call",
                    "binding_id": part.binding_id,
                    "arguments": json_value(part.arguments),
                }
                if isinstance(part, ToolCall)
                else {"kind": part.kind, "value": json_value(part.value)}
            )
            for part in body.parts
        ]
        if isinstance(body, Input):
            data = {"kind": "input", "parts": parts}
        elif isinstance(body, Output):
            data = {
                "kind": "output",
                "parts": parts,
                "finish": body.finish,
            }
        else:
            data = {
                "kind": "tool_result",
                "parts": parts,
                "outcome": body.outcome,
                "call_ref": {
                    "message_id": body.call_ref.message_id,
                    "part_index": body.call_ref.part_index,
                },
            }
    return data


def encode_body(body: Body, *, allow_legacy: bool = True) -> str:
    """保留已读消息的历史编码；新写入可显式拒绝旧表示。"""
    data = body_to_dict(body)
    if isinstance(body, ToolResult) and body._legacy_unknown:
        if not allow_legacy:
            raise ValueError("旧 unknown 工具结果只能重放已有消息，不能作为新消息写入")
        data["outcome"] = "unknown"
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


_CALL_REF_FIELDS = frozenset({"message_id", "part_index"})
_PART_CONTENT_FIELDS = frozenset({"kind", "value"})
_PART_TOOL_CALL_FIELDS = frozenset({"kind", "binding_id", "arguments"})


def _object(value: object, fields: AbstractSet[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(cast(dict[object, object], value)) != fields:
        raise ValueError(f"消息对象字段必须为 {sorted(fields)}")
    return cast(dict[str, object], value)


def _part(value: object) -> Part:
    if not isinstance(value, dict):
        raise ValueError("消息 part 必须是对象")
    raw = cast(dict[str, object], value)
    if raw.get("kind") == "tool_call":
        data = _object(raw, _PART_TOOL_CALL_FIELDS)
        return ToolCall(
            cast(str, data["binding_id"]), cast(Mapping[str, object], data["arguments"])
        )
    data = _object(raw, _PART_CONTENT_FIELDS)
    return ContentPart(cast(str, data["kind"]), data["value"])


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"消息 JSON 包含重复字段: {key}")
        result[key] = value
    return result


_BODY_JSON = json.JSONDecoder(object_pairs_hook=_unique_fields)

_CONTROL_FIELDS = frozenset({"kind", "action", "through_seq", "reason"})
_BODY_FIELDS = {
    "input": frozenset({"kind", "parts"}),
    "output": frozenset({"kind", "parts", "finish"}),
    "tool_result": frozenset({"kind", "parts", "call_ref", "outcome"}),
}


def decode_body(payload: str) -> Body:
    """在持久化边界拒绝未知结构；值域与不变量归消息构造函数。"""
    # 共享 decoder 不持有解析状态；长会话整段恢复时避免逐条重建。
    raw: object = _BODY_JSON.decode(payload)
    if not isinstance(raw, dict):
        raise ValueError("消息 body 必须是对象")
    data = cast(dict[str, object], raw)
    kind = data.get("kind")
    if kind == "control":
        row = _object(data, _CONTROL_FIELDS)
        return Control(
            cast(Literal["pause", "resume", "abandon", "failure"], row["action"]),
            cast(int, row["through_seq"]),
            cast(str | None, row["reason"]),
        )
    if not isinstance(kind, str) or kind not in _BODY_FIELDS:
        raise ValueError("消息 body kind 无效")
    row = _object(data, _BODY_FIELDS[kind])
    raw_parts = row["parts"]
    if not isinstance(raw_parts, list):
        raise ValueError("消息 parts 必须是数组")
    parts = tuple(_part(part) for part in cast(list[object], raw_parts))
    if kind == "input":
        return Input(cast(tuple[ContentPart, ...], parts))
    if kind == "output":
        return Output(
            parts,
            cast(Literal["continue", "complete", "quiet"], row["finish"]),
        )
    call = _object(row["call_ref"], _CALL_REF_FIELDS)
    result = ToolResult(
        CallRef(cast(str, call["message_id"]), cast(int, call["part_index"])),
        cast(Literal["success", "denied", "error", "interrupted"],
             "error" if row["outcome"] == "unknown" else row["outcome"]),
        cast(tuple[ContentPart, ...], parts),
    )

    if row["outcome"] == "unknown":
        object.__setattr__(result, "_legacy_unknown", True)
    return result


_ATTACHMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
_MEDIA_TYPE = re.compile(r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AttachmentKind(StrEnum):
    FILE = "file"
    IMAGE = "image"


@dataclass(frozen=True, slots=True)
class AttachmentRef:
    """标识不可变附件，不暴露存储路径。"""

    artifact_id: str
    kind: AttachmentKind
    filename: str | None
    media_type: str | None
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _ = check_artifact_id(self.artifact_id)
        if not isinstance(self.kind, AttachmentKind):
            raise TypeError("kind 必须是 AttachmentKind")
        _ = _attachment_filename(self.filename)
        _ = _attachment_media_type(self.media_type)
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes 必须是 int")
        if self.size_bytes < 0:
            raise ValueError("size_bytes 不能是负数")
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 必须是 str")
        if _SHA256.fullmatch(self.sha256) is None:
            raise ValueError("sha256 必须是 64 位小写十六进制字符串")


def check_artifact_id(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("artifact_id 必须是 str")
    if _ATTACHMENT_ID.fullmatch(value) is None:
        raise ValueError("artifact_id 必须是安全的 opaque id")
    return value


def _attachment_filename(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("filename 必须是 str 或 None")
    if (
        not value
        or value != value.strip()
        or len(value) > 255
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError("filename 必须是 1..255 字符的纯文件名")
    return value


def _attachment_media_type(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("media_type 必须是 str 或 None")
    if len(value) > 255 or _MEDIA_TYPE.fullmatch(value) is None:
        raise ValueError("media_type 必须是合法 MIME type")
    return value


class AttachmentReadLease(Protocol):
    @property
    def ref(self) -> AttachmentRef: ...

    async def read_bytes(self, *, max_bytes: int) -> bytes: ...

    async def read_chunk(self, *, offset: int, max_bytes: int) -> bytes: ...

    async def aclose(self) -> None: ...


class AttachmentReadPort(Protocol):
    async def acquire(self, ref: AttachmentRef) -> AttachmentReadLease: ...


@dataclass(frozen=True, slots=True)
class SessionDeleteResult:
    session_key: str
    deleted: bool
    deleted_at: str | None


@dataclass(frozen=True, slots=True)
class SessionTitleResult:
    session_key: str
    title: str | None


class AppendChecks(Protocol):
    async def register(
        self, ctx: Context, check: Callable[[Message, MessageReader], None],
    ) -> Effect:
        """在提交事务中同步检查新消息；异常回滚。reader 只读，回调不得保留它或执行外部效果。"""
        ...


class UserInputs(Protocol):
    """用户输入写入授权：唯一持有者（来源注册表）代已登记的来源绑定 author=user 的 Input 写入器。"""

    def bind(
        self, ctx: Context, *, source: str,
        content: Mapping[str, Callable[[ContentPart], ContentReferences]],
        part_metadata: bool = False,
    ) -> Callable[..., MessageWriter]: ...


class MessageWriters(Protocol):
    # author=user 不经 bind 开放；唯一持有者领取授权后代来源绑定，持有者卸载时授权随之释放。
    async def claim_user_inputs(self, ctx: Context) -> UserInputs: ...

    async def register_metadata(
        self, ctx: Context, *, keys: frozenset[str],
        update: Callable[[Body], Mapping[str, object | None]],
    ) -> Effect: ...

    # 片段 owner 登记由自己 kind 的片段派生的会话元数据；只有 bind 时声明 part_metadata 的写入者，
    # 写入含该片段的 Input 时才在同一事务里应用。投影只能写登记的键，且不能与其他 owner 的键重叠。
    async def register_part_metadata(
        self, ctx: Context, *, kind: str, keys: frozenset[str],
        update: Callable[[ContentPart], Mapping[str, object | None]],
    ) -> Effect: ...

    def bind(
        self,
        ctx: Context,
        *,
        author: str,
        source: str,
        body_types: tuple[type[Input] | type[Output] | type[ToolResult] | type[Control], ...],
        content: Mapping[str, Callable[[ContentPart], ContentReferences]],
        check_call: Callable[[ToolCall], None] | None = None,
        update_metadata: Callable[[Body], Mapping[str, object | None]] | None = None,
        check_metadata: Callable[[Mapping[str, object]], None] | None = None,
        part_metadata: bool = False,
        update_activity: bool = True,
    ) -> Callable[..., MessageWriter]:
        """默认推进会话活跃时间；纯诊断来源可关闭，消息仍正常追加与通知。"""
        ...


# 联合事务的一个参与者：owner 用自己打开的 store 交出本空间内的同步写入。
@dataclass(frozen=True, slots=True)
class OwnerWrite:
    store: "OwnerStore"
    write: Callable[["OwnerTransaction"], object]


class OwnerState(Protocol):
    def open(self, ctx: Context) -> OwnerStore: ...

    def open_scoped(self, ctx: Context, scope: str) -> OwnerStore: ...

    # 多个 owner 在同一次写事务内提交各自的记录；任一参与者失败整体回滚，结果按参与者顺序返回。
    async def transact_joint(self, writes: Sequence[OwnerWrite]) -> tuple[object, ...]: ...


class SessionAdmin(Protocol):
    async def set_deleted(self, session_key: str, *, deleted: bool) -> SessionDeleteResult: ...

    async def set_title(self, session_key: str, title: str | None) -> SessionTitleResult: ...

    async def set_title_if_unset(self, session_key: str, title: str) -> bool: ...


class SessionAdmission(Protocol):
    async def register_initializer(
        self, ctx: Context, *, name: str,
        initialize: Callable[[str, SessionAttributes, OwnerTransaction], None],
    ) -> Effect: ...

    async def register_dimension(
        self, ctx: Context, *, name: str, check: Callable[[str], None],
    ) -> Effect: ...

    def ensure(self, ctx: Context, session_id: str, attributes: SessionAttributes) -> SessionAttributes: ...

    # 外部引用一个 scope 值（如置顶）前，用维度 owner 的接纳判定确认它当前可用；没有 owner 抛 PermissionError。
    def check_scope(self, dimension: str, value: str) -> None: ...

    async def ensure_async(self, ctx: Context, session_id: str, attributes: SessionAttributes) -> SessionAttributes: ...


_SCOPE_DIMENSION = re.compile(r"[a-z][a-z0-9_]{0,31}")
_SCOPE_VALUE_LIMIT = 128


class _MessagePrefix(Protocol):
    @property
    def session_id(self) -> str: ...
    @property
    def revision(self) -> int | None: ...
    @property
    def messages(self) -> Sequence[Message]: ...


@dataclass(frozen=True, slots=True)
class SessionAttributes:
    """会话接纳时固定的独立事实；存储不替展示或学习消费者作决定。

    scope 是宽键中已声明的维度；缺失维度即 default，Core 不解释维度含义。
    """

    visibility: Literal["listed", "internal"] = "listed"
    learning: Literal["eligible", "excluded"] = "eligible"
    scope: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.visibility not in ("listed", "internal") or self.learning not in ("eligible", "excluded"):
            raise ValueError("Session 属性无效")
        names = [name for name, _ in self.scope]
        if names != sorted(set(names)):
            raise ValueError("Session scope 维度必须唯一且有序")
        for name, value in self.scope:
            if not isinstance(name, str) or _SCOPE_DIMENSION.fullmatch(name) is None:
                raise ValueError(f"Session scope 维度名无效: {name!r}")
            if (
                not isinstance(value, str) or not value or value == "default"
                or len(value) > _SCOPE_VALUE_LIMIT or value != value.strip()
            ):
                raise ValueError(f"Session scope 维度值无效: {name}")

    @classmethod
    def scoped(
        cls, dimensions: Mapping[str, str], *,
        visibility: Literal["listed", "internal"] = "listed",
        learning: Literal["eligible", "excluded"] = "eligible",
    ) -> SessionAttributes:
        return cls(visibility, learning, tuple(sorted(dimensions.items())))

    def dimension(self, name: str) -> str:
        """缺失维度按 default 解析；新增维度不需要迁移旧 Session。"""
        return dict(self.scope).get(name, "default")


@dataclass(frozen=True, slots=True)
class SessionEntry:
    """目录中的只读事实；不持有执行状态，也不替 UI 生成标题。"""

    session_id: str
    created_at: datetime
    updated_at: datetime
    attributes: SessionAttributes
    metadata: Mapping[str, object] | None
    head_seq: int
    message_count: int
    first_message: Message | None
    """显式标题覆盖；None 表示由表示边界按首条消息推导。"""
    title: str | None = None


@dataclass(frozen=True, slots=True)
class SessionPage:
    items: tuple[SessionEntry, ...]
    total: int
    next_cursor: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class MessagePage:
    """同一读取快照中的有序消息、引用和固定上界，不保存副本或消费进度。"""

    messages: tuple[Message, ...]
    attachments: Mapping[str, tuple[AttachmentRef, ...]]
    bindings: Mapping[str, Mapping[str, object]]
    through_seq: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class TextHit:
    """一条正文含查询词的消息：命中数与第一处前后的摘要。"""

    message_id: str
    seq: int
    kind: str
    timestamp: str
    count: int
    before: str
    match: str
    after: str


@dataclass(frozen=True, slots=True)
class TextSearch:
    """会话内正文查找结果：按 seq 升序的最新若干条命中消息，total 是命中消息总数。"""

    hits: tuple[TextHit, ...]
    total: int
    capped: bool
    through_seq: int


class InvalidPage(ValueError):
    """调用者的分页范围或游标无效；与持久记录损坏区分。"""


class MessageConflict(ValueError):
    """消息身份、引用或来源前缀发生冲突。"""


class SourceHeadConflict(MessageConflict):
    """来源 head 的 CAS 失败，事务未提交；调用者可重新选择前缀。"""


class WriterExpired(RuntimeError):
    """任务已释放写入权，不能再提交新的输出。"""


@dataclass(frozen=True, slots=True)
class MessageSnapshot(Sequence[Message]):
    """固定消息读面；只提供消息和前缀关系，不持有数据库或写入能力。"""

    _prefix: _MessagePrefix
    _end: int
    through_seq: int
    # 窗口读面：共享前缀中 seq > after_seq 的部分从 _start 开始；完整读面为 -1 与 0。
    after_seq: int = -1
    _start: int = 0

    @property
    def session_id(self) -> str:
        return self._prefix.session_id

    @property
    def prefix_revision(self) -> int | None:
        return self._prefix.revision

    def extends(self, previous: MessageSnapshot) -> bool:
        """相同存储读面与窗口起点只追加；截短、换窗口或前缀变化不能复用旧投影。"""
        return (self._prefix is previous._prefix and self._start == previous._start
                and self._end >= previous._end)

    def __len__(self) -> int:
        return self._end - self._start

    def __iter__(self) -> Iterator[Message]:
        return islice(self._prefix.messages, self._start, self._end)

    @overload
    def __getitem__(self, index: int) -> Message: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Message, ...]: ...

    def __getitem__(self, index: int | slice) -> Message | tuple[Message, ...]:
        messages = self._prefix.messages
        if isinstance(index, slice):
            return tuple(messages[self._start + i] for i in range(*index.indices(len(self))))
        position = index + len(self) if index < 0 else index
        if not 0 <= position < len(self):
            raise IndexError(index)
        return messages[self._start + position]


@dataclass(frozen=True, slots=True, weakref_slot=True)
class OwnerRecord:
    version: int
    value: Mapping[str, object]


class PreparedAppend(Protocol):
    @property
    def session_id(self) -> str: ...


class MessageCatalog(Protocol):
    def snapshot_heads(
        self, *, prefix: str = "", visibility: Literal["listed", "internal"] | None = None,
    ) -> Mapping[str, int]: ...

    async def snapshot_heads_async(
        self, *, prefix: str = "", visibility: Literal["listed", "internal"] | None = None,
    ) -> Mapping[str, int]: ...

    def reader(self, session_id: str) -> MessageReader: ...

    def prefix_revision(self) -> int | None: ...

    async def open_input_sources_async(self) -> frozenset[tuple[str, str]]: ...

    def attributes(self, session_id: str) -> SessionAttributes: ...

    def exists(self, session_id: str) -> bool: ...

    def sessions(
        self, *, prefix: str = "", visibility: Literal["listed", "internal"] | None = None,
        after: tuple[str, str] | None = None, limit: int = 50,
    ) -> SessionPage: ...

    async def sessions_async(
        self, *, prefix: str = "", visibility: Literal["listed", "internal"] | None = None,
        after: tuple[str, str] | None = None, limit: int = 50,
    ) -> SessionPage: ...

    def snapshot_attributes(self) -> Mapping[str, SessionAttributes]: ...

    @property
    def metadata_epoch(self) -> str: ...

    def follow_metadata(self) -> AsyncGenerator[str, None]: ...

    def follow(
        self, *, poll_interval: float | None = None, wake_on: type[Body] | tuple[type[Body], ...] | None = None,
        prefix: str = "", visibility: Literal["listed", "internal"] | None = None,
    ) -> AsyncGenerator[Mapping[str, int]]: ...


@dataclass(frozen=True, slots=True)
class HistoryWindow:
    """摘要连续覆盖前缀之后的读取起点；只在签发它的账本前缀版本上成立。"""

    after_seq: int
    revision: int | None


@runtime_checkable
class MessageReader(Protocol):
    def incremental(self) -> MessageReader: ...

    def committed_snapshot(self, *, through_seq: int | None = None, after_seq: int = -1) -> MessageSnapshot: ...

    async def committed_snapshot_async(
        self, *, through_seq: int | None = None, after_seq: int = -1,
    ) -> MessageSnapshot: ...

    def committed_window(self, window: HistoryWindow | None, *, through_seq: int | None = None) -> MessageSnapshot: ...

    async def committed_window_async(
        self, window: HistoryWindow | None, *, through_seq: int | None = None,
    ) -> MessageSnapshot: ...

    def covered_window(
        self, *, through_seq: int, anchor: str, count: int, holes: Sequence[int],
    ) -> HistoryWindow | None: ...

    def seq_ids(self, *, after_seq: int, through_seq: int) -> tuple[tuple[int, str], ...]: ...

    async def read_async(self, consume: Callable[[MessageReader], _T]) -> _T: ...

    async def snapshot_async(self, *, through_seq: int) -> tuple[Message, ...]: ...

    def read_snapshot(self) -> AbstractContextManager[None]: ...

    def source_changed(self, source: str, through_seq: int) -> bool: ...

    @property
    def session_id(self) -> str: ...

    def metadata(self) -> Mapping[str, object] | None: ...

    @property
    def attributes(self) -> SessionAttributes: ...

    @property
    def deleted(self) -> bool: ...

    async def deleted_async(self) -> bool: ...

    @property
    def title(self) -> str | None: ...

    def read(
        self,
        *,
        after_seq: int = -1,
        through_seq: int | None = None,
        source: str | None = None,
        limit: int = 1000,
    ) -> tuple[Message, ...]: ...

    def source_names(self) -> frozenset[str]: ...

    def latest_input(self, source: str, *, through_seq: int) -> Message | None: ...

    def inputs(self, *, through_seq: int) -> tuple[Message, ...]: ...

    def latest_input_seq(self, source: str, *, through_seq: int) -> int | None: ...

    def latest_finished_output_seq(
        self, source: str, *, after_seq: int, through_seq: int,
    ) -> int | None: ...

    def result_committed(self, call: CallRef) -> bool: ...

    def scan_controls(
        self, consume: Callable[[Iterable[tuple[int, Control]]], _T], *,
        source: str, after_seq: int, through_seq: int,
    ) -> _T: ...

    def latest_control(self, source: str, *, through_seq: int, action: str | None = None) -> Message | None: ...

    def scan(
        self, consume: Callable[[Iterable[Message]], _T], *, after_seq: int = -1,
        through_seq: int | None = None, source: str | None = None,
    ) -> _T: ...

    def snapshot(self, *, after_seq: int = -1, through_seq: int | None = None) -> tuple[Message, ...]: ...

    def read_page(
        self, *, after_seq: int = -1, through_seq: int | None = None, limit: int = 50,
    ) -> MessagePage: ...

    def read_tail(
        self, *, before_seq: int | None = None, through_seq: int | None = None, limit: int = 50,
    ) -> MessagePage: ...

    async def read_tail_async(
        self, *, before_seq: int | None = None, through_seq: int | None = None, limit: int = 50,
    ) -> MessagePage: ...

    def get(self, message_id: str) -> Message | None: ...

    async def find_text_async(self, query: str, *, limit: int = 200) -> TextSearch: ...

    def attachments(self, message_id: str) -> tuple[AttachmentRef, ...]: ...

    def attachments_for(self, message_ids: tuple[str, ...]) -> tuple[AttachmentRef, ...]: ...

    def head(self, *, source: str | None = None) -> int: ...

    async def head_async(self, *, source: str | None = None) -> int: ...

    def follow_heads(self) -> AsyncGenerator[int, None]: ...

    def follow(
        self, *, after_seq: int = -1, poll_interval: float | None = None
    ) -> AsyncGenerator[Message, None]: ...


class MessageWriter(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def source(self) -> str: ...

    def check(self, body: Body) -> None: ...

    def expire(self) -> None: ...

    def append(
        self, message_id: str, body: Body, *, expected_source_head: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> Message: ...

    async def prepare_async(
        self, message_id: str, body: Body, *, metadata: Mapping[str, object] | None = None,
    ) -> PreparedAppend: ...

    async def append_async(
        self, message_id: str, body: Body, *,
        expected_source_head: int | None = None, metadata: Mapping[str, object] | None = None,
        on_commit: Callable[[Message, bool], None] | None = None,
    ) -> Message: ...


class OwnerStore(Protocol):
    def check_access(self, *capabilities: MessageReader | MessageWriter) -> None: ...

    def read(self, key: str) -> OwnerRecord | None: ...

    def list(self) -> tuple[tuple[str, OwnerRecord], ...]: ...

    def scan(self, *, start: str, stop: str, limit: int = 100) -> tuple[tuple[str, OwnerRecord], ...]: ...

    def snapshot(self, callback: Callable[[], _T]) -> _T: ...

    def transact(self, callback: Callable[[OwnerTransaction], _T]) -> _T: ...

    async def transact_async(
        self, callback: Callable[[OwnerTransaction], _T], *,
        on_commit: Callable[[_T], None] | None = None,
    ) -> _T: ...


class OwnerTransaction(Protocol):
    def source_changed(
        self, reader: MessageReader, source: str, through_seq: int,
    ) -> bool: ...

    def read(self, key: str) -> OwnerRecord | None: ...

    def save(
        self, key: str, value: Mapping[str, object], *, expected_version: int | None
    ) -> OwnerRecord: ...

    def delete(self, key: str, *, expected_version: int) -> None: ...

    def append(
        self,
        writer: MessageWriter,
        message_id: str,
        body: Body,
        *,
        expected_source_head: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> Message: ...

    def append_prepared(
        self, prepared: PreparedAppend, *, expected_source_head: int | None = None,
    ) -> Message: ...


class MessageEmbeddings(Protocol):
    def bind(self, text: Callable[[Message], str]) -> EmbeddingRecords: ...


class EmbeddingRecords(Protocol):
    def read(self, message: Message, *, model: str, dimension: int) -> tuple[float, ...] | None: ...

    def save(self, message: Message, *, model: str, embedding: Sequence[float]) -> None: ...


MESSAGE_WRITERS = ServiceKey[MessageWriters]("ledger.message_writers.v1")
OWNER_STATE = ServiceKey[OwnerState]("ledger.owner_state.v1")

MESSAGE_CATALOG = ServiceKey[MessageCatalog]("ledger.message_catalog.v1")

SESSION_ADMIN = ServiceKey[SessionAdmin]("ledger.session_admin.v1")

MESSAGE_EMBEDDINGS = ServiceKey[MessageEmbeddings]("ledger.message_embeddings.v1")
SESSION_ADMISSION = ServiceKey[SessionAdmission]("ledger.session_admission.v1")


class Bindings(Protocol):
    """固定业务选择与来源证据，并借用当前 provider。"""

    def bind(
        self, service: ServiceKey[Any], metadata: Mapping[str, object], *,
        contributors: tuple[Context, ...] = (),
    ) -> str: ...

    def describe(self, identity: str, service: ServiceKey[Any]) -> Mapping[str, object]: ...

    def open(
        self, identity: str, service: ServiceKey[_T],
    ) -> AbstractAsyncContextManager[tuple[_T, Mapping[str, object]]]: ...


BINDINGS = ServiceKey[Bindings]("ledger.bindings.v1")


class ArtifactRead(Protocol):
    """只授予有界读取，不暴露附件路径或 repository。"""

    async def acquire(self, ref: AttachmentRef) -> AttachmentReadLease: ...


class AttachmentImportError(ValueError):
    """附件来源无法读取；调用者可修正输入，权威存储故障不属于此类。"""


class ArtifactImport(Protocol):
    """导入来源并取得不可变引用，不授予消息写入或删除权。"""

    async def import_source(self, source: str, kind: AttachmentKind) -> AttachmentRef: ...


ARTIFACT_READ = ServiceKey[ArtifactRead]("ledger.artifact_read.v1")
ARTIFACT_IMPORT = ServiceKey[ArtifactImport]("ledger.artifact_import.v1")


class PendingInputs(Protocol):
    def __call__(self, *, channel: str, session_key: str, provider_message_id: str) -> bool: ...


class PendingAttachments(Protocol):
    def __call__(self, *, channel: str, session_key: str, provider_message_id: str) -> tuple[AttachmentRef, ...] | None: ...


class RejectInput(Protocol):
    def __call__(self, *, channel: str, session_key: str, provider_message_id: str) -> Awaitable[None]: ...


@dataclass(frozen=True, slots=True)
class InputCustody:
    prepare_channel_input: Callable[[InboundEnvelope], Coroutine[Any, Any, None]]
    complete_channel_input: Callable[[InboundEnvelope], Coroutine[Any, Any, None]]
    retain_channel_input: Callable[[InboundEnvelope], Coroutine[Any, Any, None]]
    reserve_durable_inbound: Callable[[RawInbound], Coroutine[Any, Any, bool]]
    defer_durable_inbound: Callable[[str], Awaitable[bool]]
    settle_rejected_inbound: RejectInput
    has_pending_durable_inbound: PendingInputs
    pending_durable_attachment_refs: PendingAttachments
    recover_durable_inbounds: Callable[[Callable[[RawInbound], Coroutine[Any, Any, bool]]], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ChannelIdentity:
    resolve: Callable[[str, str], str | None]
    remember: Callable[[str, str, str], Coroutine[Any, Any, object]]
    rollback: Callable[[object], Awaitable[bool]]


class ImportAttachment(Protocol):
    async def __call__(self, data: bytes, *, kind: AttachmentKind, filename: str | None, media_type: str | None) -> AttachmentRef: ...


class AcquireAttachment(Protocol):
    async def __call__(self, ref: AttachmentRef) -> AttachmentReadLease: ...


@dataclass(frozen=True, slots=True)
class ChannelAttachmentImport:
    import_bytes: ImportAttachment


@dataclass(frozen=True, slots=True)
class ChannelAttachmentRead:
    resolve_refs: Callable[[tuple[str, ...]], tuple[AttachmentRef, ...]]
    acquire: AcquireAttachment


INPUT_CUSTODY = ServiceKey[InputCustody]("ledger.input_custody.v1")
CHANNEL_IDENTITY = ServiceKey[ChannelIdentity]("ledger.channel_identity.v1")
CHANNEL_ATTACHMENT_IMPORT = ServiceKey[ChannelAttachmentImport]("ledger.channel_attachment_import.v1")
CHANNEL_ATTACHMENT_READ = ServiceKey[ChannelAttachmentRead]("ledger.channel_attachment_read.v1")

APPEND_CHECKS = ServiceKey[AppendChecks]("ledger.append_checks.v1")

def detect_supported_image_mime(head: bytes) -> str | None:
    """根据文件签名识别 Akashic 支持的图片格式。"""

    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head.startswith(b"BM"):
        return "image/bmp"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    return None


# ---- Message 出处：作者身份在写入器绑定时固定，读取方只调用这里的判定（ADR 0145）。 ----


class Actor(StrEnum):
    """写出一条消息的主体种类；插件不再各自比较作者字符串。"""

    USER = "user"
    MODEL = "model"
    TOOL = "tool"
    HOST = "host"
    AUTOMATION = "automation"


# 保留作者只表达主体种类；其余作者是写入插件自选的稳定名字，表示该插件自动产生的消息。
# user 是经任一渠道（Web、Telegram、QQ、程序调用……）从外部进入的输入；渠道背后是谁由会话属性约束，不再细分。
RESERVED_AUTHORS: Mapping[str, Actor] = {
    "user": Actor.USER,
    "assistant": Actor.MODEL,
    "tool": Actor.TOOL,
    "app": Actor.HOST,
}
LEGACY_SOURCE = "legacy-unattributed"
LEGACY_AUTHOR = "legacy-attribution-unknown"
# 对话 lane：经渠道进入的对话，以及无法再细分的迁移历史；学习与对话上下文默认只读它们。
DIALOGUE_SOURCES: tuple[str, ...] = ("conversation", "programmatic", LEGACY_SOURCE)
_LEGACY_ROLES: Mapping[str, Actor] = {"user": Actor.USER, "assistant": Actor.MODEL}


@dataclass(frozen=True, slots=True)
class Origin:
    """一条消息的出处：主体种类与实际写入它的插件或主体名。"""

    actor: Actor
    producer: str


# 解释任一已接纳消息的出处；迁移历史按保全的原始角色派生，不改写存储的作者。
def origin(message: Message) -> Origin:
    author = message.author
    actor = RESERVED_AUTHORS.get(author)
    if actor is not None:
        return Origin(actor, author)
    if author == LEGACY_AUTHOR and message.source == LEGACY_SOURCE:
        return Origin(_legacy_actor(message), author)
    return Origin(Actor.AUTOMATION, author)


# 用户输入：召回、用户事实证据与回合起点只认它，插件自动产生的输入不冒充用户发言。
# 长度拒绝没有可保留正文时写入的提示（工具调用被截断、零正文）；历史行也是这段文字，改动要兼容旧行。
def length_rejection_hint(budget: int) -> str:
    return (
        f"上次模型生成达到长度限制（输出预算 {budget} tokens，含推理）；"
        "回复未完成，全部工具调用均未执行。请减少推理和单次输出，分段完成任务。"
    )


_LENGTH_REJECTION_HINT = re.compile(re.escape(length_rejection_hint(0)).replace("0", r"\d+", 1))
# 回答到顶时写在结局里、并显示给用户的同一句话。
LENGTH_CUT_NOTICE = "回答达到长度上限，已在此中断"


# 被长度截断、等待续写的正文：从 generation_rejection 加正文派生，不落专门字段，回滚后旧版仍能读。
def has_partial_text(body: Body) -> bool:
    if not isinstance(body, Output) or body.finish != "continue":
        return False
    facts = next((part.value for part in body.parts
                  if isinstance(part, ContentPart) and part.kind == "model.facts"), None)
    if not isinstance(facts, Mapping) or facts.get("generation_rejection") != "length":
        return False
    text = _body_text(body)
    return bool(text.strip()) and _LENGTH_REJECTION_HINT.fullmatch(text) is None


def _body_text(body: Output) -> str:
    return "".join(cast(str, part.value) for part in body.parts
                   if isinstance(part, ContentPart) and part.kind == "text")


# 续写段以已有正文开头说明模型重写了一遍，只取新段；否则从断点直接接上。
def _join_segment(text: str, segment: str) -> str:
    return segment.lstrip() if segment.lstrip().startswith(text.strip()) else text + segment


# 最终回复只含断点之后的部分；所有要整段回答的读者（渠道、子任务、通知、程序调用、会话回读）都走这里，
# 把同一轮的截断正文接回开头。中间隔着工具步时不是断点续写，用空行分开。
def with_truncated_head(reader: MessageReader, message: Message) -> Message:
    body = message.body
    if not isinstance(body, Output) or body.finish != "complete":
        return message

    def collect(rows: Iterable[Message]) -> str:
        head, gap = "", False
        for row in rows:
            if has_partial_text(row.body):
                head = _join_segment(head + ("\n\n" if gap and head else ""), _body_text(cast(Output, row.body)))
                gap = False
            elif isinstance(row.body, Output):
                gap = True
            elif isinstance(row.body, Control) and row.body.action == "abandon":
                head, gap = "", False
        return head + ("\n\n" if gap and head else "")

    latest_input = reader.latest_input_seq(message.source, through_seq=message.seq)
    head = reader.scan(collect, source=message.source, through_seq=message.seq - 1,
                       after_seq=-1 if latest_input is None else latest_input)
    if not head:
        return message
    index = next((i for i, part in enumerate(body.parts)
                  if isinstance(part, ContentPart) and part.kind == "text"), None)
    if index is None:
        return replace(message, body=replace(body, parts=(ContentPart("text", head.rstrip()), *body.parts)))
    tail = cast(str, cast(ContentPart, body.parts[index]).value)
    joined = ContentPart("text", _join_segment(head, tail))
    return replace(message, body=replace(body, parts=(*body.parts[:index], joined, *body.parts[index + 1:])))


def is_user_input(message: Message) -> bool:
    return isinstance(message.body, Input) and origin(message).actor is Actor.USER


# 迁移消息只认一份已知格式的出处；格式不符说明迁移数据损坏，不能猜成某种主体。
def _legacy_actor(message: Message) -> Actor:
    body = message.body
    if isinstance(body, Control):
        return Actor.HOST
    parts = [part for part in body.parts
             if isinstance(part, ContentPart) and part.kind == "history.provenance"]
    if not parts:
        # 1. 没有原始角色时只按消息用途派生；无出处的 Input 不能被当作用户发言。
        return Actor.MODEL if isinstance(body, Output) else Actor.TOOL if isinstance(body, ToolResult) else Actor.AUTOMATION
    if len(parts) != 1 or not isinstance(parts[0].value, Mapping):
        raise ValueError("历史消息必须只有一个 provenance 对象")
    value = cast(Mapping[str, object], parts[0].value)
    role = value.get("role")
    if value.get("schema") != "sessions.messages.v0" or not isinstance(role, str) or role not in _LEGACY_ROLES:
        raise ValueError("历史 provenance 格式未知")
    return _LEGACY_ROLES[role]


# 本进程内由 Ledger 实际 INSERT 过、且仍有未结算 ToolCall 的 Output 映射（message_id → 未结算 part_index 集合）。
# 公共合同模块不随插件实现热更新；工具恢复凭此区分“本进程新发调用”与“上个进程遗留调用”，
# 避免依赖可能回拨的墙钟（ADR-0100 / #2112），并在全部回执提交后回收，避免长期进程无限增长（#2119）。
PROCESS_CALL_OUTPUTS: dict[str, set[int]] = {}


def mark_process_call_output(message_id: str, part_indexes: Sequence[int]) -> None:
    if part_indexes:
        PROCESS_CALL_OUTPUTS[message_id] = set(part_indexes)


def resolve_process_call_output(message_id: str, part_index: int) -> None:
    pending = PROCESS_CALL_OUTPUTS.get(message_id)
    if pending is None:
        return
    pending.discard(part_index)
    if not pending:
        PROCESS_CALL_OUTPUTS.pop(message_id, None)


def is_process_call_output(message_id: str) -> bool:
    return message_id in PROCESS_CALL_OUTPUTS


JsonValue: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | tuple["JsonValue", ...]
    | Mapping[str, "JsonValue"]
)

# These keys describe the transport handoff itself.  A provider message ID
# remains the identity source; metadata only carries the durable reservation.
DURABLE_INBOUND_MARKER = "durable_inbound"
DURABLE_HANDOFF_ID = "durable_handoff_id"
DURABLE_PROVIDER_MESSAGE_ID = "provider_message_id"
DURABLE_ATTACHMENT_REFS = "durable_attachment_refs"


def _freeze_json_mapping(value: object) -> Mapping[str, JsonValue]:
    if not isinstance(value, Mapping):
        raise TypeError("metadata 必须是 mapping")
    frozen = _freeze_json_value(value)
    assert isinstance(frozen, Mapping)
    return frozen


def _freeze_json_value(
    value: object,
    *,
    seen: frozenset[int] = frozenset(),
) -> JsonValue:
    """Freeze JSON-shaped metadata and reject mutable or non-finite values."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("metadata 不接受非有限 float")
        return value
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            raise ValueError("metadata 不接受 cycle")
        keys = tuple(value.keys())
        if any(not isinstance(key, str) for key in keys):
            raise TypeError("metadata mapping key 必须是 str")
        next_seen = seen | {marker}
        result = {
            key: _freeze_json_value(value[key], seen=next_seen)
            for key in sorted(keys)
        }
        return MappingProxyType(result)
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in seen:
            raise ValueError("metadata 不接受 cycle")
        next_seen = seen | {marker}
        return tuple(_freeze_json_value(item, seen=next_seen) for item in value)
    raise TypeError(f"metadata 值类型无效: {type(value).__name__}")


def _attachment_refs(value: object, field_name: str) -> tuple[AttachmentRef, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{field_name} 必须是 tuple")
    result = tuple(value)
    if any(not isinstance(item, AttachmentRef) for item in result):
        raise TypeError(f"{field_name} 必须只包含 AttachmentRef")
    return result


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field_name} 必须是非空且无首尾空白的字符串")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{field_name} 不能包含控制字符")
    return value


def _message_id(value: object) -> str:
    result = _text(value, "message_id")
    if len(result) > 256:
        raise ValueError("message_id 长度必须在 1～256 字符")
    return result


def _content_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} 必须是 str")
    if any(ord(char) < 32 and char not in "\t\n\r" for char in value):
        raise ValueError(f"{field_name} 不能包含控制字符")
    return value


@dataclass(frozen=True, slots=True)
class ChannelInboundMessage:
    """Represent one provider text message without retaining mutable input state."""

    channel: str
    sender: str
    chat_id: str
    content: str
    timestamp: datetime
    metadata: Mapping[str, JsonValue]
    attachments: tuple[AttachmentRef, ...] = ()

    def __post_init__(self) -> None:
        _text(self.channel, "channel")
        _text(self.sender, "sender")
        _text(self.chat_id, "chat_id")
        _content_string(self.content, "content")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp 必须是 datetime")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp 必须是 timezone-aware datetime")
        object.__setattr__(self, "metadata", _freeze_json_mapping(self.metadata))
        object.__setattr__(
            self,
            "attachments",
            _attachment_refs(self.attachments, "attachments"),
        )


class InboundEnvelope(Protocol):
    """借用一次已接纳输入；Channels 独占实际 lease 和关闭状态。"""

    @property
    def message_id(self) -> str: ...

    @property
    def session_key(self) -> str: ...

    @property
    def message(self) -> ChannelInboundMessage: ...

    @property
    def closed(self) -> bool: ...

    @property
    def metadata(self) -> Mapping[str, JsonValue]: ...

    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class RawInbound:
    """Carry provider identity and a frozen text projection to Core admission."""

    message_id: str
    message: ChannelInboundMessage
    provider_identity: str | None = None
    recipient: str | None = None

    def __post_init__(self) -> None:
        _message_id(self.message_id)
        if not isinstance(self.message, ChannelInboundMessage):
            raise TypeError("message 必须是 ChannelInboundMessage")
        if self.provider_identity is not None:
            _text(self.provider_identity, "provider_identity")
        if self.recipient is not None:
            _text(self.recipient, "recipient")
        if (self.provider_identity is None) != (self.recipient is None):
            raise ValueError("provider_identity 与 recipient 必须同时提供")


MAX_IMAGE_FILE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_TOTAL_BYTES = 40 * 1024 * 1024
MAX_IMAGE_DATA_URI_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DATA_URI_TOTAL_BYTES = 16 * 1024 * 1024
MAX_IMAGE_EDGE = 4096
MAX_IMAGE_PIXELS = 40_000_000


def validate_image_attachment_budget(sizes: list[int]) -> None:
    """Bound raw image bytes across a model request, including retained history."""

    oversized = next((size for size in sizes if size > MAX_IMAGE_FILE_BYTES), None)
    if oversized is not None:
        raise ValueError(
            f"单张图片不能超过 {MAX_IMAGE_FILE_BYTES // 1024 // 1024}MB"
            f"（当前 {oversized / 1024 / 1024:.1f}MB）。"
        )
    total = sum(sizes)
    if total > MAX_IMAGE_TOTAL_BYTES:
        raise ValueError(
            f"模型请求中的图片（含历史消息）合计不能超过 "
            f"{MAX_IMAGE_TOTAL_BYTES // 1024 // 1024}MB"
            f"（当前 {total / 1024 / 1024:.1f}MB）。"
        )


def encode_image_bytes(raw: bytes) -> str:
    """从 Artifact 的已核验只读 bytes 构造有界请求图，不重新打开来源路径。"""
    # Pillow 只服务图片附件；首次编码时加载，缺失依赖在这里原样失败。
    from PIL import Image, ImageOps

    validate_image_attachment_budget([len(raw)])
    mime = detect_supported_image_mime(raw[:4096])
    if mime is None:
        raise ValueError("不支持的图片格式。仅支持 PNG、JPEG、GIF、BMP、WebP。")

    try:
        with Image.open(io.BytesIO(raw)) as image:
            _validate_image_pixels(image.width, image.height)
            image.verify()

        with Image.open(io.BytesIO(raw)) as image:
            _validate_image_pixels(image.width, image.height)
            image = ImageOps.exif_transpose(image)
            if image.mode not in ("RGB", "L"):
                canvas = Image.new("RGB", image.size, (255, 255, 255))
                alpha = image.getchannel("A") if "A" in image.getbands() else None
                canvas.paste(image.convert("RGB"), mask=alpha)
                image = canvas
            elif image.mode == "L":
                image = image.convert("RGB")

            raw_b64_len = _base64_encoded_size(len(raw))
            if max(image.size) > MAX_IMAGE_EDGE or raw_b64_len > MAX_IMAGE_DATA_URI_BYTES:
                image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))

            if raw_b64_len <= MAX_IMAGE_DATA_URI_BYTES and max(image.size) <= MAX_IMAGE_EDGE:
                buf = io.BytesIO()
                if mime == "image/jpeg":
                    image.save(buf, format="JPEG", quality=95, optimize=True)
                    clean_mime = "image/jpeg"
                else:
                    image.save(buf, format="PNG", optimize=True)
                    clean_mime = "image/png"
                clean_bytes = buf.getvalue()
                if _base64_encoded_size(len(clean_bytes)) <= MAX_IMAGE_DATA_URI_BYTES:
                    clean_b64 = base64.b64encode(clean_bytes).decode()
                    return f"data:{clean_mime};base64,{clean_b64}"

            compressed_b64_len = 0
            for quality in (85, 75, 65, 55, 45):
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=quality, optimize=True)
                candidate_bytes = buf.getvalue()
                compressed_b64_len = _base64_encoded_size(len(candidate_bytes))
                if compressed_b64_len <= MAX_IMAGE_DATA_URI_BYTES:
                    candidate_b64 = base64.b64encode(candidate_bytes).decode()
                    return f"data:image/jpeg;base64,{candidate_b64}"
    except ValueError:
        raise
    except Exception as exc:
        # 这里只解析内存里的不可信字节：Pillow 对损坏文件还会抛 SyntaxError 等，都是"解不开"。
        raise ValueError("图片文件无法解码或已损坏。请确认这是有效图片。") from exc

    raise ValueError(
        f"图片压缩后仍然过大（{compressed_b64_len / 1024 / 1024:.1f}MB base64），"
        f"上限为 {MAX_IMAGE_DATA_URI_BYTES / 1024 / 1024:.0f}MB。"
        "请继续压缩图片或裁剪到只包含需要分析的区域。"
    )


def _base64_encoded_size(size: int) -> int:
    """每 3 个输入字节编码为 4 个字符，末组不足时补齐。"""
    return ((size + 2) // 3) * 4


def _validate_image_pixels(width: int, height: int) -> None:
    """在像素解码前拒绝会显著放大内存的图片。"""

    pixels = width * height
    if pixels > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"图片像素过多（{width}×{height}），"
            f"上限为 {MAX_IMAGE_PIXELS // 1_000_000} 百万像素。"
            "请缩小图片或裁剪后重试。"
        )


@dataclass(frozen=True, slots=True)
class ToolDisplay:
    """聊天展示一次调用所需的身份与可选图标、显示名：工具名、注册它的插件；没有记录 owner 的旧 binding 为 None。
    label 是给人看的动作短语（例如"读取文件"），工具没声明时聊天退回显示工具名。"""

    name: str
    owner: str | None
    icon: Mapping[str, object] | None = None
    label: str | None = None


TOOL_DISPLAY = ServiceKey[Callable[[str], ToolDisplay]]("tools.display.v2")

WorkloadUrlLookup = Callable[[Context], Mapping[tuple[str, str], str]]
WORKLOAD_URLS = ServiceKey[WorkloadUrlLookup]("ui.workload_urls.v1")


class RequestTransport(Protocol):
    """动态 RPC 可使用的当前连接窄传输端口。"""

    connection_id: str


TransportCall = Callable[["BaseModel", RequestTransport], Awaitable[object]]


@dataclass(frozen=True, slots=True)
class RpcNames:
    """Gateway 保留方法的固定协议名称。"""

    initialize: str = "initialize"
    server_status: str = "server/status"
    session_create: str = "session/create"
    session_list: str = "session/list"
    message_read: str = "message/read"
    message_send: str = "message/send"
    session_follow: str = "session/follow"
    session_unfollow: str = "session/unfollow"
    plugin_install: str = "plugin/install"
    plugin_status: str = "plugin/status"
    plugin_update: str = "plugin/update"
    plugin_drain: str = "plugin/disable-and-drain"
    plugin_uninstall: str = "plugin/uninstall"


NAMES = RpcNames()


@dataclass(frozen=True)
class RpcMethod:
    """一个固定协议入口的参数边界与处理函数。"""

    params: type[BaseModel]
    call: Callable[[BaseModel], Awaitable[object]]
    call_with_transport: TransportCall | None = None

    @staticmethod
    def key(name: str) -> ServiceKey[RpcMethod]:
        """扩展方法不能替换 Gateway 保留入口。"""
        if not name or name.strip() != name:
            raise ValueError("RPC 方法名称必须非空且无首尾空白")
        if name in astuple(NAMES):
            raise ValueError(f"控制方法已经存在: {name}")
        return ServiceKey[RpcMethod]("gateway.rpc:" + name)

    async def invoke(self, params: BaseModel, transport: RequestTransport | None) -> object:
        if self.call_with_transport is not None:
            if transport is None:
                raise RuntimeError("动态 RPC 缺少 RequestTransport")
            return await self.call_with_transport(params, transport)
        return await self.call(params)
