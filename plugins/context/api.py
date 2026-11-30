from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from plugins.models.contract import ModelRequest
from plugins.ledger.contract import (
    CallRef,
    ContentPart,
    ContentReferences,
    Control,
    Message,
    Output,
    ToolCall,
    ToolResult,
)
from plugins.context.contract import MaterialData

# 已核对过的摘要覆盖元组：摘要记录不可变且每轮复用同一元组，同一对象不必每轮重扫上万条 ID。
# 持有元组本身（而非 id）防止回收后 id 复用；只保留最近几代。
_CHECKED_IDS: dict[int, tuple[str, ...]] = {}
_CHECKED_IDS_SIZE = 8


def _checked(ids: object) -> tuple[str, ...] | None:
    known = _CHECKED_IDS.get(id(ids))
    return known if known is ids else None


# 材料可能在多个文件线程里解码；超量时整表清空，避免并发淘汰同一键。
def _remember(ids: tuple[str, ...]) -> None:
    if len(_CHECKED_IDS) >= _CHECKED_IDS_SIZE:
        _CHECKED_IDS.clear()
    _CHECKED_IDS[id(ids)] = ids


# 同一代摘要的覆盖集合与声明位置：每轮组装都要查，按元组身份缓存，不必每轮重建上万项。
_COVERAGE: dict[int, tuple[tuple[str, ...], frozenset[str], Mapping[str, int]]] = {}


def summary_coverage(ids: tuple[str, ...]) -> tuple[frozenset[str], Mapping[str, int]]:
    known = _COVERAGE.get(id(ids))
    if known is not None and known[0] is ids:
        return known[1], known[2]
    entry = (ids, frozenset(ids), MappingProxyType({identity: index for index, identity in enumerate(ids)}))
    if len(_COVERAGE) >= _CHECKED_IDS_SIZE:
        _COVERAGE.clear()
    _COVERAGE[id(ids)] = entry
    return entry[1], entry[2]


def settled_prefixes(messages: Sequence[Message]) -> tuple[int, ...]:
    """返回工具已结算或被明确放弃的前缀长度；不伪造任何工具结果。"""
    pending: dict[CallRef, Message] = {}
    ends: list[int] = []
    for index, message in enumerate(messages):
        body = message.body
        if isinstance(body, Output):
            pending.update((CallRef(message.message_id, pos), message) for pos, part in enumerate(body.parts)
                           if isinstance(part, ToolCall))
        elif isinstance(body, ToolResult):
            _ = pending.pop(body.call_ref, None)
        elif isinstance(body, Control) and body.action == "abandon":
            pending = {ref: call for ref, call in pending.items()
                       if call.source != message.source or call.seq > body.through_seq}
        if not pending:
            ends.append(index + 1)
    return tuple(ends)


def check_summary(part: ContentPart) -> ContentReferences:
    """摘要使用记录只引用已固定的来源；内容 writer 不接受内联摘要。"""
    value = part.value
    if not isinstance(value, Mapping):
        raise ValueError("context.summary 必须是对象")
    value = cast(Mapping[str, object], value)
    if (set(value) != {"reference"} or not isinstance(value["reference"], str) or not value["reference"]):
        raise ValueError("context.summary 必须包含唯一的摘要 binding 引用")
    return ContentReferences(binding_ids=(value["reference"],))


def check_notice(part: ContentPart) -> ContentReferences:
    """上下文诊断是可见执行记录，不是用户输入或模型材料。"""
    if not isinstance(part.value, str) or not part.value.strip():
        raise ValueError("context.notice 必须是非空诊断正文")
    return ContentReferences()


def summary_indexes(snapshot: Sequence[Message], source_message_ids: tuple[str, ...]) -> tuple[int, ...]:
    """按真实身份核对摘要覆盖；允许跳过未覆盖消息，但不能重排、重复或引用不存在的消息。"""
    positions = {message.message_id: index for index, message in enumerate(snapshot)}
    if not source_message_ids or any(identity not in positions for identity in source_message_ids):
        raise ValueError("摘要来源缺少实际消息")
    indexes = tuple(positions[identity] for identity in source_message_ids)
    if any(left >= right for left, right in zip(indexes, indexes[1:], strict=False)):
        raise ValueError("摘要来源必须按实际消息顺序排列且不能重复")
    return indexes


@dataclass(frozen=True, slots=True)
class Summary:
    """摘要 owner 已持久发布的内容与精确覆盖范围。"""

    reference: str
    source_message_ids: tuple[str, ...]
    content: str

    def __post_init__(self) -> None:
        ids = tuple(self.source_message_ids)
        if not self.reference or not isinstance(self.reference, str):
            raise ValueError("摘要必须有持久来源引用")
        if _checked(ids) is None:
            if not ids or any(not isinstance(item, str) or not item for item in ids):
                raise ValueError("摘要必须声明覆盖的消息")
            if len(set(ids)) != len(ids):
                raise ValueError("摘要消息引用不能重复")
            _remember(ids)
        if not isinstance(self.content, str) or not self.content:
            raise ValueError("摘要正文不能为空")
        object.__setattr__(self, "source_message_ids", ids)


@dataclass(frozen=True, slots=True)
class Reminder:
    """一次请求中的具名文本；priority 只决定显示顺序，不授予权限。"""

    name: str
    text: str
    priority: int
    replay: bool = True
    # 贡献这条提醒的插件；由材料汇总按实际 owner 填写，只用于上下文构成统计。
    owner: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("提醒必须有稳定的局部名称")
        if not isinstance(self.owner, str):
            raise TypeError("提醒 owner 必须是字符串")
        if not isinstance(self.text, str):
            raise TypeError("提醒正文必须是字符串")
        if type(self.priority) is not int:
            raise TypeError("提醒 priority 必须是整数")
        if type(self.replay) is not bool:
            raise TypeError("提醒 replay 必须是 bool")


@dataclass(frozen=True, slots=True)
class Materials:
    """权限已由组合确定的 Prompt，以及保持低信任的检索材料。"""

    system_prompt: str
    reminders: tuple[Reminder, ...] = ()
    summary: Summary | None = None
    references: tuple[Mapping[str, object], ...] = ()
    notices: tuple[str, ...] = ()
    # system_prompt 按贡献材料拆开的 (材料名, 正文)；只用于上下文构成统计，拼接仍以 system_prompt 为准。
    prompt_sections: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.system_prompt, str):
            raise TypeError("system Prompt 必须是字符串")
        if any(len(item) != 2 or not all(isinstance(value, str) for value in item) for item in self.prompt_sections):
            raise TypeError("prompt_sections 必须是 (名称, 正文) 字符串对")
        if any(not isinstance(item, str) or not item.strip() for item in self.notices):
            raise ValueError("上下文诊断必须是非空正文")
        parts = tuple(self.reminders)
        if any(not isinstance(part, Reminder) for part in parts):
            raise TypeError("提醒必须是已校验的文本块")
        if self.summary is not None and not isinstance(self.summary, Summary):
            raise TypeError("摘要必须来自已发布的 Summary")
        references = tuple(self.references)
        normalized_references: list[Mapping[str, object]] = []
        for reference in references:
            if not isinstance(reference, Mapping) or any(
                not isinstance(key, str) for key in reference
            ):
                raise TypeError("引用必须是结构化映射")
            normalized_references.append(MappingProxyType(dict(reference)))
        object.__setattr__(self, "reminders", parts)
        object.__setattr__(self, "references", tuple(normalized_references))


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} 必须是字符串键对象")
    data = cast(Mapping[str, object], value)
    if any(not isinstance(key, str) for key in data):
        raise TypeError(f"{label} 必须是字符串键对象")
    return data


def _sequence(value: object, label: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} 必须是数组")
    return tuple(cast(Sequence[object], value))


def _reference(value: object) -> Mapping[str, object]:
    """保留引用的结构数据；引用字段的领域校验由 Content owner 完成。"""
    data = _object(value, "reference")
    return MappingProxyType(dict(data))


def _summary(value: object) -> Summary | None:
    if value is None:
        return None
    data = _object(value, "summary")
    if set(data) != {"reference", "source_message_ids", "content"}:
        raise ValueError("summary 字段无效")
    reference = data["reference"]
    content = data["content"]
    if not isinstance(reference, str) or not isinstance(content, str):
        raise TypeError("summary 的 reference/content 必须是字符串")
    raw_ids = data["source_message_ids"]
    source_ids = _checked(raw_ids)
    if source_ids is None:
        items = _sequence(raw_ids, "summary.source_message_ids")
        if any(not isinstance(item, str) for item in items):
            raise TypeError("summary.source_message_ids 必须是字符串数组")
        source_ids = cast(tuple[str, ...], items)
    return Summary(reference, source_ids, content)


def _reminder(value: object) -> Reminder:
    data = _object(value, "reminder")
    if not {"name", "text", "priority"} <= set(data) <= {"name", "text", "priority", "replay", "owner"}:
        raise ValueError("reminder 字段无效")
    name, text, priority = data["name"], data["text"], data["priority"]
    if not isinstance(name, str) or not isinstance(text, str) or type(priority) is not int:
        raise TypeError("reminder 的 name/text/priority 类型无效")
    replay = data.get("replay", True)
    if type(replay) is not bool:
        raise TypeError("reminder.replay 必须是 bool")
    owner = data.get("owner", "")
    if not isinstance(owner, str):
        raise TypeError("reminder.owner 必须是字符串")
    return Reminder(name, text, priority, replay, owner)


def decode_material(value: object) -> Materials:
    """在 Context 边界把 provider 的普通映射转换为内部材料值。"""
    data = _object(value, "materials")
    unknown = set(data) - {"system_prompt", "reminders", "summary", "references", "notices", "prompt_sections"}
    if unknown:
        raise ValueError(f"materials 包含未知字段: {sorted(unknown)}")
    prompt = data.get("system_prompt", "")
    if not isinstance(prompt, str):
        raise TypeError("materials.system_prompt 必须是字符串")
    reminders = tuple(_reminder(item) for item in _sequence(data.get("reminders", ()), "materials.reminders"))
    summary = _summary(data.get("summary"))
    references = tuple(_reference(item) for item in _sequence(data.get("references", ()), "materials.references"))
    notices = _sequence(data.get("notices", ()), "materials.notices")
    if any(not isinstance(item, str) for item in notices):
        raise TypeError("materials.notices 必须是字符串数组")
    sections = tuple(tuple(cast(Sequence[object], item)) for item in _sequence(data.get("prompt_sections", ()), "materials.prompt_sections"))
    if any(len(item) != 2 or not all(isinstance(value, str) for value in item) for item in sections):
        raise TypeError("materials.prompt_sections 必须是 [名称, 正文] 字符串对")
    return Materials(prompt, reminders, summary, references, cast(tuple[str, ...], notices),
                     cast(tuple[tuple[str, str], ...], sections))


def material_data(materials: Materials) -> MaterialData:
    """把内部材料投影成 reducer 能消费的普通映射。"""
    summary: Mapping[str, object] | None = None if materials.summary is None else {
        "reference": materials.summary.reference,
        "source_message_ids": materials.summary.source_message_ids,
        "content": materials.summary.content,
    }
    return {
        "system_prompt": materials.system_prompt,
        "reminders": tuple({"name": item.name, "text": item.text, "priority": item.priority,
                            **({"replay": False} if not item.replay else {}),
                            **({"owner": item.owner} if item.owner else {})} for item in materials.reminders),
        "summary": summary,
        "references": tuple(dict(item) for item in materials.references),
        **({"notices": materials.notices} if materials.notices else {}),
        **({"prompt_sections": materials.prompt_sections} if materials.prompt_sections else {}),
    }


def decode_summary(value: object) -> Summary | None:
    """在摘要 owner 返回边界创建并校验内部 Summary。"""
    return _summary(value)


class ContextOverflow(ValueError):
    def __init__(self, estimated_tokens: int, output_tokens: int, capacity: int,
                 *, request: ModelRequest):
        self.estimated_tokens = estimated_tokens
        self.output_tokens = output_tokens
        self.capacity = capacity
        self.request = request
        super().__init__(
            f"请求需要约 {estimated_tokens}+{output_tokens} tokens，容量 {capacity}"
        )
