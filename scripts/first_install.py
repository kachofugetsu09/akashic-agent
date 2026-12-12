"""首装使用官方 index 全部包，离线交付使用预取输入。升级和重启不重算首装组合。"""
from __future__ import annotations

import json
import os
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import cast

from agent.plugins.absorbed import read_absorbed
from agent.plugins.package_index import load_index
from scripts.akashic_release.extra import MARKETPLACE, offline_heads, preset_rows


def first_install_packages(*, source: Path, mode: str, repo: str, home: Path,
                           patch: Path, inputs: Path | None = None) -> tuple[str, ...]:
    """只在没有已提交 Root 时调用。预设外的包也要有持久行，否则下次启动会丢失。"""
    if inputs is None:
        index = load_index(repo, home)
        if index.note:
            raise RuntimeError(f"首装需要最新的官方索引（{index.note}）；请联网重试或提供 --extra-inputs")
        names = tuple(index.packages)
    else:
        names = tuple(sorted(offline_heads(inputs)))
    absorbed = read_absorbed(source)
    names = tuple(name for name in names if f"{name}@{MARKETPLACE}" not in absorbed)
    if not names:
        raise RuntimeError("首装没有找到可安装的官方插件，请检查官方索引或离线输入目录")
    preset = {str(row["plugin"]) for row in preset_rows(source, mode).values()}
    extra = [f"{name}@{MARKETPLACE}" for name in names if f"{name}@{MARKETPLACE}" not in preset]
    _write_patch(extra, patch)
    print(f"首次安装：{len(names)} 个官方插件", flush=True)
    return names


BLOCK_BEGIN = "# >>> akashic 首次安装"
BLOCK_NOTE = "（自动生成；首装完成前每次重跑会整块重写。要自定义请写在块外）"
BLOCK_END = "# <<< akashic 首次安装"


# 块里只允许首装会写的形状：`[rows."键"]` 表，每个只有 plugin（字符串）与 disabled（布尔）。
# 安装器在首装过程中会切换 disabled 或删行（前置条件不满足时），这些仍是合法的块；
# 其余内容（加了 config、字符串碎片等）说明块被别处改过或标记被误认，拒绝。
def _generated_shape(body: str) -> bool:
    try:
        parsed = tomllib.loads(body)
    except tomllib.TOMLDecodeError:
        return False
    rows = parsed.get("rows", {})
    return set(parsed) <= {"rows"} and isinstance(rows, dict) and all(
        isinstance(row, dict) and set(cast(dict[str, object], row)) <= {"plugin", "disabled"}
        and isinstance(cast(dict[str, object], row).get("plugin"), str)
        and isinstance(cast(dict[str, object], row).get("disabled", False), bool)
        for row in cast(dict[str, object], rows).values())


# 把文本按标记块切成 (块前, 块后)；没有块时整段是块前。标记必须整行一致。
# 标记缺一个、重复、次序反了，或块里有首装不会写的内容，就报错让人手工整理，不猜。
# 已知限制：有人把完整的生成块原样粘进 TOML 多行字符串时会被当成真块。
def _split_block(text: str, path: Path) -> tuple[str, str]:
    lines = text.splitlines(keepends=True)
    begins = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == BLOCK_BEGIN + BLOCK_NOTE]
    ends = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == BLOCK_END]
    if not begins and not ends:
        return text, ""
    if len(begins) != 1 or len(ends) != 1 or begins[0] > ends[0]:
        raise RuntimeError(f"{path} 里首次安装的标记块不完整或重复（需要恰好一对 '{BLOCK_BEGIN}' 与 '{BLOCK_END}'）；手工整理后重试")
    if not _generated_shape("".join(lines[begins[0] + 1:ends[0]])):
        raise RuntimeError(f"{path} 里首次安装的标记块含有首装不会写的内容；把你的设置移到块外、删除整个块后重试，首装没有改动这个文件")
    return "".join(lines[:begins[0]]), "".join(lines[ends[0] + 1:])


# 用户行优先，按行键和插件身份两者去重。所有包都在预设中时不生成空 patch。
def _write_patch(extra: list[str], patch: Path) -> None:
    existing = patch.read_text(encoding="utf-8") if patch.exists() else "schema_version = 1\n"
    before, after = _split_block(existing, patch)
    outside = before + after
    rows = cast(dict[str, dict[str, object]], tomllib.loads(outside).get("rows", {}))
    defined = set(rows) | {str(row["plugin"]) for row in rows.values()}
    wanted = [identity for identity in extra if identity not in defined]
    if wanted:
        body = "".join(f'\n[rows."{identity}"]\nplugin = "{identity}"\ndisabled = false\n' for identity in wanted)
        separator = "" if before.endswith("\n") else "\n"
        text = f"{before}{separator}{BLOCK_BEGIN}{BLOCK_NOTE}\n{body}{BLOCK_END}\n{after}"
    elif existing == outside:
        return
    else:
        text = outside if "rows" in tomllib.loads(outside) else outside + "\n[rows]\n"
    written = cast(dict[str, dict[str, object]], tomllib.loads(text)["rows"])
    if any(written.get(identity) != {"plugin": identity, "disabled": False} for identity in wanted):
        raise RuntimeError(f"{patch} 首装设置没有按预期生效；文件没有改动，请检查标记块")
    temporary = patch.with_name(patch.name + ".tmp")
    _ = temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, patch)


# 清理旧安装器遗留的首装意图与网页选包标记；不改已有用户的 patch。
def finish_first_install(state: Path, workspace: Path) -> None:
    (state / "first-install.json").unlink(missing_ok=True)
    (workspace / "runtime/first-install-pending.json").unlink(missing_ok=True)


# 把进度事件渲染成人话行（start 与 release 共用）：一次性取包、求依赖 wheel、逐包安装；不伪造下载条。
class Progress:
    """只显示真实事件：一次性取包、求依赖 wheel、逐包安装（开始时显示 (i/N) 正在安装，完成时补上耗时）；不伪造下载条。"""

    def __init__(self, total: int = 0) -> None:
        self.total = total
        self.count = 0

    def __call__(self, record: dict[str, object]) -> None:
        stage, status = record.get("stage"), record.get("status")
        seconds = float(cast(float, record.get("seconds", 0)))
        if stage == "extra.fetch_all" and status == "complete":
            self.total = int(cast(int, record.get("packages", 0)))
            print(f"  已取回 {self.total} 个扩展包（{seconds:.1f}s）", flush=True)
        elif stage == "extra.wheels" and status == "complete" and seconds >= 1:
            print(f"  已求解依赖 wheel：{record.get('plugin')}（{seconds:.0f}s）", flush=True)
        elif stage == "extra.install" and status == "started":
            self.count += 1
            print(f"  ({self.count}/{self.total or '?'}) 正在安装 {record.get('plugin')} …", end="", flush=True)
        elif stage == "extra.install" and status == "complete":
            print(f" 完成（{seconds:.1f}s）", flush=True)


# 一行子进程输出：是 release.timing 的开始/完成事件就交给 progress，并返回 True（不再原样打印）。
def relay_line(line: str, progress: Callable[[dict[str, object]], None]) -> bool:
    if not line.startswith("{"):
        return False
    try:
        record = json.loads(line)
    except ValueError:
        return False
    if isinstance(record, dict) and record.get("event") == "release.timing" and record.get("status") in ("started", "complete"):
        progress(cast(dict[str, object], record))
        return True
    return False
