"""Read image-owned sources without changing installed artifacts or choices."""
from __future__ import annotations

import json
import os
import subprocess
import hashlib
import io
import tarfile
import tempfile
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from agent.plugins.artifacts import read_pointers, resolve_pointer
from agent.plugins.manifest import workspace_plugin_data_dir
from agent.plugins.source_resolver import ResolvedPluginSource, scan_plugin_sources
from agent.plugins.bundles import plugin_choices
from agent.plugins.installed_adoption import plan_installed_adoption
from agent.plugins.selection import PluginSelection, SelectionConflictError
from agent.plugins.static_manifest import load_static_plugin_manifest
from agent.plugins.files import encode_tree, tree_entries
from agent.plugins.python_environment import ENVIRONMENT_FILE


def _matches_receipt_tree(artifact: Path, revision: str) -> bool:
    """HEAD alone does not prove that the mutable legacy checkout is unchanged."""
    content = subprocess.check_output(["git", "-C", str(artifact), "archive", revision])
    with tempfile.TemporaryDirectory(prefix="akashic-receipt-source-") as directory:
        root = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(content)) as archive:
            archive.extractall(root, filter="data")
        exclude = frozenset({".venv", "node_modules", ENVIRONMENT_FILE})
        return hashlib.sha256(encode_tree(tree_entries(root, exclude=exclude))).digest() == hashlib.sha256(
            encode_tree(tree_entries(artifact, exclude=exclude))).digest()


@dataclass(frozen=True)
class DistributionSources:
    sources: tuple[ResolvedPluginSource, ...] = ()
    ignored_installed_roots: frozenset[Path] = frozenset()
    legacy_ids: frozenset[str] = frozenset()
    root: Path | None = None


def is_distribution_owned(record: Mapping[str, object]) -> bool:
    """发行版归属由已提交选择声明，不从下一镜像的相同路径推断。"""
    if "distribution_source" not in record:
        return False
    commit = record["distribution_source"]
    plugin_id = record.get("plugin_id")
    if (record.get("source_type") != "builtin" or not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or not isinstance(plugin_id, str) or plugin_id.count("@") != 1):
        raise ValueError("invalid distribution source descriptor")
    return True


def is_distribution_input(record: Mapping[str, object], code: Path) -> bool:
    """运行与复用输入时仍须核对实际代码的发行版身份。"""
    if not is_distribution_owned(record):
        return False
    commit = record["distribution_source"]
    provenance = json.loads((code / ".akashic-source.json").read_text())
    if provenance.get("commit") != commit:
        raise ValueError("distribution selection/source provenance mismatch")
    return True


def read_distribution_adoption(workspace: Path) -> Mapping[str, object] | None:
    """只读取当前 Root 引用的历史归属凭证，孤立凭证文件不生效。"""
    selection = PluginSelection(workspace)
    root = selection.read() if selection.path.exists() else None
    if root is None:
        return None
    record = selection.adoption()
    if record is None:
        return None
    check_distribution_adoption_format(record)
    return record


def check_distribution_adoption_format(record: Mapping[str, object]) -> None:
    """在部署清单和选择文件边界校验转换凭证的完整结构。"""
    fields = {"schema_version", "base_root_ref", "plan_sha256", "distribution_source_commit", "entries"}
    if set(record) != fields or type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("历史归属凭证格式无效")
    for key, length in (("base_root_ref", 64), ("plan_sha256", 64), ("distribution_source_commit", 40)):
        value = record[key]
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{%d}" % length, value) is None:
            raise ValueError(f"历史归属凭证身份无效: {key}")
    entries = record["entries"]
    if not isinstance(entries, (list, tuple)) or not entries:
        raise ValueError("历史归属转换必须列出精确输入")
    seen: set[str] = set()
    fields = {"plugin_id", "component_ref", "artifact_pointer", "source_revision", "code_sha256",
              "manifest_digest", "data_dir", "source_commit", "source_path", "evidence_sha256"}
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != fields:
            raise ValueError("历史归属转换条目格式无效")
        plugin_id = entry["plugin_id"]
        if (not isinstance(plugin_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*@[A-Za-z0-9][A-Za-z0-9._-]*", plugin_id) is None
            or plugin_id in seen):
            raise ValueError("历史归属转换插件身份重复或无效")
        seen.add(plugin_id)
        for key in fields - {"plugin_id", "artifact_pointer", "data_dir", "source_path"}:
            value = entry[key]
            length = 40 if key in {"source_revision", "source_commit"} else 64
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{%d}" % length, value) is None:
                raise ValueError(f"历史归属转换摘要无效: {plugin_id}/{key}")
        pointer = entry["artifact_pointer"]
        if not isinstance(pointer, str) or re.fullmatch(r"\.artifacts/[A-Za-z0-9][A-Za-z0-9._-]*", pointer) is None:
            raise ValueError(f"历史归属 artifact pointer 无效: {plugin_id}")
        if not isinstance(entry["data_dir"], str):
            raise ValueError(f"历史归属 data_dir 无效: {plugin_id}")
        source_path = entry["source_path"]
        if (not isinstance(source_path, str) or not source_path.startswith("plugins/")
            or "\\" in source_path or "\x00" in source_path
            or any(part in {"", ".", ".."} for part in source_path.split("/"))):
            raise ValueError(f"历史归属 source_path 无效: {plugin_id}")


# 去掉指定插件的归属条目；条目清空时整条凭证置空，其余条目原样保留。
def adoption_without(adoption: Mapping[str, object] | None, plugin_id: str) -> Mapping[str, object] | None:
    if adoption is None:
        return None
    entries = cast(Sequence[Mapping[str, object]], adoption["entries"])
    kept = tuple(item for item in entries if item["plugin_id"] != plugin_id)
    if len(kept) == len(entries):
        return adoption
    return {**adoption, "entries": kept} if kept else None


# 早期卸载已删掉整个 cache、且不在当前选择中的历史归属条目不再保护任何东西：
# 启动核对与安装接管判断共用这一口径，避免一处放行、另一处仍按残留身份拒绝。
def orphaned_adoption_ids(
    workspace: Path, plugins_home: Path, record: Mapping[str, object],
) -> frozenset[str]:
    selection = PluginSelection(workspace)
    current = selection.read()
    selected = (set() if current is None else
                {cast(str, selection.read_input(ref)["plugin_id"]) for ref in selection.components(current)})
    orphans: set[str] = set()
    for row in cast(tuple[Mapping[str, str], ...], record["entries"]):
        plugin_id = row["plugin_id"]
        name, marketplace = plugin_id.split("@")
        if plugin_id not in selected and not (plugins_home / "cache" / marketplace / name).exists():
            orphans.add(plugin_id)
    return frozenset(orphans)


# 重新安装孤立历史条目的身份时撤下该条目：新安装的 cache 会让它不再"孤立"，
# 留着就会因指针与旧记录不符阻断下次启动。只动这一条，CAS 防并发改写。
def release_orphaned_adoption(workspace: Path, plugins_home: Path, plugin_id: str) -> bool:
    selection = PluginSelection(workspace)
    if not selection.path.exists():
        return False
    current = selection.read()
    adoption = selection.adoption()
    if current is None or adoption is None:
        return False
    if plugin_id not in orphaned_adoption_ids(workspace, plugins_home, adoption):
        return False
    _ = selection.commit(
        tuple(selection.components(current)), expected_ref=current,
        distribution_adoption=adoption_without(adoption, plugin_id), replace_adoption=True,
    )
    return True


def _adopted_distribution_roots(
    workspace: Path, plugins_home: Path, record: Mapping[str, object], *, preparing: bool,
    replacing_distribution: bool = False,
) -> tuple[set[Path], set[str]]:
    """核对已批准的旧输入；任何 cache、选择或数据身份漂移都停止转换。"""
    check_distribution_adoption_format(record)
    selection = PluginSelection(workspace)
    current = selection.read()
    if preparing and current != record["base_root_ref"]:
        raise SelectionConflictError("历史归属转换 Root 基线已变化")
    assert current is not None
    components = selection.components(current)
    inputs = {ref: selection.read_input(ref) for ref in components}
    selected = {cast(str, item["plugin_id"]): item for item in inputs.values()}
    base_data = [item["data_dir"] for item in inputs.values()]
    ignored: set[Path] = set()
    historical: set[str] = set()
    orphans = frozenset() if preparing else orphaned_adoption_ids(workspace, plugins_home, record)
    # 1. 逐项绑定原选择与已核验 artifact；不按插件名或 provenance 单独推断归属。
    for row in cast(tuple[Mapping[str, str], ...], record["entries"]):
        plugin_id = row["plugin_id"]
        name, marketplace = plugin_id.split("@")
        data = workspace_plugin_data_dir(workspace, name, marketplace)
        if (row["data_dir"] != data.relative_to(workspace).as_posix()
            or data.resolve() != data or not data.is_dir()):
            raise SelectionConflictError(f"历史归属数据身份不符: {plugin_id}")
        if any(item["data_dir"] == row["data_dir"] and item["plugin_id"] != plugin_id
               for item in inputs.values()):
            raise SelectionConflictError(f"历史归属数据被其它插件占用: {plugin_id}")
        old = inputs.get(row["component_ref"])
        if preparing and (old is None or old["plugin_id"] != plugin_id
                          or old["source_type"] != "installed" or old["data_dir"] != row["data_dir"]
                          or base_data.count(row["data_dir"]) != 1):
            raise SelectionConflictError(f"历史归属当前选择不符: {plugin_id}")
        base = plugins_home / "cache" / marketplace / name
        if any(path.is_symlink() for path in (plugins_home / "cache", base.parent, base)):
            raise SelectionConflictError(f"历史归属 cache 路径包含链接: {plugin_id}")
        if not preparing and plugin_id in orphans:
            continue
        # stable 必须等于 latest，下面的 manifest 读取即是唯一目标的内容校验。
        pointers = read_pointers(base, validate_content=False)
        if (pointers is None or pointers.stable != pointers.latest
            or pointers.stable.path != row["artifact_pointer"]):
            raise SelectionConflictError(f"历史归属 cache pointer 已变化: {plugin_id}")
        artifact = resolve_pointer(base, pointers.stable, validate_content=False)
        assert artifact is not None
        identity = load_static_plugin_manifest(artifact)
        revision = _head_revision(artifact)
        code = hashlib.sha256(encode_tree(tree_entries(
            artifact, exclude=frozenset({".venv", "node_modules", ENVIRONMENT_FILE}),
        ))).hexdigest()
        provenance = json.loads((artifact / ".akashic-source.json").read_text())
        if (identity.name != name or identity.identity_digest != row["manifest_digest"]
            or revision != row["source_revision"] or code != row["code_sha256"]
            or provenance != {"commit": row["source_commit"], "path": row["source_path"]}):
            raise SelectionConflictError(f"历史归属 cache 内容已变化: {plugin_id}")
        # 2. 提交后只能是普通发行版输入或未加载；退役/停用也不释放原数据身份。
        active = selected.get(plugin_id)
        if active is not None:
            if preparing:
                valid_source = active == old
            elif replacing_distribution:
                valid_source = is_distribution_owned(active)
            else:
                valid_source = is_distribution_input(active, Path(cast(str, active["code"])).resolve(strict=True))
            if not valid_source or active["data_dir"] != row["data_dir"]:
                raise SelectionConflictError(f"历史归属已被其它选择占用: {plugin_id}")
        ignored.add(artifact)
        historical.add(plugin_id)
    return ignored, historical


# 已安装制品是 detached checkout：HEAD 直接是提交号时不起 git 子进程，其余形态仍交给 git。
def _head_revision(artifact: Path) -> str:
    try:
        head = (artifact / ".git" / "HEAD").read_text().strip()
    except OSError:
        head = ""
    if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", head) is not None:
        return head
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(artifact), "rev-parse", "HEAD"], text=True,
    ).strip()


def distribution_sources(
    workspace: Path, plugins_home: Path, distribution: Path | None = None,
    *, adoption: Mapping[str, object] | None = None, replacing_distribution: bool = False,
) -> DistributionSources:
    """The immutable first receipt proves old cache ownership, never current choice."""
    if distribution is None:
        configured = os.environ.get("AKASHIC_PLUGIN_DISTRIBUTION")
        if not configured:
            return DistributionSources()
        distribution = Path(configured)
    distribution = distribution.resolve(strict=True)
    receipt_path = workspace / "runtime/distribution-install.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    ignored: set[Path] = set()
    legacy: set[str] = set()
    committed_adoption = read_distribution_adoption(workspace)
    if adoption is not None and committed_adoption is not None:
        raise SelectionConflictError("历史归属已经转换，不能再次转换")
    proof = adoption if adoption is not None else committed_adoption
    if proof is not None:
        adopted_roots, adopted_ids = _adopted_distribution_roots(
            workspace, plugins_home, proof, preparing=adoption is not None,
            replacing_distribution=replacing_distribution,
        )
        ignored.update(adopted_roots)
        legacy.update(adopted_ids)
    for row in receipt.get("installed", []):
        plugin_id = f'{row["name"]}@{row["marketplace"]}'
        base = plugins_home / "cache" / row["marketplace"] / row["name"]
        pointers = read_pointers(base)
        if pointers is None or pointers.stable.path is None:
            continue
        if pointers.stable != pointers.latest:
            raise RuntimeError(f"unsettled installed pointers: {plugin_id}")
        artifact = resolve_pointer(base, pointers.stable, validate_content=False)
        if artifact is None or artifact != Path(row["installed_path"]):
            continue
        provenance_path = artifact / ".akashic-source.json"
        if not provenance_path.is_file():
            continue
        provenance = json.loads(provenance_path.read_text())
        revision = _head_revision(artifact)
        if (revision == row["source_revision"]
            and provenance.get("commit") == receipt["distribution_source_commit"]
            and isinstance(provenance.get("path"), str)
            and provenance["path"].startswith("plugins/")
            and load_static_plugin_manifest(artifact).name == row["name"]
            and _matches_receipt_tree(artifact, revision)):
            ignored.add(artifact)
            legacy.add(plugin_id)
    sources = distribution_plugin_sources(distribution)
    return DistributionSources(sources, frozenset(ignored), frozenset(legacy), distribution)


def distribution_plugin_sources(distribution: Path) -> tuple[ResolvedPluginSource, ...]:
    """读取发行版全部内置来源；迁移范围不受启停选择影响。"""
    report = json.loads((distribution / "distribution.json").read_text())
    marketplace = report["marketplace"]
    sources = []
    for row in report["plugins"]:
        name = row["name"]
        root = distribution / "sources" / name
        identity = load_static_plugin_manifest(root)
        if identity.name != name:
            raise ValueError(f"distribution source identity mismatch: {name}")
        digest = distribution / "wheels" / f"{name}.sha256"
        sources.append(ResolvedPluginSource(
            plugin_root=root, source_type="builtin", marketplace=marketplace,
            plugin_name=name, static_manifest=identity,
            wheel_tree_sha256=digest.read_text().strip() if digest.exists() else "",
            distribution_source=report["source_commit"],
        ))
    return tuple(sources)


def distribution_migration_sources(
    workspace: Path, plugins_home: Path, distribution: Path | None = None,
    *, adoption: Mapping[str, object] | None = None, replacing_distribution: bool = False,
) -> tuple[ResolvedPluginSource, ...]:
    """只把归属明确的内置数据目录交给当前发行版的 Yoyo。"""
    if distribution is None:
        configured = os.environ.get("AKASHIC_PLUGIN_DISTRIBUTION")
        if not configured:
            return ()
        distribution = Path(configured)
    available = distribution_sources(workspace, plugins_home, distribution, adoption=adoption,
                                     replacing_distribution=replacing_distribution)
    sources = distribution_plugin_sources(distribution)
    by_id = {f"{source.plugin_name}@{source.marketplace}": source for source in sources}
    legacy_codes: dict[str, str] = {}
    # 1. 同 ID 外置安装与内置共用 data root，停用也不能证明其数据归内置。
    for plugin_id, source in by_id.items():
        base = plugins_home / "cache" / source.marketplace / source.plugin_name
        pointers = read_pointers(base)
        if pointers is None or pointers.stable.path is None:
            continue
        artifact = resolve_pointer(base, pointers.stable)
        if artifact not in available.ignored_installed_roots:
            raise SelectionConflictError(f"内置与外置共用数据身份，停止迁移: {plugin_id}; 替代插件须使用独立身份")
        assert artifact is not None
        legacy_codes[plugin_id] = hashlib.sha256(encode_tree(tree_entries(
            artifact, exclude=frozenset({".venv", "node_modules", ENVIRONMENT_FILE}),
        ))).hexdigest()
    # 2. cache 丢失也不抹掉已选外置来源的身份，旧内置只按精确来源证据接管。
    selection = PluginSelection(workspace)
    root = selection.read() if selection.path.exists() else None
    if root is not None:
        for ref in selection.components(root):
            record = selection.read_input(ref)
            plugin_id = cast(str, record["plugin_id"])
            if plugin_id not in by_id:
                continue
            owned = (is_distribution_owned(record) if replacing_distribution else
                     is_distribution_input(record, Path(cast(str, record["code"])).resolve(strict=True)))
            if (owned
                or (plugin_id in available.legacy_ids and hashlib.sha256(encode_tree(tree_entries(Path(cast(str, record["code"])), exclude=frozenset({".venv", "node_modules", ENVIRONMENT_FILE})))).hexdigest() == legacy_codes.get(plugin_id))):
                continue
            raise SelectionConflictError(f"已选外置输入占用内置数据身份，停止迁移: {plugin_id}")
    return sources


# 发行版声明的 marketplace；迁出的插件沿用它做身份命名空间，也是迁移可信的唯一判据。
def distribution_marketplace(distribution: Path) -> str:
    return cast(str, json.loads((distribution / "distribution.json").read_text())["marketplace"])


# 启动时运行时将采用的官方已装插件代码（与 Manager 同一份采用规则）；迁移因此读到新制品而非选择里的旧代码。
def official_installed_sources(
    workspace: Path, plugins_home: Path, distribution: Path, available: DistributionSources,
    *, exclude_ids: frozenset[str] = frozenset(),
) -> tuple[ResolvedPluginSource, ...]:
    # 1. 与 Manager 相同的输入：当前选择、制品扫描结果和启停选择；发行版来源由调用方按其阶段的语义给出。
    selection = PluginSelection(workspace)
    root = selection.read() if selection.path.exists() else None
    scan = scan_plugin_sources(
        installed_cache_root=plugins_home / "cache", fixed_sources=available.sources,
        ignored_installed_roots=available.ignored_installed_roots,
    )
    records = () if root is None else tuple((ref, selection.read_input(ref)) for ref in selection.components(root))
    steps = plan_installed_adoption(
        records,
        {f"{item.plugin_name}@{item.marketplace}": item.plugin_root
         for item in scan.sources if item.source_type == "installed"},
        plugin_choices(workspace, distribution),
        frozenset(item.source_root for item in scan.failures
                  if item.source_type == "installed" and item.phase == "identity"),
    )
    # 2. 只取官方 marketplace、不与发行版或本次替换目标重名、会有代码可读的已装输入。
    marketplace = distribution_marketplace(distribution)
    builtin_ids = {f"{item.plugin_name}@{item.marketplace}" for item in available.sources}
    result: list[ResolvedPluginSource] = []
    for step in steps:
        name, _, owner = step.plugin_id.partition("@")
        if (step.code is None or not step.installed or owner != marketplace
                or step.plugin_id in builtin_ids | exclude_ids):
            continue
        result.append(ResolvedPluginSource(step.code, "installed", owner, name, load_static_plugin_manifest(step.code)))
    # 3. 迁移不受启停与选择裁剪：cache 当前指针上的其余官方已装制品（停用、未入选择）也要迁移。
    covered = {f"{item.plugin_name}@{item.marketplace}" for item in result}
    for item in scan.sources:
        plugin_id = f"{item.plugin_name}@{item.marketplace}"
        if (item.source_type == "installed" and item.marketplace == marketplace
                and plugin_id not in covered | builtin_ids | exclude_ids):
            result.append(item)
    return tuple(result)
