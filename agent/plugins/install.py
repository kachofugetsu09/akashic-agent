from __future__ import annotations

import fcntl
import hashlib
import os
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import cast
from uuid import uuid4

from agent.plugin_composition.plugin_updates import PackageTarget
from agent.plugins.package_index import load_index
from agent.plugins.prerequisites import (
    PackageCheck, artifact_head, check_before_enable, describe, forget_plugin, installed_head,
    load_declared, load_disabled, unmet,
)
from agent.plugins.dependency_constraints import DependencyBatch, build_constraints
from agent.plugins.resources import ensure_resources
from agent.plugins.python_environment import (
    ENVIRONMENT_FILE, INPROCESS_KEY, OfflineWheels, PythonEnvironments, inprocess_runtime,
)
from agent.plugins.reload_journal import ReloadJournal
from agent.plugins.distribution_sources import (
    distribution_plugin_sources, orphaned_adoption_ids, read_distribution_adoption, release_orphaned_adoption,
)
from agent.plugins.extra_repo import git_env, is_official_repo, same_origin as same_origin
from agent.plugins.source_resolver import ResolvedPluginSource
from agent.plugins.files import sync_directory
from agent.plugins.input_preparation import check_plugin_source, read_initial_config

from agent.plugins.artifacts import (
    ArtifactPointers,
    read_pointers,
    relative_artifact_pointer,
    write_pointers,
)
from agent.plugins.manifest import (
    ensure_workspace_plugin_data_dir,
    installed_plugin_ids,
    validate_workspace_plugin_data_path,
    plugins_root,
    workspace_plugin_data_dir,
)
from agent.plugins.bundles import absorbed_plugin_ids, patch_rows, set_plugin_choice
from agent.plugins.selection import PluginSelection
from agent.plugins.static_manifest import (
    StaticPluginManifest,
    load_static_plugin_manifest,
)


@dataclass(frozen=True)
class InstallImages:
    revision: str
    images: tuple[str, ...]
    pointers: ArtifactPointers | None
    enabled: bool | None
    selected: str | None


class ImagesRequired(Exception):
    def __init__(self, plan: InstallImages):
        super().__init__("安装前须准备镜像")
        self.plan = plan


@dataclass(frozen=True)
class PluginInstallResult:
    plugin_name: str
    plugin_version: str
    marketplace: str
    installed_path: Path
    data_path: Path
    source_revision: str
    update_id: str = ""
    disabled_reason: str = ""


@dataclass
class _CacheActivation:
    result: PluginInstallResult
    plugin_base: Path
    previous_pointers: ArtifactPointers | None
    created_artifact: bool
    created_data_dir: bool
    journal: ReloadJournal

    def rollback(self) -> None:
        """撤销已发布 cache，并恢复发布前的可运行版本。"""

        # 1. 恢复发布前完整 pointer state；缺失状态也精确恢复。
        self.journal.rollback_updates(self.plugin_base.parents[2], update_id=self.result.update_id, error="install failed")

        # 2. 只删除本事务新建、且尚未被任何旧 pointer 引用的 artifact。
        target_root = self.result.installed_path
        if self.created_artifact and (target_root.exists() or target_root.is_symlink()):
            _remove_path(target_root)
        # 3. 安装未提交时不留下本事务新建的正式 plugin-data 空目录。
        if self.created_data_dir:
            _remove_created_data_dir(self.result.data_path)


def set_installed_plugin_enabled(
    plugin_id: str,
    *,
    enabled: bool,
    workspace: Path,
    plugins_home: Path | None = None,
) -> Path:
    """离线调用方持有维护锁与发布锁。先结算中断安装，再检查当前制品。"""
    home = plugins_home or plugins_root()
    _ = _split_installed_plugin_id(plugin_id)
    installed = set(installed_plugin_ids(home))
    distribution = os.environ.get("AKASHIC_PLUGIN_DISTRIBUTION")
    if distribution:
        installed.update(f"{source.plugin_name}@{source.marketplace}"
                         for source in distribution_plugin_sources(Path(distribution)))
    if plugin_id not in installed:
        raise ValueError(f"插件未安装: {plugin_id}")
    _ = ReloadJournal(workspace).settle_orphaned_installs(home, plugin_id=plugin_id)
    if enabled:
        check_before_enable(workspace, plugin_id, installed_head(home, plugin_id))
    return set_plugin_choice(workspace, plugin_id, enabled=enabled)


def finalize_uninstall_plugin(
    plugin_id: str,
    *,
    workspace: Path,
    plugins_home: Path | None = None,
) -> tuple[Path, Path]:
    """删除已禁用插件的 cache；保留停用选择和 workspace plugin-data。"""

    home = plugins_home or plugins_root()
    plugin_name, marketplace = _split_installed_plugin_id(plugin_id)
    # 卸载后包的前置条件声明与未启用原因不再有意义：一并清掉，重装时重新记。
    forget_plugin(workspace, plugin_id)
    cache_path = home / "cache" / marketplace / plugin_name
    data_path = workspace_plugin_data_dir(workspace, plugin_name, marketplace)
    if cache_path.exists():
        shutil.rmtree(cache_path)
    return cache_path, data_path


def _split_installed_plugin_id(plugin_id: str) -> tuple[str, str]:
    plugin_name, separator, marketplace = plugin_id.rpartition("@")
    if (
        not separator
        or not plugin_name
        or not marketplace
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", plugin_name) is None
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", marketplace) is None
    ):
        raise ValueError(f"无效的已安装插件 ID: {plugin_id}")
    return plugin_name, marketplace


def install_git_plugin(
    *,
    workspace: Path,
    source: str,
    marketplace: str,
    ref_name: str = "",
    sparse_paths: list[str] | None = None,
    plugins_home: Path | None = None,
    refresh_existing_artifact: bool = False,
    update_id: str | None = None,
    offline_wheels: OfflineWheels | None = None,
    reserved_ids: frozenset[str] = frozenset(),
    blocked_ids: frozenset[str] = frozenset(),
    takeover: frozenset[str] = frozenset(),
    reject_pending_migrations: bool = False,
    prepare_images: bool = False,
    ready: InstallImages | None = None,
    dependency_batch: DependencyBatch | None = None,
    package: PackageTarget | None = None,
) -> PluginInstallResult:
    home = (plugins_home or plugins_root()).resolve(strict=False)
    journal = ReloadJournal(workspace)
    # 发布锁保证此刻没有其他安装在途；遗留 armed 只能来自中断进程，按磁盘结算。
    _ = journal.settle_orphaned_installs(home)
    update_id = uuid4().hex if update_id is None else update_id
    if not isinstance(update_id, str) or not update_id or update_id.strip() != update_id:
        raise ValueError("插件更新 ID 必须是非空且无首尾空白的字符串")
    try:
        journal.update(update_id)
    except KeyError:
        pass
    else:
        raise RuntimeError("已有插件更新请求只能查询，不能重跑安装")
    _ = _validate_path_segment(marketplace, "marketplace")
    if not isinstance(source, str) or not source or source != source.strip():
        raise ValueError("插件 source 必须是非空且不含首尾空白的字符串")
    if not isinstance(ref_name, str):
        raise ValueError("插件 ref 必须是字符串")
    if ref_name != ref_name.strip():
        raise ValueError("插件 ref 不能包含首尾空白")
    if ref_name.startswith("-"):
        raise ValueError("插件 ref 不能以命令选项开头")
    sparse = sparse_paths or []
    if not all(
        isinstance(path, str) and path and path == path.strip() for path in sparse
    ):
        raise ValueError("插件 sparse path 必须是非空字符串")
    marketplace_root = home / "marketplaces" / marketplace
    cache_root = home / "cache" / marketplace
    _ensure_directory_tree(home, marketplace_root)
    _ensure_directory_tree(home, cache_root)

    # 1. 写 cache 前校验用户选择，避免坏配置把安装事务推到半路。
    choices = {row.plugin: not row.disabled for row in patch_rows(workspace)}
    with tempfile.TemporaryDirectory(
        dir=marketplace_root, prefix="clone-"
    ) as clone_dir:
        clone_root = Path(clone_dir)
        _clone_git_source(
            source=source,
            destination=clone_root,
            ref_name=ref_name,
            sparse_paths=sparse,
            plugins_home=home,
        )
        _validate_source_tree(clone_root)
        source_revision = _run_git(["rev-parse", "HEAD"], cwd=clone_root)
        if re.fullmatch(r"[0-9a-f]{40}", source_revision) is None:
            raise RuntimeError(f"插件 Git HEAD 无效: {source_revision}")
        static_manifest = load_static_plugin_manifest(clone_root)
        check_plugin_source(clone_root, enforce_drain_safety=True)
        _ = read_initial_config(clone_root)
        plugin_name = _validate_path_segment(static_manifest.name, "插件 name")
        if f"{plugin_name}@{marketplace}" in blocked_ids:
            raise RuntimeError(f"{plugin_name}@{marketplace} 正在换代或仍需清理，请查 plugin-status")
        # 已被 Core 吸收的身份不再作为外置插件安装：在写 cache、patch 和安装记录之前拒绝，与 pkg install 的说明一致。
        if (provider := absorbed_plugin_ids().get(f"{plugin_name}@{marketplace}")) is not None:
            raise ValueError(f"{plugin_name}@{marketplace} 已并入 Core 的 {provider} 插件，不再作为扩展包安装")
        _reject_takeover(
            workspace=workspace,
            plugin_id=f"{plugin_name}@{marketplace}",
            marketplace=marketplace,
            reserved_ids=reserved_ids,
            takeover=takeover,
            source=source,
            plugins_home=home,
        )
        plugin_id = f"{plugin_name}@{marketplace}"
        previous_enabled = choices.get(plugin_id)
        plan = None
        if package is not None or (prepare_images and (static_manifest.images or ready is not None)):
            plan = InstallImages(source_revision, static_manifest.images, read_pointers(cache_root / plugin_name),
                                 previous_enabled, _selected(workspace, plugin_id))
            if ready is not None and plan != ready:
                raise RuntimeError("镜像准备期间插件已变化，请重新安装")
        check = None
        if package is not None:
            if package.name != plugin_name or source_revision != ref_name:
                raise ValueError("包名或提交与实际安装制品不符")
            check = _check_package(package, source, home, workspace, source_revision)
        enabled = not (check and check.missing)
        if prepare_images and enabled and plan is not None and plan.images and ready is None:
            # 首轮只读。锁外拉取后重进同一提交，期间的升级、卸载或停用都不能被迟到结果覆盖。
            raise ImagesRequired(plan)
        # 部署清单的显式接管由发布器统一改写归属；普通安装在写 cache 前撤下同身份的孤立历史条目。
        if f"{plugin_name}@{marketplace}" not in takeover:
            _ = release_orphaned_adoption(workspace, home, f"{plugin_name}@{marketplace}")
        # 只有实例运行中的在线调用方要求拒绝；离线安装放行，新迁移由下次启动的 runner 执行。
        if reject_pending_migrations:
            _reject_pending_migrations(workspace, clone_root, plugin_name, marketplace)
        plugin_version = _validate_path_segment(
            static_manifest.version,
            "插件 version",
        )
        activation = _activate_plugin_version(
            plugin_name=plugin_name,
            plugin_version=plugin_version,
            static_manifest=static_manifest,
            marketplace=marketplace,
            clone_root=clone_root,
            cache_root=cache_root,
            data_root=workspace.resolve(strict=False) / "plugin-data",
            workspace=workspace,
            source_revision=source_revision,
            refresh_existing_artifact=refresh_existing_artifact,
            journal=journal, update_id=update_id,
            previous_enabled=previous_enabled,
            offline_wheels=offline_wheels,
            dependency_batch=dependency_batch,
            package=check,
            plan=plan,
        )
        try:
            # 2. 直接提交本次启停决定，禁止先启用再交给调用者纠正。
            _ = set_plugin_choice(workspace, plugin_id, enabled=enabled)
        except BaseException:
            activation.rollback()
            raise
        if check is not None:
            # 指针及选择已落地。后续写入异常保留 armed，按同一决定结算。
            check.apply(workspace, plugin_id)
        journal.commit_update(update_id)
    return activation.result


def _selected(workspace: Path, plugin_id: str) -> str | None:
    selection = PluginSelection(workspace)
    root = selection.read()
    if root is None:
        return None
    return next((ref for ref in selection.components(root)
                 if selection.read_input(ref)["plugin_id"] == plugin_id), None)


def _check_package(
    target: PackageTarget, source: str, home: Path, workspace: Path, head: str,
) -> PackageCheck | None:
    """宿主读取同一批固定索引。不能用回落的旧缓存决定新版本能否运行。"""
    if not target.index_ref:
        return None
    if not re.fullmatch("[0-9a-f]{40}", target.index_ref):
        raise ValueError("包索引需要固定提交")
    index = load_index(source, home, known_sha=target.index_ref)
    if index.note or index.sha != target.index_ref:
        raise RuntimeError("不能确认本次包索引的前置条件，已停止安装")
    entry = index.packages.get(target.name)
    if entry is None:
        return None
    if problem := load_declared(workspace)[1] or load_disabled(workspace)[1]:
        raise ValueError(f"前置条件记录损坏，无法安装：{problem}")
    return PackageCheck(head, entry.needs, tuple(unmet(entry.needs)))


# 官方来源的新制品带有未执行迁移时拒绝换代：在线实例不跑迁移，须走停机部署或启动。
def _reject_pending_migrations(workspace: Path, clone_root: Path, plugin_name: str, marketplace: str) -> None:
    from agent.migrations.runner import pending_artifact_migrations

    source = ResolvedPluginSource(clone_root, "installed", marketplace, plugin_name)
    pending = pending_artifact_migrations(workspace, source)
    if not pending:
        return None
    raise ValueError(
        f"{plugin_name}@{marketplace} 的目标版本带有待执行迁移 {', '.join(pending)}；"
        "在线安装不执行迁移，请停机后离线安装或走停机部署"
    )


# 把 artifact 的 origin 改成真实上游地址；artifact 内容摘要不含 .git，不影响身份。
# 地址按 same_origin 的口径写入（去首尾空白与末尾 /），pkg 才会把它判成同一来源。
def set_artifact_origin(artifact: Path, upstream: str) -> None:
    _ = _run_git(["remote", "set-url", "origin", "--", upstream.strip().rstrip("/")], cwd=artifact)


# 默认 preset 的身份不能被外置安装接管；只有 takeover 显式列出的 plugin_id，
# 或已是已安装来源的同源升级放行。
def _reject_takeover(
    *,
    workspace: Path,
    plugin_id: str,
    marketplace: str,
    reserved_ids: frozenset[str],
    takeover: frozenset[str],
    source: str,
    plugins_home: Path,
) -> None:
    # 1. 汇总调用方保留的身份、历史归属凭证里的身份和发行版当前自带的身份；孤立历史条目不再保留身份。
    reserved = set(reserved_ids)
    adoption = read_distribution_adoption(workspace)
    adopted: set[str] = set()
    if adoption is not None:
        adopted.update(row["plugin_id"] for row in cast(tuple[Mapping[str, str], ...], adoption["entries"]))
        adopted -= orphaned_adoption_ids(workspace, plugins_home, adoption)
    reserved.update(adopted)
    receipt_path = workspace / "runtime/distribution-install.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    configured = os.environ.get("AKASHIC_PLUGIN_DISTRIBUTION")
    if receipt is not None and configured:
        reserved.update(f"{item.plugin_name}@{item.marketplace}" for item in
                        distribution_plugin_sources(Path(configured)))
    # 2. 显式接管、同源升级，或官方仓库对未被选择身份的全新安装，跳过其余检查。
    if plugin_id in takeover or (plugin_id not in reserved and (
            is_same_source_upgrade(workspace, plugin_id, source)
            or is_official_fresh_install(workspace, plugin_id, source))):
        return
    # 3. 发行版回执：同 marketplace 拒绝；发行版自带或历史归属的身份拒绝。
    if receipt is not None and marketplace == receipt["marketplace"]:
        raise ValueError(f"外置插件不能接管内置数据身份: {plugin_id}; 请使用独立 marketplace")
    if plugin_id in reserved:
        raise ValueError(f"外置插件不能接管内置数据身份: {plugin_id}; 请使用独立身份并显式停用原实现")


# 同源升级：当前选择里该身份已是 installed 输入，且已装 artifact 的 origin 与本次来源相同。
# 调用方已确认该身份不在发行版自带与历史归属里；pkg 与安装器共用这一个判定。
def is_same_source_upgrade(workspace: Path, plugin_id: str, source: str) -> bool:
    selection = PluginSelection(workspace)
    if not selection.path.exists():
        return False
    reference = selection.read()
    if reference is None:
        return False
    for identity in selection.components(reference):
        record = selection.read_input(identity)
        if record["plugin_id"] == plugin_id and record["source_type"] == "installed":
            code = Path(cast(str, record["code"]))
            try:
                origin = _run_git(["config", "--get", "remote.origin.url"], cwd=code)
            except (RuntimeError, OSError):
                return False
            return same_origin(origin, source)
    return False


# 官方身份的全新安装：当前选择里没有该身份的任何输入（没有内置输入可被接管，也不是升级），
# 来源是配置的官方 extra 仓库。调用方已确认该身份不在发行版自带与历史归属里；pkg 与安装器共用。
def is_official_fresh_install(workspace: Path, plugin_id: str, source: str) -> bool:
    if not is_official_repo(source):
        return False
    selection = PluginSelection(workspace)
    if not selection.path.exists():
        return True
    reference = selection.read()
    if reference is None:
        return True
    return all(selection.read_input(identity)["plugin_id"] != plugin_id
               for identity in selection.components(reference))


# 来源地址比较：只去掉首尾空白和末尾斜杠，其余逐字比较。
# x 与 x.git 在本地路径和 HTTP 服务上都可以是两个不同的仓库，不做会改变含义的归一化。



def _clone_git_source(
    *,
    source: str,
    destination: Path,
    ref_name: str,
    sparse_paths: list[str],
    plugins_home: Path | None = None,
) -> None:
    if sparse_paths:
        _ = _run_git(
            [
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--",
                source,
                str(destination),
            ]
        )
        _ = _run_git(
            ["sparse-checkout", "set", "--", *sparse_paths],
            cwd=destination,
        )
        checkout_ref = _resolve_git_ref(ref_name or "HEAD", destination)
        _ = _run_git(
            ["checkout", "--detach", checkout_ref],
            cwd=destination,
        )
        return
    if re.fullmatch(r"[0-9a-f]{40}", ref_name) and fetch_sha_shallow(
        source, destination, ref_name, plugins_home=plugins_home
    ):
        return
    _ = _run_git(["clone", "--", source, str(destination)])
    if ref_name:
        checkout_ref = _resolve_git_ref(ref_name, destination)
        _ = _run_git(["checkout", "--detach", checkout_ref], cwd=destination)


# 共享裸仓库只按 origin 与 40 位 SHA 缓存对象，不替代 origin 地址；读写经同目录锁协调。
def _git_prefetch_paths(source: str, plugins_home: Path) -> tuple[Path, Path]:
    key = hashlib.sha256(source.strip().rstrip("/").encode("utf-8")).hexdigest()[:16]
    root = plugins_home.resolve(strict=False) / ".git-prefetch"
    return root / f"{key}.git", root / f"{key}.lock"


def _missing_commits(repo_dir: Path, shas: list[str]) -> list[str]:
    if not shas or not (repo_dir / "HEAD").is_file():
        return list(shas)
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "cat-file", "--batch-check=%(objecttype)"],
        input="".join(f"{sha}^{{commit}}\n" for sha in shas),
        capture_output=True, text=True, check=False,
        env=git_env(),
    )
    if result.returncode != 0:
        return list(shas)
    lines = result.stdout.splitlines()
    if len(lines) != len(shas):
        return list(shas)
    return [sha for sha, kind in zip(shas, lines, strict=False) if kind.strip() != "commit"]


# 批量安装前一次性预取全部 40 位 SHA 到共享裸仓库：把 N×2 次远程 fetch 压成 1 次；失败不阻断后续单包回退。
def prefetch_git_commits(
    source: str,
    shas: Iterable[str],
    *,
    plugins_home: Path | None = None,
) -> int:
    unique = list(dict.fromkeys(sha for sha in shas if re.fullmatch(r"[0-9a-f]{40}", sha)))
    if not unique:
        return 0
    home = (plugins_home or plugins_root()).resolve(strict=False)
    repo_dir, lock_path = _git_prefetch_paths(source, home)
    try:
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return 0
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            if not (repo_dir / "HEAD").is_file():
                repo_dir.mkdir(parents=True, exist_ok=True)
                _ = _run_git(["init", "--bare", "--quiet"], cwd=repo_dir)
                _ = _run_git(["config", "gc.auto", "0"], cwd=repo_dir)
            missing = _missing_commits(repo_dir, unique)
            if not missing:
                return 0
            try:
                # 1. 首选单次连接把全部目标提交一次拉齐（共享 packfile 与 delta 压缩）。
                _ = _run_git(
                    ["fetch", "--quiet", "--no-tags", "--depth", "1", "--", source, *missing],
                    cwd=repo_dir,
                )
                return len(missing) - len(_missing_commits(repo_dir, missing))
            except RuntimeError:
                pass
            # 2. 服务端拒绝单次多 SHA fetch 时，并发逐个拉取到独立临时仓再并入，失败的留给单包路径回退。
            def _fetch_one(sha: str) -> None:
                try:
                    _ = _run_git(
                        ["fetch", "--quiet", "--no-tags", "--depth", "1", "--", source, sha],
                        cwd=repo_dir,
                    )
                except RuntimeError:
                    return

            with ThreadPoolExecutor(max_workers=min(6, len(missing))) as pool:
                _ = list(pool.map(_fetch_one, missing))
            return len(missing) - len(_missing_commits(repo_dir, missing))
        except (OSError, RuntimeError):
            return 0
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _fetch_from_prefetch_cache(source: str, destination: Path, sha: str, plugins_home: Path | None) -> bool:
    home = (plugins_home or plugins_root()).resolve(strict=False)
    repo_dir, lock_path = _git_prefetch_paths(source, home)
    if not (repo_dir / "HEAD").is_file():
        return False
    try:
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            try:
                if _missing_commits(repo_dir, [sha]):
                    return False
                _ = _run_git(
                    ["fetch", "--quiet", "--no-tags", "--depth", "1", "--", str(repo_dir), sha],
                    cwd=destination,
                )
                return True
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except (OSError, RuntimeError):
        return False


# 按 40 位 SHA 浅取单个提交；优先命中本地预取缓存，未命中再向远端浅取；服务器不允许按 SHA 取时返回 False。
def fetch_sha_shallow(
    source: str,
    destination: Path,
    sha: str,
    *,
    plugins_home: Path | None = None,
) -> bool:
    # 1. 空仓库加 origin，让 origin.url 与完整克隆一致。
    _ = _run_git(["init", "--quiet"], cwd=destination)
    _ = _run_git(["remote", "add", "origin", "--", source], cwd=destination)
    fetched = _fetch_from_prefetch_cache(source, destination, sha, plugins_home)
    if not fetched:
        try:
            # 2. 只取这一个提交，深度 1。
            _ = _run_git(["fetch", "--quiet", "--no-tags", "--depth", "1", "origin", sha], cwd=destination)
        except RuntimeError:
            # 3. 服务器拒绝按 SHA 取：清空目录交给完整克隆路径。
            for child in destination.iterdir():
                _remove_path(child)
            return False
    _ = _run_git(["checkout", "--quiet", "--detach", sha], cwd=destination)
    return True


def _resolve_git_ref(ref_name: str, repository: Path) -> str:
    """将用户 ref 解析为 commit SHA，避免 checkout 参数歧义。"""

    candidates = [ref_name]
    if ref_name.startswith("refs/heads/"):
        candidates.append(f"refs/remotes/origin/{ref_name.removeprefix('refs/heads/')}")
    elif not ref_name.startswith("refs/remotes/origin/"):
        candidates.append(f"refs/remotes/origin/{ref_name}")
    last_error: RuntimeError | None = None
    for candidate in candidates:
        try:
            resolved = _run_git(
                [
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{candidate}^{{commit}}",
                ],
                cwd=repository,
            )
        except RuntimeError as error:
            last_error = error
            continue
        if resolved:
            return resolved
    raise RuntimeError(f"git ref 无法解析: {ref_name}") from last_error


def _activate_plugin_version(
    *,
    plugin_name: str,
    plugin_version: str,
    static_manifest: StaticPluginManifest,
    marketplace: str,
    clone_root: Path,
    cache_root: Path,
    data_root: Path,
    workspace: Path,
    source_revision: str,
    refresh_existing_artifact: bool,
    journal: ReloadJournal, update_id: str, previous_enabled: bool | None,
    offline_wheels: OfflineWheels | None,
    dependency_batch: DependencyBatch | None = None,
    package: PackageCheck | None = None,
    plan: InstallImages | None = None,
) -> _CacheActivation:
    """Prepare one immutable artifact and publish its direct install pointer."""

    # 1. 校验正式数据身份，但在依赖 staging 成功前不创建它。
    data_path = data_root / f"{plugin_name}-{marketplace}"
    validate_workspace_plugin_data_path(data_path, workspace)
    plugin_base = cache_root / plugin_name
    _ensure_directory(plugin_base)
    visible_versions = _cache_version_dirs(plugin_base)
    if visible_versions:
        paths = ", ".join(str(path) for path in visible_versions)
        raise ValueError(f"插件 cache 含不受支持的旧版可见目录: {paths}")
    previous_pointers = read_pointers(plugin_base)
    plugin_id = f"{plugin_name}@{marketplace}"
    if (
        previous_pointers is not None
        and previous_pointers.stable != previous_pointers.latest
    ):
        raise RuntimeError(f"插件有未决历史指针对，须先恢复: {plugin_name}@{marketplace}")
    artifacts_root = plugin_base / ".artifacts"
    _ensure_directory(artifacts_root)
    artifact_id = f"{plugin_version}-{source_revision[:16]}"
    base_target_root = artifacts_root / artifact_id
    target_root = (
        artifacts_root / f"{artifact_id}-restaged-{uuid4().hex[:16]}"
        if refresh_existing_artifact and base_target_root.exists()
        else base_target_root
    )
    if target_root.is_symlink():
        raise ValueError(f"插件 artifact 目标不能是符号链接: {target_root}")
    if target_root.exists() and not target_root.is_dir():
        raise ValueError(f"插件 artifact 目标不是目录: {target_root}")

    staging_root = Path(
        tempfile.mkdtemp(dir=cache_root, prefix=f".{plugin_name}-install-")
    )
    created_artifact = False
    created_data_dir = False
    armed = False
    try:
        # 2. 在不可发现的 staging 目录复制代码并准备依赖，旧版本保持可见
        _ = shutil.copytree(clone_root, staging_root, dirs_exist_ok=True)
        _prepare_static_python_runtimes(
            staging_root, static_manifest, workspace=workspace,
            offline_wheels=offline_wheels, dependency_batch=dependency_batch, plugins_home=cache_root.parents[1],
        )

        # 3. 先落完整 artifact，再原子切换 stable/latest 指针对。
        if target_root.exists():
            generated_runtime_roots = tuple(
                target_root / Path(runtime.requirements).parent / ".venv"
                for runtime in static_manifest.python
            )
            _validate_source_tree(
                target_root,
                generated_runtime_roots=generated_runtime_roots,
            )
            existing_revision = _run_git(["rev-parse", "HEAD"], cwd=target_root)
            if existing_revision != source_revision:
                raise RuntimeError(f"插件 artifact 身份冲突: {target_root}")
            if load_static_plugin_manifest(target_root).images != static_manifest.images:
                raise RuntimeError(f"插件 artifact 镜像声明已变化: {target_root}")
            environment_ref = staging_root / ENVIRONMENT_FILE
            previous_ref = target_root / ENVIRONMENT_FILE
            if environment_ref.exists() and (
                not previous_ref.is_file()
                or previous_ref.is_symlink()
                or previous_ref.read_bytes() != environment_ref.read_bytes()
            ):
                # 显式重装旧环境时发布新 artifact，失败仍可恢复完整旧 pointer。
                target_root = (
                    artifacts_root / f"{artifact_id}-runtime-{uuid4().hex[:16]}"
                )
                os.replace(staging_root, target_root)
                created_artifact = True
            else:
                _remove_path(staging_root)
        else:
            os.replace(staging_root, target_root)
            created_artifact = True
        created_data_dir = not data_path.exists()
        ensure_workspace_plugin_data_dir(data_path, workspace)
        installed = relative_artifact_pointer(plugin_base, target_root)
        # 新指针可见之前，先让代码目录与旧状态的恢复点耐久。
        _sync_artifact_tree(target_root)
        sync_directory(artifacts_root)
        sync_directory(plugin_base)
        if plan is not None and (
            artifact_head(target_root) != plan.revision or read_pointers(plugin_base) != plan.pointers
            or _selected(workspace, plugin_id) != plan.selected
            or {row.plugin: not row.disabled for row in patch_rows(workspace)}.get(plugin_id) != plan.enabled
        ):
            raise RuntimeError("前置条件检查期间制品、选择或启停意图已改变")
        journal.arm_update(
            update_id=update_id, plugin_id=plugin_id, plugin_base=plugin_base,
            previous=previous_pointers, candidate=installed, previous_enabled=previous_enabled, package=package,
        )
        armed = True
        _ = write_pointers(
            plugin_base,
            stable=installed,
            latest=installed,
        )
    except BaseException:
        if armed:
            journal.rollback_updates(plugin_base.parents[2], update_id=update_id, error="install failed")
        if created_artifact and (target_root.exists() or target_root.is_symlink()):
            _remove_path(target_root)
        if staging_root.exists() or staging_root.is_symlink():
            _remove_path(staging_root)
        if created_data_dir:
            _remove_created_data_dir(data_path)
        raise

    result = PluginInstallResult(
        plugin_name=plugin_name,
        plugin_version=plugin_version,
        marketplace=marketplace,
        installed_path=target_root,
        data_path=data_path,
        source_revision=source_revision,
        update_id=update_id,
        disabled_reason=describe(package.missing) if package and package.missing else "",
    )
    return _CacheActivation(
        result=result,
        plugin_base=plugin_base,
        previous_pointers=previous_pointers,
        created_artifact=created_artifact,
        created_data_dir=created_data_dir,
        journal=journal,
    )


def _sync_artifact_tree(root: Path) -> None:
    """先同步实际源码文件与目录，再允许指针指向它。"""
    for directory, _, files in os.walk(root, followlinks=False, topdown=False):
        current = Path(directory)
        for name in files:
            path = current / name
            if not path.is_symlink():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
        sync_directory(current)


def _remove_created_data_dir(path: Path) -> None:
    """Remove only an empty plugin-data directory owned by this transaction."""

    try:
        path.rmdir()
    except FileNotFoundError:
        return
    except OSError as error:
        raise RuntimeError(
            f"安装回滚无法删除新建 plugin-data 空目录: {path}"
        ) from error


def _cache_version_dirs(plugin_base: Path) -> list[Path]:
    """列出不能再参与安装或发布的旧版可见目录。"""

    result: list[Path] = []
    for child in sorted(plugin_base.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            raise ValueError(f"插件 cache 版本不能是符号链接: {child}")
        if not child.is_dir():
            raise ValueError(f"插件 cache 版本不是目录: {child}")
        result.append(child)
    return result


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if path.is_dir():
        shutil.rmtree(path)


def _ensure_directory(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"插件路径不能是符号链接: {path}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"插件路径不是目录: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _ensure_directory_tree(root: Path, path: Path) -> None:
    """在指定 root 内创建目录，并拒绝中间符号链接。"""

    root = root.resolve(strict=False)
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"插件路径越界: {path}") from error
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"插件路径不能穿过符号链接: {current}")
    _ensure_directory(path)


def _validate_path_segment(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is None
    ):
        raise ValueError(f"{label} 必须是安全的单一路径段")
    return value


def _validate_source_tree(
    root: Path,
    *,
    generated_runtime_roots: tuple[Path, ...] = (),
) -> None:
    """校验 Git source 链接，并跳过 Core 已生成的 runtime 内容。"""

    root = root.resolve(strict=True)
    # 1. lstat 所有文件和目录项，但不让 os.walk 跟随 source 链接
    for current, directories, filenames in os.walk(root, followlinks=False):
        for name in [*directories, *filenames]:
            path = Path(current) / name
            if any(
                path != runtime_root and path.is_relative_to(runtime_root)
                for runtime_root in generated_runtime_roots
            ):
                continue
            if not path.is_symlink():
                continue
            try:
                resolved = path.resolve(strict=True)
            except (FileNotFoundError, RuntimeError) as error:
                raise ValueError(f"插件 source 符号链接无效: {path}") from error
            if not resolved.is_relative_to(root):
                raise ValueError(f"插件 source 符号链接越界: {path} -> {resolved}")
            if resolved == root or path.parent.resolve(strict=True).is_relative_to(
                resolved
            ):
                raise ValueError(f"插件 source 符号链接形成循环: {path} -> {resolved}")


def _prepare_static_python_runtimes(
    plugin_root: Path,
    manifest: StaticPluginManifest,
    *,
    workspace: Path,
    offline_wheels: OfflineWheels | None = None,
    dependency_batch: DependencyBatch | None = None,
    plugins_home: Path | None = None,
) -> None:
    """在最终耐久路径准备环境；安装 cache 只保存不可变引用。"""
    environments = PythonEnvironments(workspace)
    refs: dict[str, str] = {}
    # 1. 显式声明的进程内依赖独立成环境，引用与子进程 runtime 记在同一份安装记录里。
    inprocess = inprocess_runtime(plugin_root)
    if inprocess is not None:
        # 约束只作用于进程内环境；临时约束文件在整个准备期间保持存在。离线（部署）与在线路径用同一份约束。
        with tempfile.TemporaryDirectory(prefix="akashic-constraints-") as scratch:
            constraints = build_constraints(workspace, manifest.name, environments, Path(scratch), dependency_batch, plugins_home)
            refs[INPROCESS_KEY] = environments.prepare(
                plugin_root, inprocess, constraints=constraints, offline_wheels=offline_wheels)
    # 2. 根与子目录 requirements.txt 的子进程 runtime，行为不变。
    if manifest.python:
        used_offline_wheels = False
        for runtime in manifest.python:
            requirements = (plugin_root / runtime.requirements).read_text(encoding="utf-8")
            if offline_wheels is not None and requirements.strip():
                refs[runtime.runtime_root] = environments.prepare(
                    plugin_root, runtime, offline_wheels=offline_wheels
                )
                used_offline_wheels = True
            else:
                refs[runtime.runtime_root] = environments.prepare(plugin_root, runtime)
        if offline_wheels is not None and not used_offline_wheels and inprocess is None:
            raise ValueError("没有非空 Python requirements，不能提供离线 wheel")
    # 3. 声明了资源（resources.json）的插件：取回并发布，引用记在同一份安装记录里；没有声明时不产生任何键。
    refs.update(ensure_resources(plugin_root, workspace))
    if refs:
        with (plugin_root / ENVIRONMENT_FILE).open("w") as stream:
            _ = stream.write(json.dumps(refs, sort_keys=True))
            stream.flush()
            os.fsync(stream.fileno())


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=git_env(),
    )
    if result.returncode == 0:
        return result.stdout.strip()
    raise RuntimeError(
        "git 命令失败: "
        + " ".join(args)
        + f"\nstdout:\n{result.stdout.strip()}\nstderr:\n{result.stderr.strip()}"
    )
