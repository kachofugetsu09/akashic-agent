from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import importlib.util
import logging
import os
import secrets
import stat
import sys
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import Context as TaskContext
from pathlib import Path
from typing import Literal, TypeVar, cast
from uuid import uuid4

from core.common.file_io import run_file_io
from utils.timing import measure, report

from agent.plugins.execution import (
    CodeOwner,
    ExecutionAccess,
)
from agent.plugin_composition import (
    CompositionRoot,
    FiberState,
    PluginRuntime,
)
from agent.plugin_composition.config_input import CONFIG_INPUT, load_config, save_config, config_bytes, config_refs, _credential_path
from agent.plugin_composition.context import Fiber, OwnerCallDrainTimeout, drain_deadline
from agent.plugin_composition.endpoints import GUARD_PROTOCOL, EndpointPlanWriter
from agent.plugin_composition.credentials import CredentialClients
from agent.plugin_composition.model import (
    resolve_declared_workspace_file,
    resolve_declared_workspace_root,
)
from agent.plugin_composition.plugin_updates import (
    PackageTarget,
    UpdateChanges,
    UpdateStatus,
)
from agent.plugin_composition.tasks import PluginTasks
from agent.plugins._operation import (
    AcceptedFuture,
    ManagerOperation,
    OperationBusyError,
    OperationTimeoutError,
    complete_critical as _complete_critical,
    current_operation,
    observe_operation,
    run_operation,
)
from agent.plugin_composition.config_input import decode_config, encode_config
from agent.plugins.bundles import absorbed_plugin_ids
from agent.plugins.artifacts import read_pointers
from agent.plugins.channel_credentials import CoreProviderClientFactory
from agent.plugins.prerequisites import (
    CONTROLLER_TIMEOUT_S, ImagePullBusy, check_before_enable, describe, ensure_images, installed_head, load_disabled, parse_needs, unmet,
)
from agent.plugins.composable import ComposablePlugin
from agent.plugins.generation import PluginGeneration
from agent.plugins.handoff import Handoff, HandoffResult, reserve_retirement
from agent.plugins.host import (
    check_host_dependencies as check_host_dependencies,
    provide_host_services as provide_host_services,
)
from agent.plugins.importer import FreshPluginImporter
from agent.plugins.public_contracts import public_contracts
from agent.plugins.input_preparation import (
    PLUGIN_INPUT_API,
    PluginInitialConfigError,
    SOURCE_EXCLUDED_NAMES,
    _resolve_plugin_data_dir,
    _resolve_plugin_id,
    _source_revision,
    source_revisions,
    prepare_plugin_input,
    read_initial_config,
)
from agent.plugins.install import (
    _split_installed_plugin_id,
    finalize_uninstall_plugin,
    ImagesRequired,
    InstallImages,
    install_git_plugin,
)
from agent.plugins.manifest import (
    ensure_workspace_plugin_data_dir,
    installed_plugin_ids,
    plugins_root,
    validate_workspace_plugin_data_path,
    workspace_plugin_data_dir,
)
from agent.plugins.bundles import plugin_choices, preset_plugin_ids, set_plugin_choice
from agent.plugins.distribution_sources import DistributionSources, adoption_without
from agent.plugins.dependency_paths import DependencyEnvironmentError, dependency_paths, root_environment, site_packages
from agent.plugins.python_environment import PythonEnvironments
from agent.plugins.update_rollback import UpdateRollback
from agent.plugins.reload_journal import (
    GenerationCleanupPending,
    RecoveryActionName,
    RecoveryTarget,
    ReloadJournal,
    ReloadPhase,
    ReloadRecoveryAction,
)
from agent.plugins.scope import CleanupFailure, PluginScope
from agent.plugins.distribution_sources import is_distribution_input
from agent.plugins.installed_adoption import plan_installed_adoption
from agent.plugins.resources import resource_resolvers
from agent.plugins.selection import PluginSelection, SelectionConflictError
from agent.plugins.source_resolver import (
    PluginSourceFailure,
    ResolvedPluginSource,
    _iter_declared_plugin_roots,
    _iter_installed_plugin_roots,
    scan_plugin_sources,
)
from agent.plugins.static_manifest import (
    PluginSourceCompileError,
    PluginSourceContentError,
    command_python_runtime,
    load_static_plugin_manifest,
    materialize_command,
    source_error_details,
)
from agent.restart import RestartGate, RestartRejectedError

logger = logging.getLogger(__name__)
U = TypeVar("U")


def _reject_retired_owner_recovery(action: ReloadRecoveryAction) -> None:
    """拒绝仍依赖已删除 owner 的旧恢复记录，不伪造恢复完成。"""

    resource = action.failure_resource or ""
    retired = {"activity-publication", "plugin-skill-projection"}.intersection({
        item.strip() for item in resource.split(",") if item.strip()
    })
    retired.update(
        item.strip() for item in resource.split(",")
        if item.strip().startswith(("channel-binding:", "channel-generation:"))
        or item.strip() == "channel-publication"
    )
    if not retired:
        return
    raise RuntimeError(
        "runtime recovery blocked: durable action retains retired "
        f"{sorted(retired)} owner; migrate or resolve it manually before "
        f"recovery (tx={action.tx_id}, plugin={action.plugin_id}, "
        f"resource={resource!r}); journal remains pending"
    )


class PluginManager:
    # 应用预算覆盖实际输入准备、受影响分支挂载与恢复；
    # 用于截断挂起操作，不能按交互请求的延迟设定。
    POST_PUBLISH_TIMEOUT_SECONDS = 300.0
    # 冷启动还须归档全部安装输入并挂载完整组合，规模随安装数增长。
    BOOT_COMMIT_TIMEOUT_SECONDS = 7200.0
    # 新操作等前一个操作退出的上限（对标 DSH 插件写锁的等待）；超过就报出占用者，本次没有开始、可以重试。
    ADMISSION_WAIT_SECONDS = 120.0

    def __init__(
        self,
        plugin_dirs: list[Path],
        *,
        workspace: Path,
        installed_cache_root: Path | None = None,
        source_failures: tuple[PluginSourceFailure, ...] = (),
        distribution: DistributionSources = DistributionSources(),
        restart_gate: RestartGate | None = None,
        host_ready: Callable[[], bool] | None = None,
    ) -> None:
        self._dirs = plugin_dirs
        self._distribution = distribution
        self._workspace = workspace
        self._selection = PluginSelection(workspace)
        self._python_environments = PythonEnvironments(workspace)
        self._update_watchers: dict[asyncio.Event, tuple[set[str], set[str]] | None] = {}
        self._plugin_tasks = PluginTasks()
        self._installed_cache_root = installed_cache_root
        self._source_failures: dict[str, PluginSourceFailure] = {
            _source_failure_key(failure): failure
            for failure in source_failures
        }
        self._cleanup_failures: list[CleanupFailure] = []
        # watch_revision 的廉价指纹门控：只有磁盘元数据指纹变化才重做完整发现。
        self._watch_fingerprint: bytes | None = None
        self._watch_result: dict[str, str] = {}
        self._watch_root_map: dict[str, str] = {}
        # Failed Root builds retain their module and data owners until cleanup succeeds.
        self._building_roots: dict[CompositionRoot, tuple[PluginGeneration, ...]] = {}
        self._operation: ManagerOperation | None = None
        # 按到达顺序排队进入操作；持有者在 _start_operation 返回前释放，不跨操作执行期持有。
        self._admission = asyncio.Lock()
        self._stopping = False
        self._image_lock = asyncio.Lock()
        self._pulls: dict[tuple[str, ...], asyncio.Task[None]] = {}
        self._draining_generations: dict[str, list[PluginGeneration]] = {}
        # 后台续接不持操作槽。旧代可在等待时继续服务，真正排空仍由同一个 Fiber 负责。
        self._handoffs: dict[str, Handoff] = {}
        # 近期诊断不保留 Fiber、Task 或异常对象。安装失败的耐久事实归原 update_id。
        self._last_handoffs: dict[str, HandoffResult] = {}
        # 只索引当前选择中尚待核对恢复的输入。结果始终读 journal。
        self._failed_inputs: set[str] = set()
        # The formal local runtime has one Root and one live generation owner map.
        self._live_root: CompositionRoot | None = None
        self._plan_writer: EndpointPlanWriter | None = None
        self._active_generations: dict[str, PluginGeneration] = {}
        self._live_execution_access: ExecutionAccess | None = None
        self._live_credentials: CredentialClients | None = None
        self._fresh_importer = FreshPluginImporter()
        # PluginManager 也可以由嵌入式/测试 host 直接构造；该 host 仍需一
        # 次性的 boot identity，不能退回固定的 unmanaged marker。
        self._host_ready = host_ready
        self._host_boot_id = restart_gate.boot_id if restart_gate is not None else uuid4().hex
        self._restart_gate = restart_gate or RestartGate(boot_id=self._host_boot_id, supervised=False)
        self._reload_journal = ReloadJournal(workspace)

    def _require_operation_idle(self) -> None:
        if self._stopping:
            raise RuntimeError("PluginManager 已停止接纳操作；只能显式重试 terminate")
        if self._operation is not None and not self._operation.task.done():
            raise OperationBusyError("PluginManager busy：原操作和资源尚未退出")

    async def wait_idle(self) -> None:
        """只等待已有操作物理退出，不取消或接纳新操作。"""
        operation = self._operation
        if operation is not None:
            await asyncio.shield(operation.task)
        for handoff in tuple(self._handoffs.values()):
            if self._restart_gate.accepting:
                await handoff.join_ready()

    def _check_operation_commit(self) -> ManagerOperation:
        """耐久提交前同步调用；检查到实际同步提交之间不得 await。

        返回同一操作 owner；耐久写入确认成功后将 committed 设为选中的实际 ref。
        线程写入结果未定时须保留线程任务并停止接纳，不能先宣称回滚。
        """
        operation = current_operation.get()
        if operation is None or operation is not self._operation or operation.task.done():
            raise RuntimeError("插件提交不属于当前 Manager 操作")
        if operation.task.cancelling():
            operation.revoke(cancel=False)
        if self._stopping or operation.revoked:
            raise asyncio.CancelledError("插件操作提交许可已撤销")
        if asyncio.get_running_loop().time() >= operation.deadline:
            operation.revoke(cancel=False)
            raise OperationTimeoutError(operation)
        return operation

    def _operation_can_continue(self) -> bool:
        """仅查询当前许可；被撤销的操作不能自动恢复或开放接纳。"""
        operation = current_operation.get()
        return (
            operation is not None and operation is self._operation
            and not operation.task.done() and not self._stopping and not operation.revoked
            and not operation.task.cancelling()
            and asyncio.get_running_loop().time() < operation.deadline
        )

    def _operation_finished(self, operation: ManagerOperation) -> None:
        """观察迟到错误但保留实际 task，供显式 retry/terminate 查询。"""
        task = operation.task
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.error("插件操作结束但失败: %s", error)
                if operation.accepted is not None and not operation.accepted.done():
                    operation.accepted.set_exception(error)
            elif operation.accepted is not None and not operation.accepted.done():
                operation.accepted.set_exception(RuntimeError("插件更新操作结束但未到达 accepted"))
        elif operation.accepted is not None and not operation.accepted.done():
            operation.accepted.set_exception(RuntimeError("插件更新操作被取消，未到达 accepted"))
        if operation.accepted is not None and operation.accepted.done():
            # Background owner futures must be consumed even when the caller disconnected.
            if not operation.accepted.cancelled():
                _ = operation.accepted.exception()
        self._notify_updates(operation.update_id)

    def _revoke_operation(self, operation: ManagerOperation) -> None:
        """截止时结束 accepted 等待，再撤销迟到提交许可。"""
        operation.settle_accepted(OperationTimeoutError(operation))
        operation.revoke()

    # 排队等前一个插件操作退出：多个会话同时安装、启停、改配置时依次进行，不再立即拒绝。
    # 等到上限仍未轮到就报出占用者；进入后到 _start_operation 之间只做同步准备。
    @asynccontextmanager
    async def _admitted(self, label: str) -> AsyncIterator[None]:
        # 操作自己的任务里再发起操作只会等到超时，直接拒绝。只看仍在运行的操作：操作期间创建的
        # 长驻任务（如启动加载时起的 Gateway 服务）会继承上下文里的操作，它结束后不能再算"内部"。
        current = self._operation
        if current is not None and not current.task.done() and current_operation.get() is current:
            raise OperationBusyError(f"{label}不能在插件操作内部发起")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.ADMISSION_WAIT_SECONDS
        try:
            await asyncio.wait_for(self._admission.acquire(), self.ADMISSION_WAIT_SECONDS)
        except TimeoutError:
            raise OperationBusyError(self._busy_text(label)) from None
        try:
            current = self._operation
            if current is not None and not current.task.done():
                _ = await asyncio.wait({current.task}, timeout=max(0.0, deadline - loop.time()))
                if not current.task.done():
                    raise OperationBusyError(self._busy_text(label))
            # 排队期间可能已开始停机或关闭准入：出队后、任何写入之前再检查一次。
            self._restart_gate.check_open()
            self._require_operation_idle()
            yield
        finally:
            self._admission.release()

    # 排队超时的说明：谁占着，以及是否在等旧版本排空（排空要等别的会话里进行中的调用结束）。
    def _busy_text(self, label: str) -> str:
        current = self._operation
        holder = "另一个插件操作" if current is None or not current.label else f"“{current.label}”"
        draining = sorted(plugin_id for plugin_id, items in self._draining_generations.items() if items)
        waiting = f"，它还在等这些插件的旧版本排空（要等用到它们的调用结束）: {', '.join(draining)}" if draining else ""
        return (f"{label}没有开始：排队 {self.ADMISSION_WAIT_SECONDS:g} 秒后{holder}仍在进行{waiting}。"
                "本次没有做任何改动，可以稍后重试")

    def _start_operation(
        self, work: Callable[[], Awaitable[U]], *, label: str = "", background: bool = False,
        commit_timeout: float | None = None, update_id: str | None = None,
        accepted: AcceptedFuture | None = None, resuming: bool = False,
    ) -> ManagerOperation:
        """Start one finite operation whose task retains cleanup ownership."""
        self._restart_gate.check_open()
        self._require_operation_idle()
        if commit_timeout is None:
            commit_timeout = self.POST_PUBLISH_TIMEOUT_SECONDS
        loop = asyncio.get_running_loop()
        operation = ManagerOperation(
            loop.time() + commit_timeout, update_id=update_id, accepted=accepted, label=label, resuming=resuming,
        )
        self._operation = operation

        operation.task = asyncio.create_task(
            run_operation(operation, work), name="plugin-manager-operation",
            context=TaskContext() if background else None,
        )
        operation.task.add_done_callback(lambda _: self._operation_finished(operation))
        timer = loop.call_at(operation.deadline, self._revoke_operation, operation)
        operation.task.add_done_callback(lambda _: timer.cancel())
        return operation

    async def _run_operation(
        self, work: Callable[[], Awaitable[U]], *, label: str,
        commit_timeout: float | None = None,
    ) -> U:
        """公开入口有限观察同一任务；退出观察不释放仍在工作的 owner。"""
        async with self._admitted(label):
            operation = self._start_operation(
                work, label=label, background=True, commit_timeout=commit_timeout,
            )
        return cast(U, await self._observe(operation))

    async def _observe(self, operation: ManagerOperation) -> object:
        try:
            return await observe_operation(operation, deadline=operation.deadline)
        finally:
            if operation.revoked:
                self._revoke_operation(operation)


    @property
    def cleanup_failures(self) -> list[CleanupFailure]:
        return list(self._cleanup_failures)

    @property
    def live_root(self) -> CompositionRoot | None:
        """Expose the existing formal Root for read-only recovery routing."""

        return self._live_root

    def generation(self, plugin_id: str) -> PluginGeneration | None:
        return self._active_generations.get(plugin_id)

    @property
    def installed_plugins_home(self) -> Path:
        return _plugins_home(self._installed_cache_root)


    @property
    def reload_journal(self) -> ReloadJournal:
        return self._reload_journal

    def watch_revision(self) -> dict[str, str]:
        """分别记录每个输入的磁盘变化，不把一次选择变更扩成全量更新。"""
        manifest = plugin_choices(self._workspace, self._distribution.root)
        if self._watch_fingerprint is not None and self._watch_probe(manifest) == self._watch_fingerprint:
            return dict(self._watch_result)
        revisions: dict[str, bytes] = {}
        computed: dict[str, bytes] = {}
        root_map: dict[str, str] = {}
        mods, failures = self._discover_modules(
            record_source_failures=False,
        )
        for failure in failures:
            identity = failure.plugin_id or f"source:{failure.source_type}:{failure.source_root}"
            revisions[identity] = _source_metadata_revision(failure.source_root)
            root = str(failure.source_root.resolve(strict=False))
            computed[root] = revisions[identity]
            root_map[root] = ""
        for mod in mods:
            plugin_id = _resolve_plugin_id(mod)
            plugin_dir = Path(mod["plugin_root"])
            data_dir = _resolve_plugin_data_dir(
                mod["name"],
                mod,
                self._workspace,
            )
            revisions[plugin_id] = (
                _source_metadata_revision(plugin_dir)
                + _path_metadata(data_dir / CONFIG_INPUT)
            )
            root = str(plugin_dir.resolve(strict=False))
            computed[root] = revisions[plugin_id]
            root_map[root] = str(data_dir)
        result = {
            plugin_id: hashlib.sha256(
                revisions.get(plugin_id, b"source:missing")
                + str(manifest.get(plugin_id, "@" not in plugin_id)).encode()
            ).hexdigest()
            for plugin_id in revisions.keys() | manifest.keys()
        }
        # 发现会跳过禁用与重名的 builtin 源，不把它们写进 root_map；
        # 把它们记为无数据目录，后续探测才能稳定命中指纹。
        # 这类源的启用变化经 manifest 与禁用集合指纹覆盖，不依赖 data_dir。
        for root in self._watch_roots():
            if root not in computed:
                root_map[root] = ""
                computed[root] = _source_metadata_revision(Path(root))
        # Use the same source and config bytes for the result and its cache key.
        fingerprint = self._watch_probe(manifest, computed)
        self._watch_root_map = root_map
        self._watch_fingerprint = fingerprint
        self._watch_result = result
        return result

    def _watch_roots(self) -> set[str]:
        """探测枚举的源码根：已安装缓存、分发源与声明目录，与完整发现同源。"""
        roots: set[str] = set()
        if self._installed_cache_root is not None:
            for source in _iter_installed_plugin_roots(
                self._installed_cache_root,
                load_manifests=False,
            ):
                if source.plugin_root in self._distribution.ignored_installed_roots:
                    continue
                roots.add(str(source.plugin_root.resolve(strict=False)))
        for source in self._distribution.sources:
            roots.add(str(source.plugin_root.resolve(strict=False)))
        for plugin_dirs_root in self._dirs:
            for plugin_root in _iter_declared_plugin_roots(plugin_dirs_root):
                roots.add(str(plugin_root.resolve(strict=False)))
        return roots

    def _watch_probe(
        self,
        manifest: Mapping[str, object],
        computed: Mapping[str, bytes] | None = None,
    ) -> bytes:
        """枚举源码根并按元数据指纹判定是否必须重做完整发现。

        指纹与结果摘要使用同一套检测输入（目录枚举 + 逐文件元数据 +
        data_dir 配置 + bundle patch），未变化时完整发现的结果必然相同。
        """
        digest = hashlib.sha256()
        digest.update(repr(sorted(manifest.items())).encode())
        digest.update(
            repr(sorted(str(path) for path in self._distribution.ignored_installed_roots)).encode()
        )
        for root in sorted(self._watch_roots() if computed is None else computed):
            digest.update(root.encode())
            if computed is not None:
                digest.update(computed[root])
                continue
            digest.update(_source_metadata_revision(Path(root)))
            data_dir = self._watch_root_map.get(root, "")
            if data_dir:
                digest.update(_path_metadata(Path(data_dir) / CONFIG_INPUT))
        return digest.digest()

    def watch_targets(self) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        """事件监听目标：（递归监听的源码树与容器，单独监听的选择/配置文件）。

        容器目录覆盖已安装插件与其指针的增删；配置文件按文件目标监听，
        数据目录内的运行时写入不产生事件。
        """
        trees: list[Path] = []
        if self._installed_cache_root is not None:
            trees.append(self._installed_cache_root)
        trees.extend(source.plugin_root for source in self._distribution.sources)
        trees.extend(self._dirs)
        files = [
            Path(data_dir) / CONFIG_INPUT
            for data_dir in self._watch_root_map.values()
            if data_dir
        ]
        files.append(self._workspace / "bundle.patch.toml")
        return tuple(trees), tuple(files)

    # 扫描所有 plugin_dirs，返回可加载的插件描述列表
    def discover(
        self,
        *,
        record_source_failures: bool = True,
    ) -> list[dict[str, str]]:
        mods, _failures = self._discover_modules(
            record_source_failures=record_source_failures,
        )
        return mods

    def _discover_modules(
        self,
        *,
        record_source_failures: bool,
    ) -> tuple[list[dict[str, str]], tuple[PluginSourceFailure, ...]]:
        mods: list[dict[str, str]] = []
        seen_names: set[str] = set()
        scan = scan_plugin_sources(
            self._dirs,
            installed_cache_root=self._installed_cache_root,
            fixed_sources=self._distribution.sources,
            ignored_installed_roots=self._distribution.ignored_installed_roots,
        )
        if record_source_failures:
            self._remember_source_failures(scan.failures)
        sources: list[ResolvedPluginSource] = []
        for source in scan.sources:
            name = source.plugin_name
            if not name:
                raise RuntimeError(
                    f"source scan 未提供已验证 plugin id: {source.plugin_root}"
                )
            if source.source_type == "installed" and f"{name}@{source.marketplace}" in absorbed_plugin_ids(self._distribution.root):
                logger.warning("插件 %s@%s 已并入 Core，跳过发现", name, source.marketplace)
                continue
            if name in seen_names and source.source_type == "builtin":
                logger.warning("插件名重复，跳过: %s (%s)", name, source.plugin_root)
                continue
            seen_names.add(name)
            sources.append(source)
        # 已安装 API 包括停用实现；同名未采用的内置源码不参与登记。
        public_contracts.register(sources)
        for source in sources:
            name = source.plugin_name
            module_path = source.plugin_root / "plugin.py"
            mods.append(
                {
                    "name": name,
                    "plugin_root": str(source.plugin_root),
                    "module_path": str(module_path),
                    "manifest_digest": (
                        source.static_manifest.identity_digest
                        if source.static_manifest is not None
                        else ""
                    ),
                    "ingress_guard": "true" if source.static_manifest is not None and source.static_manifest.ingress_guard else "false",
                    "marketplace": source.marketplace,
                    "source_type": source.source_type,
                    **({"distribution_source": source.distribution_source, "wheel_tree_sha256": source.wheel_tree_sha256}
                       if source in self._distribution.sources else {}),
                }
            )
        return mods, scan.failures

    def _remember_source_failures(
        self, failures: tuple[PluginSourceFailure, ...],
    ) -> None:
        for failure in failures:
            self._source_failures[_source_failure_key(failure)] = failure

    def _clear_source_failure(self, mod: Mapping[str, str]) -> None:
        source_root = Path(mod["plugin_root"]).resolve(strict=False)
        source_type = cast(Literal["builtin", "installed"], mod["source_type"])
        self._source_failures.pop(
            _source_failure_key_for_root(source_root, source_type), None,
        )

    def _source_failure_for_error(
        self,
        mod: Mapping[str, str],
        error: BaseException,
        *,
        phase: str,
        plugin_id: str | None,
    ) -> PluginSourceFailure:
        if isinstance(error, PluginSourceContentError):
            error_type, error_text = source_error_details(error)
        else:
            error_type, error_text = type(error).__name__, str(error) or type(error).__name__
        return PluginSourceFailure(
            source_root=Path(mod["plugin_root"]).resolve(strict=False),
            source_type=cast(Literal["builtin", "installed"], mod["source_type"]),
            phase=phase,
            error_type=error_type,
            error_text=error_text,
            plugin_id=plugin_id,
        )

    async def _prepare_one_with_source_diagnostics(
        self,
        mod: dict[str, str],
    ) -> PluginGeneration | None:
        try:
            generation = await self._prepare_one(
                mod,
            )
        except PluginSourceCompileError as error:
            self._remember_source_failures((self._source_failure_for_error(
                mod, error, phase="compile", plugin_id=_resolve_plugin_id(mod),
            ),))
            return None
        except PluginSourceContentError as error:
            self._remember_source_failures((self._source_failure_for_error(
                mod, error, phase="identity", plugin_id=None,
            ),))
            return None
        if generation is not None:
            self._clear_source_failure(mod)
        return generation

    def _source_root_hint(
        self, plugin_id: str, active: PluginGeneration | None,
    ) -> Path | None:
        if active is None:
            return None
        source_root = active.plugin_dir.resolve(strict=False)
        code_root = active.code_dir.resolve(strict=False)
        if source_root == code_root:
            return None
        return source_root

    def _remember_missing_source(
        self, plugin_id: str, active: PluginGeneration | None,
    ) -> None:
        source_root = self._source_root_hint(plugin_id, active)
        if source_root is None:
            return
        source_type = (
            active.source_type if active is not None else
            ("installed" if "@" in plugin_id else "builtin")
        )
        failure = PluginSourceFailure(
            source_root=source_root,
            source_type=cast(Literal["builtin", "installed"], source_type),
            phase="source",
            error_type="SourceUnavailable",
            error_text="插件源码目录暂时不可用；selection 未改变",
            plugin_id=plugin_id,
        )
        key = _source_failure_key(failure)
        if key not in self._source_failures:
            self._source_failures[key] = failure

    async def load_all(self) -> None:
        await self._run_operation(
            self._load_all, label="启动时加载插件", commit_timeout=self.BOOT_COMMIT_TIMEOUT_SECONDS,
        )

    async def _load_all(self) -> None:
        """从唯一完整选择启动；null 只允许首次固定安装输入。"""
        with measure("plugins.discover"):
            discovered = self.discover()
        self._recover_config_updates()
        for update_id, plugin_id, outcome in self._reload_journal.settle_orphaned_installs(self.installed_plugins_home):
            logger.warning("启动按磁盘指针结算中断安装: %s %s -> %s", update_id, plugin_id, outcome)
        selection_ref = self._selection.read()
        if self._live_root is not None:
            raise RuntimeError("load_all 不能重复启动正式 Root")
        self._check_operation_commit()
        self._plugin_tasks.start()
        recovery = self._reload_journal.pending_recovery()
        receipts = await self._prepare_boot_runtime_recovery(tuple(
            action for action in recovery
            if action.runtime_owner_boot_id is not None
            or action.action in {"retry_generation_cleanup", "retry_runtime_recovery"}
        ))
        for action in recovery:
            receipt = receipts.get(action.tx_id)
            if (receipt and action.runtime_owner_boot_id is not None and
                    self._reload_journal.settle_exited_generation(action, action.runtime_owner_boot_id, receipt)):
                continue
            intent = self._reload_journal.selection_candidate(action.tx_id)
            committed = self._selection.transition_committed(*intent) if intent is not None else None
            self._reload_journal.settle_boot(action, committed=committed, cleanup_receipt=receipt)
        if selection_ref is not None:
            with measure("plugins.adopt"):
                selection_ref = await self._adopt_installed_inputs(selection_ref, discovered)
            components = self._selection_components(selection_ref)
            # A broken enabled guard still closes ingress even if its source could not form an input.
            choices = plugin_choices(self._workspace, self._distribution.root)
            guard_required = any(mod["ingress_guard"] == "true" and choices.get(_resolve_plugin_id(mod), False)
                                 for mod in discovered)
            await self._load_live_initial(components, expected_ref=selection_ref, guard_required=guard_required)
            return
        enabled = plugin_choices(self._workspace, self._distribution.root)
        selected = tuple(
            mod for mod in discovered
            if enabled.get(_resolve_plugin_id(mod), "@" not in _resolve_plugin_id(mod))
        )
        inputs: list[PluginGeneration] = []
        try:
            for mod in selected:
                generation = await self._prepare_one_with_source_diagnostics(
                    mod,
                )
                if generation is None:
                    if _source_failure_key_for_mod(mod) in self._source_failures:
                        # 普通坏插件可跳过；守卫不能从首次选择中消失，否则重启后也会无门放行。
                        if mod["ingress_guard"] == "true":
                            raise RuntimeError(f"入口守卫准备失败，拒绝启动: {_resolve_plugin_id(mod)}")
                        continue
                    raise RuntimeError(f"完整插件组合加载失败: {_resolve_plugin_id(mod)}")
                inputs.append(generation)
            components = tuple(
                self._generation_input_ref(item)
                for item in sorted(inputs, key=lambda item: item.plugin_id)
            )
            await self._load_live_initial(components, expected_ref=None, prepared=tuple(inputs))
        except BaseException:
            for generation in tuple(inputs):
                if generation.state != "active":
                    try:
                        await self._dispose_generation(generation, state="discarded")
                    except BaseException:
                        logger.exception("首次启动插件输入清理失败: %s", generation.plugin_id)
            raise

    # 启动以磁盘为准：外置安装的当前指针与启停选择覆盖上次应用留下的 selection 输入。
    async def _adopt_installed_inputs(self, selection_ref: str, discovered: list[dict[str, str]]) -> str:
        # 1. 采用规则由共用函数决定，启动迁移读取的候选代码与这里一致。
        choices = plugin_choices(self._workspace, self._distribution.root)
        installed = {_resolve_plugin_id(mod): mod for mod in discovered if mod["source_type"] == "installed"}
        # discovery 读不出的已提交制品：同一插件目录下、但不是当前运行代码的那一份。
        broken = frozenset(failure.source_root for failure in self._source_failures.values()
                           if failure.source_type == "installed" and failure.phase == "identity")
        steps = plan_installed_adoption(
            tuple((ref, self._selection.read_input(ref)) for ref in self._selection_components(selection_ref)),
            {plugin_id: Path(mod["plugin_root"]) for plugin_id, mod in installed.items()}, choices, broken,
        )
        components: list[str] = []
        for step in steps:
            if step.action == "keep" and step.ref is not None:
                components.append(step.ref)
            elif step.action in {"replace", "add"}:
                replacement = await self._boot_input(installed[step.plugin_id], initial=step.action == "add")
                if replacement is not None:
                    components.append(replacement)
        previous_components = self._selection_components(selection_ref)
        if tuple(components) == previous_components:
            self._bind_installed_inputs(selection_ref)
            return selection_ref
        # 2. 一次 CAS 提交按磁盘换代后的完整选择；绑定在提交后补做，崩溃后下次启动仍会补。
        operation = self._check_operation_commit()
        committed = self._selection.commit(tuple(components), expected_ref=selection_ref)
        operation.committed = committed
        self._record_removed_inputs(set(previous_components).difference(components))
        self._bind_installed_inputs(committed)
        logger.warning("启动按磁盘指针与启停选择换代外置插件 selection")
        return committed

    # 每次启动把最终选中的外置输入接到已提交但未绑定的安装记录；按代码路径精确匹配，幂等。
    def _bind_installed_inputs(self, selection_ref: str) -> None:
        for ref in self._selection_components(selection_ref):
            record = self._selection.read_input(ref)
            if record["source_type"] == "installed":
                if self._reload_journal.bind_boot_input(
                    cast(str, record["plugin_id"]), ref, Path(cast(str, record["code"]))
                ):
                    self._failed_inputs.add(ref)

    # 准备一个外置插件的启动输入；源码内容错误按首次启动规则只留诊断并跳过。
    async def _boot_input(self, mod: dict[str, str], *, initial: bool) -> str | None:
        try:
            prepared = await run_file_io(lambda: prepare_plugin_input(
                mod, workspace=self._workspace, selection=self._selection, initial=initial,
            ))
        except PluginSourceContentError as error:
            phase: Literal["compile", "source", "identity"] = "identity"
            if isinstance(error, PluginSourceCompileError):
                phase = "compile"
            elif isinstance(error, PluginInitialConfigError):
                phase = "source"
            self._remember_source_failures((self._source_failure_for_error(
                mod, error, phase=phase, plugin_id=_resolve_plugin_id(mod) if phase != "identity" else None,
            ),))
            return None
        return prepared.input_ref

    def _selection_components(self, ref: str) -> tuple[str, ...]:
        return self._selection.components(ref)

    def _record_removed_inputs(self, removed: set[str]) -> None:
        if removed:
            self._failed_inputs.difference_update(removed)
            for identity in self._reload_journal.supersede_inputs(removed):
                self._notify_updates(identity)

    def _commit_plugin_selection(
        self,
        expected_ref: str | None,
        plugin_id: str,
        replacement: str | None,
        *,
        clear_adoption: bool = False,
    ) -> str:
        """提交单一插件的选择，再按确实移出的输入结算请求，不从当前版本反猜历史。"""
        components = () if expected_ref is None else self._selection_components(expected_ref)
        result: list[str] = []
        previous = None
        for ref in components:
            if self._selection.read_input(ref).get("plugin_id") != plugin_id:
                result.append(ref)
            else:
                previous = ref
                if replacement is not None:
                    result.append(replacement)
        if replacement is not None and previous is None:
            result.append(replacement)
        operation = self._check_operation_commit()
        selection_ref = self._selection.commit(
            tuple(result), expected_ref=expected_ref,
            distribution_adoption=adoption_without(self._selection.adoption(), plugin_id) if clear_adoption else None,
            replace_adoption=clear_adoption,
        )
        operation.committed = selection_ref
        if previous is not None and previous != replacement:
            self._record_removed_inputs({previous})
        return selection_ref

    async def _load_live_initial(
        self,
        components: tuple[str, ...],
        *,
        expected_ref: str | None,
        prepared: tuple[PluginGeneration, ...] = (),
        guard_required: bool = False,
    ) -> None:
        """Build the single formal Root without compiling a snapshot or fallback Root."""
        generation_id = "plugins-live:" + secrets.token_hex(16)
        self._plan_writer = EndpointPlanWriter(self._workspace / "runtime/endpoints.json", generation_id)
        if guard_required:
            self._plan_writer.require(GUARD_PROTOCOL)
        root = CompositionRoot(generation_id, endpoint_publisher=self._plan_writer.publish)
        generations: tuple[PluginGeneration, ...] = prepared
        cleanup_generations: tuple[PluginGeneration, ...] = generations
        runnable: tuple[PluginGeneration, ...] = ()
        self._live_root = root
        self._building_roots[root] = ()
        try:
            if not prepared:
                with measure("plugins.select", components=len(components)):
                    loaded = self._selected_generations(
                        components, root, workspace=self._workspace, sources={},
                    )
                generations = tuple(loaded.values())
                cleanup_generations = generations
            else:
                for generation in generations:
                    current = self._active_generations.get(generation.plugin_id)
                    if current is not None and current is not generation:
                        raise RuntimeError(
                            f"live generation owner 已存在: {generation.plugin_id}"
                        )
                    self._active_generations[generation.plugin_id] = generation
                self._building_roots[root] = generations
            # 选中即要求，且先于任何 apply：其他插件的路由不会在守卫就位前发布成无门。
            for generation in generations:
                self._require_ingress(generation)
            # Selection is the durable input boundary.  No import or apply is
            # allowed before this commit when booting a fresh selection.
            if expected_ref is None:
                operation = self._check_operation_commit()
                committed = self._selection.commit(components, expected_ref=None)
                operation.committed = committed
                self._bind_installed_inputs(committed)
            runnable_items: list[PluginGeneration] = []
            with measure("plugins.import", generations=len(generations)):
                for generation in generations:
                    # 逐插件导入耗时；cpu 远小于 seconds 时是在等 I/O 或事件循环。
                    started, cpu = time.monotonic(), time.thread_time()
                    try:
                        await self._load_live_generation(generation, boot=True)
                    except Exception:
                        await self._retain_pre_fiber_failure(generation)
                        continue
                    finally:
                        report("plugin.import", time.monotonic() - started, plugin=generation.plugin_id,
                               cpu=round(time.thread_time() - cpu, 6))
                    current = self._active_generations.get(generation.plugin_id)
                    if current is not None and current is not generation:
                        raise RuntimeError(f"live generation owner 已存在: {generation.plugin_id}")
                    self._active_generations[generation.plugin_id] = generation
                    runnable_items.append(generation)
                    ensure_workspace_plugin_data_dir(generation.data_dir, self._workspace)
            runnable = tuple(runnable_items)
            self._building_roots[root] = runnable
            await self._provide_composition_services(root, runnable)
            check_host_dependencies(root, runnable)
            with measure("plugins.mount", generations=len(runnable)):
                for generation in runnable:
                    try:
                        await self._mount_generation_composition(root, generation)
                    except Exception as error:
                        self._retain_boot_mount_failure(generation, error)
            # 依赖方在提供方就绪时才激活，它的失败留在它自己的 Fiber 上；
            # 其中清理也没完成、仍持有资源的，同样登记为失败并待清理。
            for generation in runnable:
                fiber = generation.fiber
                if (generation.state != "failed" and fiber is not None and fiber.error is not None
                        and fiber.state == FiberState.UNLOADING and isinstance(fiber.error, Exception)):
                    self._retain_boot_mount_failure(generation, fiber.error)
            # Receipt readiness is diagnostic; each Fiber owns its local failure state.
            for generation in runnable:
                if generation.state != "failed":
                    generation.state = "active"
            for generation in runnable:
                self._observe_recovery(generation)
            self._finish_recovered_config_updates()
            self._building_roots.pop(root, None)
        except BaseException:
            cleanup_errors: list[BaseException] = []
            tracked = self._building_roots.get(root, ())
            cleanup: list[PluginGeneration] = list(cleanup_generations)
            for generation in tracked:
                if not any(item is generation for item in cleanup):
                    cleanup.append(generation)
            for generation in reversed(tuple(cleanup)):
                if generation.state not in {"discarded", "retired"}:
                    try:
                        await self._dispose_generation(generation, state="discarded")
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
            try:
                await root.dispose()
            except BaseException as cleanup_error:
                cleanup_errors.append(cleanup_error)
            else:
                self._building_roots.pop(root, None)
                if self._live_root is root:
                    self._live_root = None
            if cleanup_errors:
                raise BaseExceptionGroup("live Root 失败且清理未完成", cleanup_errors) from None
            raise

    async def _load_selected_generation(self, generation: PluginGeneration) -> None:
        """正式挂载前加载当前已选安装模块。"""
        if generation.fiber is not None:
            raise RuntimeError("generation 已有 Fiber，不能重新执行 pre-Fiber load")
        if generation.instance is None:
            changed = public_contracts.register((ResolvedPluginSource(
                generation.code_dir, generation.source_type,
                plugin_name=generation.plugin_id.split("@", 1)[0],
            ),))
            if changed:
                raise RuntimeError("公共合同已变化，须重启进程: " + ", ".join(sorted(changed)))
            self._attach_dependencies(generation)
            self._import_plugin(generation.module_path, generation.code_dir)
            manifest = generation.static_manifest
            if manifest is None:
                manifest = load_static_plugin_manifest(generation.code_dir)
                generation.static_manifest = manifest
            generation.instance = ComposablePlugin.from_module(
                sys.modules[generation.module_path], manifest,
            )
            if generation.instance.name != generation.plugin_id.split("@", 1)[0]:
                raise ValueError("归档插件身份不一致")
        generation.state = "loading"

    def _require_ingress(self, generation: PluginGeneration) -> None:
        if (self._plan_writer is not None and generation.static_manifest is not None
                and generation.static_manifest.ingress_guard):
            self._plan_writer.require(GUARD_PROTOCOL)

    async def _load_live_generation(self, generation: PluginGeneration, *, boot: bool = False) -> None:
        """Record only live pre-Fiber load failures before normal retention."""
        # 运行中启用或换代守卫插件同样先登记要求；其 apply 失败时入口拒绝而非放行。
        self._require_ingress(generation)
        try:
            if boot and not (generation.data_dir / CONFIG_INPUT).exists():
                defaults = read_initial_config(generation.code_dir)
                if defaults is not None:
                    generation.config_projection, generation.config_revision = defaults
                if generation.config_projection:
                    save_config(generation.data_dir, generation.config_projection)
            try:
                await self._load_selected_generation(generation)
            except SystemExit as error:
                raise RuntimeError(f"插件导入请求退出: {generation.plugin_id} (SystemExit {error.code})") from error
            # Validate this plugin's path declarations before handing it to the live Root.
            plugin = cast(ComposablePlugin, generation.instance)
            for name in plugin.workspace_roots:
                _ = resolve_declared_workspace_root(self._workspace, name)
            for name in plugin.workspace_files:
                _ = resolve_declared_workspace_file(self._workspace, name)
        except Exception as error:
            if generation.fiber is not None:
                raise RuntimeError(
                    "pre-Fiber load 失败时 generation 已有 Fiber"
                ) from error
            if generation.load_error is not None:
                raise RuntimeError(
                    "generation load_error 不得被第二次覆盖"
                ) from error
            generation.load_error = error
            generation.state = "failed"
            raise

    # 启动时一个插件挂载失败，且它自己的清理也没完成：内核已保留该 Fiber（继续持有资源、
    # 名字和所依赖的服务），这里只登记失败和待清理责任，其余插件照常启动。
    # 不能把它升级成整体退出：那样会拆掉所有已启动的插件，并在依赖方上连锁留下清理失败。
    def _retain_boot_mount_failure(self, generation: PluginGeneration, error: Exception) -> None:
        # 1. 失败必须属于这个插件自己的 Fiber；Root 级不变量破坏仍按原样整体失败。
        fiber = generation.fiber
        if fiber is None or fiber.runtime is None or fiber.runtime.generation_id != generation.generation_id:
            raise error
        generation.load_error = error
        generation.state = "failed"
        logger.error("插件启动失败，已隔离，其余插件继续启动: %s: %s", generation.plugin_id, error)
        if fiber.state != FiberState.UNLOADING:
            return
        # 2. 资源仍由保留的 Fiber 持有：进入排空集合并持久登记，状态接口显示待清理，
        #    退出时 terminate_all 会再次尝试关闭，下次启动也能从记录里结算。
        tracked = self._draining_generations.setdefault(generation.plugin_id, [])
        if not any(item is generation for item in tracked):
            tracked.append(generation)
        self._cleanup_failures.append(CleanupFailure(
            resource=f"plugin:{generation.plugin_id}:generation:{generation.generation_id}",
            error=str(error) or type(error).__name__,
        ))
        self._record_root_failure(
            generation, error, resource="generation-cleanup",
            formal_effects=("generation_runtime_cleanup_pending",),
        )

    async def _retain_pre_fiber_failure(self, generation: PluginGeneration) -> None:
        """Retain one selected pre-Fiber failure after its physical cleanup attempt."""
        current = self._active_generations.get(generation.plugin_id)
        selection_ref = self._selection.read()
        if (
            generation.load_error is None
            or generation.fiber is not None
            or generation.state != "failed"
            or (current is not None and current is not generation)
            or generation.input_ref is None
            or selection_ref is None
            or generation.input_ref not in self._selection_components(selection_ref)
        ):
            raise RuntimeError("不是可 retained 的 pre-Fiber generation failure")
        if current is None:
            self._active_generations[generation.plugin_id] = generation
        try:
            await self._dispose_generation(
                generation,
                state="failed",
                retain_selected_failed=True,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "selected pre-Fiber generation cleanup 未完成: %s",
                generation.plugin_id,
            )


    def _generation_fibers(self, generation: PluginGeneration) -> tuple[Fiber, ...]:
        """Return the live Root Fibers owned by one exact generation."""
        root = self._live_root
        if root is None:
            return ()
        return root.fibers(plugin_id=generation.plugin_id, generation_id=generation.generation_id)

    def _capture_local_readiness(
        self, generations: tuple[PluginGeneration, ...],
    ) -> tuple[Fiber, ...]:
        """换代前保留实际消费者，服务边撤销后仍能核对原就绪范围。"""
        root = self._live_root
        if root is None:
            return ()
        owners = tuple(fiber for generation in generations for fiber in self._generation_fibers(generation))
        return (*owners, *root.consumers(owners)) if owners else ()

    def _require_local_generation_ready(
        self, generation: PluginGeneration, *, affected: tuple[Fiber, ...] = (), notify: bool = False,
    ) -> None:
        """只检查本次 generation 和实际受影响范围。"""
        root = self._live_root
        fibers = self._generation_fibers(generation)
        if root is None or not fibers:
            raise RuntimeError(f"目标 generation 未建立 Fiber: {generation.plugin_id}")
        root.require_ready(fibers)
        consumers = root.consumers(fibers, declared=True)
        try:
            root.require_ready((*affected, *consumers))
        except RuntimeError as error:
            raise RuntimeError(
                f"插件 {generation.plugin_id} 已就绪，但依赖消费者尚未就绪: {error}"
            ) from error
        if notify and (self._update_watchers or self._failed_inputs):
            # 提供方恢复也能使已选消费者恢复。复用本次就绪检查的闭包，不在查询时发事件。
            for owner in {fiber.runtime.plugin_id for fiber in (*fibers, *consumers) if fiber.runtime}:
                current = self._active_generations.get(owner)
                if current is not None and current.input_ref is not None:
                    self._observe_recovery(current, confirmed=current is generation)
                    self._notify_updates(ready_input=current.input_ref)

    def _observe_recovery(self, generation: PluginGeneration, *, confirmed: bool = False) -> None:
        ref = generation.input_ref
        if (ref is not None and ref in self._failed_inputs
                and (confirmed or self._generation_is_locally_ready(generation))
                and self._selection_contains(self._selection.read(), ref)):
            self._reload_journal.record_recovery(ref)
            self._failed_inputs.discard(ref)

    def _record_update_failure(self, update_id: str, input_ref: str | None, reason: str) -> None:
        self._reload_journal.record_update_error(update_id, reason)
        if input_ref is not None and self._selection_contains(self._selection.read(), input_ref):
            self._failed_inputs.add(input_ref)

    async def _start_local_generation(
        self,
        generation: PluginGeneration,
        *,
        affected: tuple[Fiber, ...] = (),
        check_readiness: bool = True,
    ) -> None:
        """Load and mount one selected generation on the existing live Root."""
        root = self._live_root
        if root is None:
            raise RuntimeError("正式 live Root 尚未建立")
        self._check_operation_commit()
        try:
            await self._load_live_generation(generation)
        except Exception:
            await self._retain_pre_fiber_failure(generation)
            raise
        ensure_workspace_plugin_data_dir(generation.data_dir, self._workspace)
        check_host_dependencies(root, (generation,))
        self._active_generations[generation.plugin_id] = generation
        await self._attach_generation_hosts(generation)
        await self._mount_generation_composition(root, generation)
        self._check_operation_commit()
        if check_readiness:
            self._require_local_generation_ready(generation, affected=affected, notify=True)
        generation.state = "active"

    async def _attach_generation_hosts(self, generation: PluginGeneration) -> None:
        """Add this exact generation to stable host facades already provided by the Root."""
        root = self._live_root
        if root is None:
            raise RuntimeError("正式 live Root 尚未建立")
        execution = self._live_execution_access
        if execution is None:
            raise RuntimeError("live Root 缺少稳定 ExecutionAccess")
        execution.add_owner(
            generation.plugin_id, generation.generation_id,
            CodeOwner(
                generation.generation_id, generation.code_dir,
                lambda command, cwd, generation=generation: self._resolve_runtime_command(
                    generation, command, cwd,
                ),
            ),
        )
        clients = self._live_credentials
        if clients is None:
            raise RuntimeError("live Root 缺少稳定 CredentialClients")
        clients.add_factory(
            generation.plugin_id, generation.generation_id,
            CoreProviderClientFactory(
                generation.data_dir, generation.config_projection, generation.config_revision,
            ),
        )

    async def _prepare_boot_runtime_recovery(
        self,
        actions: tuple[ReloadRecoveryAction, ...],
    ) -> dict[str, str]:
        """清理真实旧 boot owner；不改变运行选择或安装输入。"""

        if not actions:
            return {}
        for action in actions:
            _reject_retired_owner_recovery(action)
        current_boot_id = os.environ.get("AKASHIC_BOOT_ID", "").strip()
        # 容器运行时每次启动都是一次新的容器进程（restart: "no"，入口 exec 单个 gateway），
        # 旧 boot 的进程随上一次容器退出全部结束，与 supervisor 回收后的状态等价；
        # 下面仍按旧 boot ID 扫描回收一次，再结算 journal。
        supervised = (
            os.environ.get("AKASHIC_SUPERVISED") == "1"
            or os.environ.get("AKASHIC_DOCKER_RUNTIME") == "1"
        )
        if not supervised or not current_boot_id:
            raise RuntimeError("v3 runtime recovery 需要 supervised boot identity")
        from agent.background.boot_guardian import _cleanup_boot_processes

        cleaned_boots: set[str] = set()
        receipts: dict[str, str] = {}
        for action in actions:
            previous_boot_id = action.runtime_owner_boot_id
            if previous_boot_id is not None and (
                not previous_boot_id.strip() or previous_boot_id == current_boot_id
            ):
                raise RuntimeError(
                    "v3 runtime recovery 缺少不同于当前进程的旧 boot identity"
                )
            cleanup = "not-required"
            if previous_boot_id is not None:
                cleanup = "complete"
                if previous_boot_id not in cleaned_boots:
                    await asyncio.to_thread(
                        _cleanup_boot_processes,
                        boot_id=previous_boot_id,
                        gateway_group_id=None,
                    )
                    cleaned_boots.add(previous_boot_id)
            receipts[action.tx_id] = (
                f"boot-reconcile:previous={previous_boot_id}:"
                f"current={current_boot_id}:cleanup={cleanup}:"
                f"target={action.recovery_target}"
            )
        return receipts


    async def _dispose_generation(
        self,
        generation: PluginGeneration,
        *,
        state: str,
        retain_selected_failed: bool = False,
        hand_off_cleanup: bool = False,
    ) -> None:
        """成功后才解除 owner；失败或取消保留资源供显式关闭重试。"""

        # 1. 调用者可能已移除 active/prepared，先把责任交给既有排空集合。
        tracked = self._draining_generations.setdefault(generation.plugin_id, [])
        if not any(item is generation for item in tracked):
            tracked.append(generation)

        async def close_resources() -> None:
            """Close Fiber and generation-owned resources before module removal."""

            if generation.fiber is not None:
                await generation.fiber.dispose()
            if self._live_credentials is not None:
                await self._live_credentials.remove_factory(
                    generation.plugin_id, generation.generation_id,
                )
            failures = await generation.scope.aclose()
            self._cleanup_failures.extend(failures)
            if failures:
                raise RuntimeError(
                    "generation scope cleanup 未完成，必须显式 retry: "
                    + "; ".join(f"{item.resource}: {item.error}" for item in failures)
                )
            if self._live_execution_access is not None:
                self._live_execution_access.remove_owner(
                    generation.plugin_id, generation.generation_id,
                )

        # 2. 重复取消不能截断清理；任何失败均阻止卸载模块与恢复接纳。
        try:
            _, cancelled = await _complete_critical(close_resources())
        except BaseException as error:
            self._cleanup_failures.append(CleanupFailure(
                resource=f"plugin:{generation.plugin_id}:generation:{generation.generation_id}",
                error=str(error) or type(error).__name__,
            ))
            try:
                self._record_root_failure(
                    generation, error, resource="generation-cleanup",
                    formal_effects=("generation_runtime_cleanup_pending",),
                )
            except Exception as journal_error:
                raise BaseExceptionGroup(
                    "generation 清理与持久失败记录均失败", [error, journal_error],
                ) from None
            if hand_off_cleanup and isinstance(error, Exception):
                assert generation.reload_tx_id is not None
                raise GenerationCleanupPending((generation.reload_tx_id,)) from error
            raise

        # 3. 所有资源确认关闭后才移除模块及排空 owner。
        self._remove_module_tree(generation.module_path)
        if generation.reload_tx_id is not None:
            record = self._reload_journal.get(generation.reload_tx_id)
            if record.phase == "cleanup_failed":
                self._reload_journal.settle_generation_cleanup(
                    tx_id=record.tx_id,
                    plugin_id=generation.plugin_id,
                    generation_id=generation.generation_id,
                    receipt=f"generation-cleanup:{generation.plugin_id}:{generation.generation_id}",
                )
        generation.state = state
        if retain_selected_failed:
            generation.instance = None
            generation.fiber = None
        elif self._active_generations.get(generation.plugin_id) is generation:
            self._active_generations.pop(generation.plugin_id, None)
        self._forget_drained_generation(generation)
        if cancelled:
            raise asyncio.CancelledError


    def _forget_drained_generation(self, generation: PluginGeneration) -> None:
        tracked = self._draining_generations.get(generation.plugin_id)
        if tracked is None:
            return
        remaining = [item for item in tracked if item is not generation]
        if remaining:
            self._draining_generations[generation.plugin_id] = remaining
        else:
            _ = self._draining_generations.pop(generation.plugin_id, None)


    def prepare_images(self, images: tuple[str, ...]) -> asyncio.Task[None]:
        """同一清单共享在途任务；Controller 只允许一次拉取。完成后不缓存宿主状态。"""
        if self._stopping:
            raise RuntimeError("插件管理已停止")
        if images in self._pulls:
            return self._pulls[images]

        async def prepare() -> None:
            deadline = asyncio.get_running_loop().time() + CONTROLLER_TIMEOUT_S
            async with self._image_lock:
                while True:
                    try:
                        _ = await run_file_io(lambda: ensure_images(images))
                        return
                    except ImagePullBusy:
                        if asyncio.get_running_loop().time() >= deadline:
                            raise
                        await asyncio.sleep(1)

        def finished(task: asyncio.Task[None]) -> None:
            del self._pulls[images]
            if not task.cancelled() and (error := task.exception()) is not None:
                logger.error("插件镜像准备失败: %s", error)

        task = asyncio.create_task(prepare(), name="plugin-images", context=TaskContext())
        self._pulls[images] = task
        task.add_done_callback(finished)
        return task

    async def reconcile_changed(
        self, *, plugin_ids: frozenset[str] | None = None,
    ) -> list[dict[str, object]]:
        """应用指定的变化输入；显式全量请求仍检查当前已选来源。"""
        results = await self._run_operation(lambda: self._reconcile_changed(plugin_ids), label="重新加载插件")
        complete: list[dict[str, object]] = []
        for item in results:
            if item["publication_state"] != "images_pending":
                complete.append(item)
                continue
            images = cast(tuple[str, ...], item["images"])
            try:
                await asyncio.shield(self.prepare_images(images))
            except Exception as error:
                complete.append({**item, "publication_state": "images_failed", "error": str(error)})
                continue
            target = frozenset({str(item["plugin_id"])})
            complete.extend(await self._run_operation(
                lambda: self._reconcile_changed(target, ready=frozenset(images)), label="重新加载插件",
            ))
        return complete


    async def reconcile_observed(
        self, plugin_ids: frozenset[str] | None, *, ready: frozenset[str] = frozenset(),
    ) -> list[dict[str, object]]:
        """磁盘观察不是管理命令：让出操作槽，只推迟排空闭包中的输入。"""
        if self._admission.locked() or (self._operation is not None and not self._operation.task.done()):
            raise OperationBusyError("插件操作进行中，稍后重扫")
        return await self._run_operation(
            lambda: self._reconcile_changed(plugin_ids, defer_blocked=True, ready=ready), label="重新加载插件",
        )

    def read_config_input(self, plugin_id: str) -> dict[str, object]:
        generation = self._active_generations[plugin_id]
        return {"input_ref": generation.input_ref, "config_revision": generation.config_revision}

    async def apply_config_input(self, plugin_id: str, request_id: str,
                                 expected_input: str, config: Mapping[str, object]) -> dict[str, object]:
        """准备候选并立即返回；独立宿主任务拥有正式提交和排空。"""
        # 1. 校验输入身份与凭据归属，重放同一请求只读取回执。
        if not request_id or len(request_id) > 128 or request_id.strip() != request_id:
            raise ValueError("配置请求 ID 无效")
        content = config_bytes(config)
        revision = hashlib.sha256(content).hexdigest()
        if (replay := self._config_replay(plugin_id, request_id, expected_input, revision)) is not None:
            return replay
        label = f"保存 {plugin_id} 的配置"
        try:
            async with self._admitted(label):
                # 同一请求可能在排队期间已由另一次提交写好回执：出队后重新核对。
                if (replay := self._config_replay(plugin_id, request_id, expected_input, revision)) is not None:
                    return replay
                generation = self._active_generations[plugin_id]
                if generation.input_ref != expected_input or not self._selection_contains(self._selection.read(), expected_input):
                    raise ValueError("配置已更新，请刷新后重试")
                for ref in config_refs(config):
                    path = _credential_path(generation.data_dir, ref)
                    if path.is_symlink() or path.with_suffix(".revoked").exists() or hashlib.sha256(path.read_bytes()).hexdigest() != ref.path[1]:
                        raise ValueError("凭据版本无效或不属于当前插件")
                # 2. 固定同一制品的新输入，不先改可见配置文件。
                record = dict(self._selection.read_input(expected_input))
                record.update(config_revision=revision)
                input_ref = self._selection.prepare(record)
                self._reload_journal.create_config_update(request_id, plugin_id, expected_input, input_ref,
                                                         revision, json.dumps(encode_config(config), ensure_ascii=False, allow_nan=False))
                self._start_operation(lambda: self._apply_config_update(request_id), label=label, background=True)
        except OperationBusyError as error:
            raise ValueError(str(error)) from error
        return self.read_config_update(plugin_id, request_id)

    # 重放同一配置请求只读取已有回执；请求 ID 被别的输入或内容占用时拒绝。没有回执返回 None。
    def _config_replay(self, plugin_id: str, request_id: str, expected_input: str,
                       revision: str) -> dict[str, object] | None:
        try:
            previous_request = self._reload_journal.config_update(request_id)
        except KeyError:
            return None
        if previous_request["plugin_id"] != plugin_id or previous_request["previous_input"] != expected_input:
            raise ValueError("配置请求 ID 已被其他输入使用")
        if previous_request["config_revision"] != revision:
            raise ValueError("同一请求 ID 不允许修改配置")
        return self.read_config_update(plugin_id, request_id)

    def read_config_update(self, plugin_id: str, request_id: str) -> dict[str, object]:
        row = self._reload_journal.config_update(request_id)
        if row["plugin_id"] != plugin_id:
            raise PermissionError("不能读取其他插件的配置回执")
        selected_ref = self._selection.read()
        selected = selected_ref is not None and row["input_ref"] in self._selection_components(selected_ref)
        generation = self._active_generations.get(plugin_id)
        settled = row["state"] == "active" or (
            row["state"] == "selected"
            and (self._operation is None or self._operation.task.done())
        )
        if settled and selected and generation is not None and generation.state == "active" and generation.input_ref == row["input_ref"] and self._generation_is_locally_ready(generation):
            row["state"] = "active"
        elif row["state"] in ("selected", "active") and not selected:
            row["state"] = "superseded"
        elif row["state"] == "active":
            row["state"] = "failed"
        row["selected"] = selected
        row.pop("pending_config")
        return row

    def _publish_config_update(self, request_id: str) -> None:
        """发布已选请求的当前配置；临时正文只保留到文件耐久写入。"""
        row = self._reload_journal.config_update(request_id)
        if row["pending_config"] is None:
            return
        config = decode_config(json.loads(cast(str, row["pending_config"])))
        if not isinstance(config, dict):
            raise ValueError("配置请求不是映射")
        plugin_id = cast(str, row["plugin_id"])
        name, _, marketplace = plugin_id.partition("@")
        data_dir = workspace_plugin_data_dir(self._workspace, name, marketplace or "builtin")
        _, revision = load_config(data_dir)
        if revision != row["config_revision"]:
            save_config(data_dir, config)
        self._reload_journal.clear_pending_config(request_id)

    async def _apply_config_update(self, request_id: str) -> dict[str, object]:
        """沿既有 selection CAS 与局部换代路径应用自身配置。"""
        row = self._reload_journal.config_update(request_id)
        plugin_id = cast(str, row["plugin_id"])
        try:
            previous = self._active_generations[plugin_id]
            if previous.input_ref != row["previous_input"]:
                raise ValueError("提交前配置已改变，请刷新后重试")
            root = self._live_root
            if root is None:
                raise RuntimeError("运行图尚未建立")
            generation = self._selected_generations((cast(str, row["input_ref"]),), root,
                workspace=self._workspace, sources={plugin_id: previous}, register_live=False)[plugin_id]
            projection = decode_config(json.loads(cast(str, row["pending_config"])))
            if not isinstance(projection, dict):
                raise ValueError("配置请求不是映射")
            generation.config_projection = projection
            generation.config_revision = cast(str, row["config_revision"])
            result = await self._update_live_generation(generation, previous, expected_ref=self._selection.read(),
                                                        config_request_id=request_id)
            # 续接中的换代保持 selected：新代启动后回执按实际实例读出 active。
            if result["publication_state"] != "handoff_pending":
                self._reload_journal.finish_config_update(request_id, "active")
        except BaseException as error:
            self._reload_journal.finish_config_update(request_id, "failed", str(error) or type(error).__name__)
            raise
        return self.read_config_update(plugin_id, request_id)

    def _recover_config_updates(self) -> None:
        """启动时只修复已正式采用的输入，不自动重试未提交的请求。"""
        selection_ref = self._selection.read()
        components = () if selection_ref is None else self._selection_components(selection_ref)
        for row in self._reload_journal.pending_config_updates():
            request_id = cast(str, row["request_id"])
            input_ref = cast(str, row["input_ref"])
            if input_ref in components:
                self._publish_config_update(request_id)
                self._reload_journal.finish_config_update(request_id, "selected")
            elif row["state"] == "selected" and row["pending_config"] is None:
                # 已正式采用并发布，后续选择将它取代。保留事实供原请求投影 superseded。
                continue
            else:
                self._reload_journal.clear_pending_config(request_id)
                if row["state"] != "failed":
                    self._reload_journal.finish_config_update(request_id, "failed", "配置应用中断，正式选择未采用；请重新提交")

    def _finish_recovered_config_updates(self) -> None:
        """配置投影已恢复且实际选中实例 ready 后，才结算原请求。"""
        selection_ref = self._selection.read()
        components = () if selection_ref is None else self._selection_components(selection_ref)
        for row in self._reload_journal.pending_config_updates():
            generation = self._active_generations.get(cast(str, row["plugin_id"]))
            if (generation is not None and row["input_ref"] in components
                and generation.input_ref == row["input_ref"]
                and generation.state == "active" and self._generation_is_locally_ready(generation)):
                self._reload_journal.finish_config_update(cast(str, row["request_id"]), "active")

    async def install(
        self, *, source: str, marketplace: str, ref_name: str,
        sparse_paths: list[str], update_id: str, package: PackageTarget | None = None,
    ) -> UpdateStatus:
        """Install one fixed artifact and return when its selection CAS is accepted."""
        if not isinstance(update_id, str) or not update_id or update_id.strip() != update_id:
            raise ValueError("插件更新 ID 必须是非空且无首尾空白的字符串")
        try:
            self._reload_journal.update(update_id)
        except KeyError:
            pass
        else:
            raise RuntimeError("已有插件更新请求只能查询，不能重跑安装")
        label = f"安装插件（{marketplace}，{ref_name[:12] or source}）"
        ready: InstallImages | None = None
        while True:
            accepted: asyncio.Future[UpdateStatus] = asyncio.get_running_loop().create_future()
            async with self._admitted(label):
                self._start_operation(
                    lambda: self._install_public(
                        source=source, marketplace=marketplace, ref_name=ref_name,
                        sparse_paths=sparse_paths, update_id=update_id, accepted=accepted, ready=ready, package=package,
                    ),
                    label=label, background=True, update_id=update_id, accepted=accepted,
                )
            try:
                return await asyncio.shield(accepted)
            except ImagesRequired as request:
                ready = request.plan
                ref_name = ready.revision
                await asyncio.shield(self.prepare_images(ready.images))

    async def uninstall(self, plugin_id: str) -> dict[str, object]:
        """Return after selection removal; one Manager task owns physical cleanup."""
        if not isinstance(plugin_id, str) or not plugin_id or plugin_id.strip() != plugin_id:
            raise ValueError("插件 ID 必须是非空且无首尾空白的字符串")
        _ = _split_installed_plugin_id(plugin_id)
        accepted: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
        async with self._admitted(f"卸载 {plugin_id}"):
            _ = self._start_operation(
                lambda: self._uninstall_public(plugin_id, accepted=accepted),
                label=f"卸载 {plugin_id}",
                background=True,
                accepted=accepted,
            )
        # 调用方取消只结束等待；宿主任务继续负责物理清理。
        return await asyncio.shield(accepted)

    async def _uninstall_public(
        self, plugin_id: str, *, accepted: asyncio.Future[dict[str, object]],
    ) -> dict[str, object]:
        """Disable, CAS-remove, drain the target owners, then finalize its install."""
        self.require_installed_plugin(plugin_id)
        await self._settle_before_choice(plugin_id)
        distribution_owned = any(
            f"{source.plugin_name}@{source.marketplace}" == plugin_id for source in self._distribution.sources)
        _ = set_plugin_choice(self._workspace, plugin_id, enabled=False, distribution=self._distribution.root)
        self._supersede_pending(plugin_id)
        expected_ref = self._selection.read()
        result = await self._deactivate_plugin(
            plugin_id,
            expected_ref=expected_ref,
            accepted=accepted,
            clear_adoption=not distribution_owned,
        )
        for generation in tuple(self._draining_generations.get(plugin_id, ())):
            await self._dispose_generation(generation, state="retired")
        self._check_operation_commit()
        if distribution_owned:
            # Immutable distribution code remains available; false is the same
            # durable user choice used by disable and future deployments.
            self._notify_updates()
            return {"plugin_id": plugin_id, "state": "disabled",
                    "selection_ref": result["selection_ref"], "distribution_owned": True}
        finalize_result, finalize_cancelled = await _complete_critical(
            asyncio.to_thread(
                finalize_uninstall_plugin,
                plugin_id,
                workspace=self._workspace,
                plugins_home=self.installed_plugins_home,
            )
        )
        if finalize_cancelled:
            raise asyncio.CancelledError
        cache_path, data_path = finalize_result
        self._notify_updates()
        return {
            "plugin_id": plugin_id,
            "state": "removed",
            "selection_ref": result["selection_ref"],
            "cache_path": str(cache_path),
            "data_path": str(data_path),
        }

    async def _install_public(
        self, *, source: str, marketplace: str, ref_name: str,
        sparse_paths: list[str], update_id: str,
        accepted: asyncio.Future[UpdateStatus], ready: InstallImages | None, package: PackageTarget | None,
    ) -> UpdateStatus | None:
        """Run install, input binding, selection CAS, and same-Root activation."""
        installation_started = False
        try:
            self._check_operation_commit()
            try:
                self._reload_journal.update(update_id)
            except KeyError:
                pass
            else:
                # The public pre-check closes the normal path; this second check
                # closes the race where another owner persisted the ID meanwhile.
                raise RuntimeError("已有插件更新请求只能查询，不能重跑安装")
            installation_started = True
            result, install_cancelled = await _complete_critical(
                asyncio.to_thread(
                    install_git_plugin,
                    workspace=self._workspace,
                    source=source,
                    marketplace=marketplace,
                    ref_name=ref_name,
                    sparse_paths=sparse_paths,
                    plugins_home=self.installed_plugins_home,
                    update_id=update_id,
                    reserved_ids=frozenset(f"{item.plugin_name}@{item.marketplace}"
                                           for item in self._distribution.sources),
                    blocked_ids=frozenset(self._drain_blocked_plugins()),
                    reject_pending_migrations=True, prepare_images=True, ready=ready, package=package,
                )
            )
            if install_cancelled:
                raise asyncio.CancelledError
            self._check_operation_commit()
            if result.disabled_reason:
                # 不导入、不选择已知缺条件的制品。关闭旧实例也遵守普通换代的许可边界。
                plugin_id = f"{result.plugin_name}@{result.marketplace}"
                handoff = Handoff(None, update_id, None)
                if not await self._finish_handoff(plugin_id, handoff):
                    self._defer_handoff(plugin_id, handoff)
                status = self.read_update(update_id)
                if not accepted.done():
                    accepted.set_result(status)
                return status
            mod = {
                "name": result.plugin_name,
                "plugin_root": str(result.installed_path),
                "module_path": str(result.installed_path / "plugin.py"),
                "manifest_digest": load_static_plugin_manifest(result.installed_path).identity_digest,
                "marketplace": result.marketplace,
                "source_type": "installed",
            }
            generation = await self._prepare_one_with_source_diagnostics(
                mod,
            )
            if generation is None:
                raise RuntimeError(f"安装目标未进入 live generation: {result.plugin_name}@{result.marketplace}")
            if generation.input_ref is None:
                raise RuntimeError("安装目标没有归档引用")
            self._reload_journal.set_input_ref(result.update_id, generation.input_ref)
            expected_ref = self._selection.read()
            previous = self._active_generations.get(generation.plugin_id)
            changed = await self._restart_required(ResolvedPluginSource(
                generation.code_dir, generation.source_type, plugin_name=result.plugin_name,
            ))
            if changed:
                # 提交下次启动的输入；当前 Root 保留旧类型与所有 live owner。
                self._check_operation_commit()
                self._reload_journal.require_contract_restart(result.update_id)
                _ = self._commit_plugin_selection(expected_ref, generation.plugin_id, generation.input_ref)
                await self._dispose_generation(generation, state="discarded")
                status = self.read_update(result.update_id)
                if not accepted.done():
                    accepted.set_result(status)
                return status
            await self._update_live_generation(
                generation, previous, expected_ref=expected_ref,
                update_id=result.update_id, accepted=accepted,
            )
            return self.read_update(result.update_id)
        except ImagesRequired as request:
            # 尚未发布或登记更新，让出操作槽，准备成功后重新准入。
            if not accepted.done():
                accepted.set_exception(request)
            return None
        except BaseException as error:
            if installation_started:
                try:
                    current = self._reload_journal.update(update_id)
                except KeyError:
                    current = None
                if current is not None and not current.error:
                    self._record_update_failure(
                        update_id, current.input_ref, str(error) or type(error).__name__,
                    )
            if not accepted.done():
                accepted.set_exception(error if isinstance(error, Exception) else RuntimeError(str(error)))
            raise

    def read_update(self, update_id: str) -> UpdateStatus:
        """Project durable input, exact selection, and the live generation state."""
        update = self._reload_journal.update(update_id)
        selection_ref = self._selection.read()
        components = () if selection_ref is None else self._selection_components(selection_ref)
        return self._project_update(update, selection_ref, components)

    async def read_updates(self, identities: tuple[str, ...]) -> dict[str, UpdateStatus]:
        """文件线程批量读持久事实，事件循环内只读一次运行选择。"""
        records = await run_file_io(lambda: self._reload_journal.updates(identities))
        if not records:
            return {}
        root = self._selection.read()
        components = frozenset() if root is None else frozenset(self._selection_components(root))
        return {update.update_id: self._project_update(update, root, components) for update in records}

    def _project_update(
        self, update: UpdateRollback, selection_ref: str | None, components: tuple[str, ...] | frozenset[str],
    ) -> UpdateStatus:
        update_id, input_ref = update.update_id, update.input_ref
        selected = input_ref is not None and input_ref in components
        generation = self._active_generations.get(update.plugin_id)
        fiber_state = None if generation is None or generation.fiber is None else generation.fiber.state.value
        generation_id = None if generation is None else generation.generation_id
        active_input_ref = None if generation is None else generation.input_ref
        state: Literal["accepted", "active", "failed", "unknown", "restart_required", "superseded"] = "unknown"
        pending = self._handoffs.get(update.plugin_id)
        if pending is not None and (pending.update_id != update_id or pending.input_ref != input_ref):
            pending = None
        previous = self._last_handoffs.get(update.plugin_id)
        last = previous.summary if (previous is not None and previous.update_id == update_id
                                    and previous.summary["input_ref"] == input_ref) else None
        failure = update.error or ("" if last is None else str(last.get("error", "")))
        landed = update.phase == "committed"
        missing = update.package.missing if landed and update.package else ()
        operation = self._operation
        applying = (
            operation is not None and operation.update_id == update_id
            and not operation.task.done() and not operation.revoked
        )
        readiness_error: str | None = None
        exact_generation = (
            input_ref is not None
            and selected
            and generation is not None
            and generation.input_ref == input_ref
        )
        # 声明已落盘时，旧代清理仍可能失败。不能让同时启动的观察者抢报结算。
        if (pending is not None and (selected or missing or update.superseded)) or (missing and applying):
            state = "accepted"
        elif update.superseded or missing:
            # 同样的输入以后可以重新启用。它不能替原来已被取代的请求报告成功。
            state = "failed" if failure and not update.recovered else "superseded"
        elif exact_generation and generation is not None and generation.load_error is not None:
            readiness_error = (
                str(generation.load_error)
                or type(generation.load_error).__name__
            )
            state = "failed"
        elif (
            exact_generation
            and generation is not None
            and generation.state == "active"
            and generation.fiber is not None
            and generation.fiber.state == FiberState.ACTIVE
        ):
            try:
                self._require_local_generation_ready(generation)
            except RuntimeError as error:
                readiness_error = str(error) or type(error).__name__
            else:
                state = "active"
        if state == "unknown" and update.restart_required and selected:
            state = "restart_required"
        if state == "unknown":
            if selected and applying:
                state = "accepted"
            elif readiness_error is not None or failure:
                state = "failed"
        selection = (
            "not_selected" if missing else
            "unknown" if input_ref is None or selection_ref is None
            else "selected" if selected else "not_selected"
        )
        return UpdateStatus(
            update_id=update_id,
            plugin_id=update.plugin_id,
            input_ref=input_ref,
            selection=selection,
            generation_id=generation_id,
            active_input_ref=active_input_ref,
            fiber_state=fiber_state,
            state=state,
            error=(failure or readiness_error or "") if state == "failed" else "",
            previous_error=failure if state in {"active", "superseded"} else "",
            landed=landed,
            disabled_reason=describe(missing) if missing else "",
            handoff=(pending.view(update.plugin_id, disabled=self._explicitly_disabled(update.plugin_id))
                     if pending is not None else None if last is None else dict(last)),
        )


    def _notify_updates(self, update_id: str | None = None, *, ready_input: str | None = None) -> None:
        for event, batch in self._update_watchers.items():
            if batch is not None:
                identities, inputs = batch
                if update_id is not None:
                    identities.add(update_id)
                if ready_input is not None:
                    inputs.add(ready_input)
                if len(identities) + len(inputs) > 256:
                    self._update_watchers[event] = None
            event.set()

    async def watch_updates(self) -> AsyncGenerator[None]:
        """订阅先登记再读；通知只唤醒，读取仍以现有 journal 为准。"""
        async for _ in self.watch_update_changes():
            yield None

    async def watch_update_changes(self) -> AsyncGenerator[UpdateChanges | None]:
        """每个订阅合并变更，消费慢时退回一次持久补读，内存不随历史增长。"""
        event = asyncio.Event()
        self._update_watchers[event] = (set(), set())
        try:
            yield None
            while True:
                _ = await event.wait()
                event.clear()
                batch = self._update_watchers[event]
                self._update_watchers[event] = (set(), set())
                yield None if batch is None else UpdateChanges(tuple(batch[0]), tuple(batch[1]))
        finally:
            del self._update_watchers[event]


    def require_installed_plugin(self, plugin_id: str) -> None:
        """Fail before registering uninstall when the plugin has no installed owner."""

        if plugin_id not in self._installed_ids():
            raise RuntimeError(f"插件未安装: {plugin_id}")

    # 插件静态声明的镜像（读已装 artifact 的 manifest）；读不到当作没有。
    def _plugin_images(self, plugin_id: str) -> tuple[str, ...]:
        mods, _failures = self._discover_modules(record_source_failures=False)
        mod = next((item for item in mods if _resolve_plugin_id(item) == plugin_id), None)
        if mod is None:
            return ()
        try:
            return tuple(load_static_plugin_manifest(Path(mod["plugin_root"])).images)
        except (OSError, ValueError):
            return ()

    def _installed_ids(self) -> frozenset[str]:
        return installed_plugin_ids(self.installed_plugins_home) | frozenset(
            f"{source.plugin_name}@{source.marketplace}" for source in self._distribution.sources)

    async def _reconcile_changed(
        self, plugin_ids: frozenset[str] | None = None, *, defer_blocked: bool = False,
        ready: frozenset[str] = frozenset(),
    ) -> list[dict[str, object]]:
        """Reconcile changed inputs in the one formal Root and owner map."""
        if self._live_root is None:
            raise RuntimeError("local Loader 尚未建立 live Root；已知宿主迁移缺口阻止更新")
        # 残留排空只挡住它的依赖闭包：点名闭包内的插件直接拒绝，全量调和跳过它们。
        blocked = self._drain_blocked_plugins()
        if not defer_blocked and plugin_ids is not None and (busy := sorted(plugin_ids & blocked.keys())):
            raise OperationBusyError(self._drain_busy_text(busy[0], blocked[busy[0]]))
        results: list[dict[str, object]] = []
        if defer_blocked and plugin_ids is not None:
            for plugin_id in sorted(plugin_ids & blocked.keys()):
                if (skipped := self._drain_skip(plugin_id, self._selection.read())) is not None:
                    results.append(skipped)
            plugin_ids = plugin_ids.difference(blocked)
            if not plugin_ids:
                return results
        discovered_mods, _failures = self._discover_modules(
            record_source_failures=True,
        )
        discovered = {
            _resolve_plugin_id(mod): mod for mod in discovered_mods
        }
        manifest = plugin_choices(self._workspace, self._distribution.root)
        desired = {
            plugin_id
            for plugin_id, mod in discovered.items()
            if manifest.get(plugin_id, "@" not in plugin_id)
        }
        selection_ref = self._selection.read()
        selected_ids = set()
        selected_components: tuple[str, ...] = ()
        if selection_ref is not None:
            selected_components = self._selection_components(selection_ref)
            selected_ids = {
                cast(str, self._selection.read_input(ref)["plugin_id"])
                for ref in selected_components
            }
        explicitly_disabled = {
            plugin_id
            for plugin_id in selected_ids
            if manifest.get(plugin_id, "@" not in plugin_id) is False
        }
        # 1. 已提交但失去实例的输入先全部挂回同一图；PENDING 消费者不能
        # 阻止后面缺失的 provider 挂载。恢复读取已选归档，不另选当前源码。
        missing = tuple(
            ref for ref in selected_components
            if (plugin_id := cast(str, self._selection.read_input(ref)["plugin_id"]))
            not in self._active_generations
            and plugin_id not in explicitly_disabled
            and (plugin_ids is None or plugin_id in plugin_ids)
            and plugin_id not in blocked
            and not dependency_paths.restart_pending(plugin_id.partition("@")[0])
        )
        restored = self._selected_generations(
            missing, self._live_root, workspace=self._workspace,
            sources={}, register_live=False,
        )
        readiness_ids: set[str] = set()
        deferred: set[str] = set()
        for generation in restored.values():
            if result := await self._defer_candidate(generation, selection_ref, ready):
                results.append(result)
                deferred.add(generation.plugin_id)
                continue
            readiness_ids.add(generation.plugin_id)
            results.append(await self._update_live_generation(
                generation, None, expected_ref=selection_ref, check_readiness=False,
            ))
        for plugin_id in sorted((set(self._active_generations) | selected_ids) - desired):
            if plugin_ids is not None and plugin_id not in plugin_ids:
                continue
            if (skipped := self._drain_skip(plugin_id, selection_ref)) is not None:
                results.append(skipped)
                continue
            if plugin_id not in explicitly_disabled:
                active = self._active_generations.get(plugin_id)
                source_root = self._source_root_hint(plugin_id, active)
                self._remember_missing_source(plugin_id, active)
                results.append({
                    "plugin_id": plugin_id,
                    "publication_state": "source_unavailable",
                    "selection_ref": selection_ref,
                    "source_root": None if source_root is None else str(source_root),
                })
                continue
            result = await self._deactivate_plugin(plugin_id, expected_ref=selection_ref)
            selection_ref = cast(str, result["selection_ref"])
            results.append(result)
        for plugin_id in sorted(desired - deferred):
            if plugin_ids is not None and plugin_id not in plugin_ids:
                continue
            if plugin_id not in selected_ids:
                results.append({
                    "plugin_id": plugin_id,
                    "publication_state": "unselected_source",
                    "selection_ref": selection_ref,
                })
                continue
            active = self._active_generations.get(plugin_id)
            mod = discovered[plugin_id]
            if (
                active is not None
                and active.load_error is not None
                and active.fiber is None
                and active.state == "failed"
                and active.input_ref in selected_components
            ):
                results.append({
                    "plugin_id": plugin_id,
                    "publication_state": "failed_selected",
                    "error": (
                        str(active.load_error)
                        or type(active.load_error).__name__
                    ),
                })
                continue
            revision = await run_file_io(lambda: _source_revision(Path(mod["plugin_root"])))
            _config, config_revision = load_config(
                _resolve_plugin_data_dir(mod["name"], mod, self._workspace),
            )
            had_source_failure = (
                _source_failure_key_for_mod(mod) in self._source_failures
            )
            same_input = (
                active is not None
                and active.state == "active"
                and active.fiber is not None
                and active.fiber.state in {FiberState.ACTIVE, FiberState.PENDING}
                and active.config_revision == config_revision
                and (
                    active.source_revision == revision
                    # 安装路径可原位变化；与加载时的摘要比较，不能将同一路径重读两遍。
                    or active.runtime_revision == await run_file_io(lambda:
                        _source_revision(Path(mod["plugin_root"]), runtime_only=True))
                )
            )
            if same_input and not had_source_failure:
                if active.fiber.state is FiberState.PENDING:
                    readiness_ids.add(plugin_id)
                continue
            if (skipped := self._drain_skip(plugin_id, selection_ref)) is not None:
                results.append(skipped)
                continue
            generation = await self._prepare_one_with_source_diagnostics(
                mod,
            )
            if generation is None:
                results.append({
                    "plugin_id": plugin_id,
                    "publication_state": "source_unavailable",
                    "selection_ref": selection_ref,
                })
                continue
            if same_input:
                # A disappeared source can be revalidated without replacing an
                # unrelated live generation merely to clear its old diagnostic.
                await self._dispose_generation(generation, state="discarded")
                if active.fiber.state is FiberState.PENDING:
                    readiness_ids.add(plugin_id)
                continue
            result = await self._defer_candidate(generation, selection_ref, ready)
            if result is None:
                result = await self._update_live_generation(generation, active, expected_ref=selection_ref)
            selection_ref = cast(str, result["selection_ref"])
            results.append(result)
        # 2. 现有依赖图完成激活后，按本次实际恢复范围报告最终就绪。
        # 等排空中提供方的消费者由后台续接启用新代后再就绪，不计入本次。
        for plugin_id in sorted(readiness_ids - self._drain_blocked_plugins().keys()):
            self._require_local_generation_ready(self._active_generations[plugin_id], notify=True)
        return results

    async def _defer_candidate(
        self, generation: PluginGeneration, selection_ref: str | None, ready: frozenset[str],
    ) -> dict[str, object] | None:
        """未就绪不保留候选 owner。下轮按实际源码、选择与启停意图重新准备。"""
        plugin_id = generation.plugin_id
        images = generation.static_manifest.images if generation.static_manifest else ()
        if ready.issuperset(images):
            if not await self._restart_required(ResolvedPluginSource(
                generation.code_dir, generation.source_type, plugin_name=plugin_id.partition("@")[0],
            )):
                return None
            replacement = self._generation_input_ref(generation)
            if not self._selection_contains(selection_ref, replacement):
                selection_ref = self._commit_plugin_selection(selection_ref, plugin_id, replacement)
            result: dict[str, object] = {"publication_state": "restart_required"}
        else:
            result = {"publication_state": "images_pending", "images": images}
        await self._dispose_generation(generation, state="discarded")
        return {**result, "plugin_id": plugin_id, "selection_ref": selection_ref}

    async def _update_live_generation(
        self,
        generation: PluginGeneration,
        previous: PluginGeneration | None,
        *,
        expected_ref: str | None,
        update_id: str | None = None,
        accepted: asyncio.Future[UpdateStatus] | None = None,
        config_request_id: str | None = None,
        check_readiness: bool = True,
    ) -> dict[str, object]:
        """Commit B, drain A, and mount B on the same live Root."""
        root = self._live_root
        if root is None:
            raise RuntimeError("正式 live Root 尚未建立")
        try:
            if (source := self._drain_blocked_plugins().get(generation.plugin_id)) is not None:
                raise OperationBusyError(self._drain_busy_text(generation.plugin_id, source))
            replacement_ref = self._generation_input_ref(generation)
            if (
                previous is not None
                and previous.input_ref == replacement_ref
                and self._selection_contains(expected_ref, replacement_ref)
                and self._generation_is_locally_ready(previous)
            ):
                self._check_operation_commit()
                await self._dispose_generation(generation, state="discarded")
                if update_id is not None and accepted is not None and not accepted.done():
                    accepted.set_result(self.read_update(update_id))
                return {
                    "plugin_id": generation.plugin_id,
                    "old_generation": previous.generation_id,
                    "new_generation": previous.generation_id,
                    "selection_ref": cast(str, expected_ref),
                    "publication_state": "active",
                }
            # 换代时旧代仍在服务就先导入新代；导入失败不提交选择，也不退役旧代。
            if previous is not None and generation.instance is None:
                await self._load_live_generation(generation)
            operation = self._check_operation_commit()
            if previous is None and self._selection_contains(expected_ref, replacement_ref):
                # 恢复已选实例不产生新的输入选择或重复发布记录。
                if self._selection.read() != expected_ref:
                    raise SelectionConflictError("stable 基线已变化")
                selection_ref = cast(str, expected_ref)
                operation.committed = selection_ref
            else:
                selection_ref = self._commit_plugin_selection(expected_ref, generation.plugin_id, replacement_ref)
            if config_request_id is not None:
                self._reload_journal.finish_config_update(config_request_id, "selected")
                self._publish_config_update(config_request_id)
            affected = self._capture_local_readiness(() if previous is None else (previous,))
            handoff = Handoff(replacement_ref, update_id, config_request_id)
            deferred = previous is not None and handoff.defer(affected)
            if deferred:
                await self._dispose_generation(generation, state="discarded")
                self._check_operation_commit()
                self._defer_handoff(generation.plugin_id, handoff)
            if update_id is not None and accepted is not None and not accepted.done():
                accepted.set_result(self.read_update(update_id))
            if not self._operation_can_continue():
                raise OperationTimeoutError(operation)
            if previous is not None and (deferred or not await self._retire_or_hand_off(previous, generation, handoff)):
                return {
                    "plugin_id": generation.plugin_id,
                    "old_generation": previous.generation_id,
                    "new_generation": None,
                    "selection_ref": selection_ref,
                    "publication_state": "handoff_pending",
                    "message": self._handoff_message(generation.plugin_id),
                }
            if not self._operation_can_continue():
                raise OperationTimeoutError(operation)
            await self._start_local_generation(
                generation, affected=affected, check_readiness=check_readiness,
            )
            return {
                "plugin_id": generation.plugin_id,
                "old_generation": None if previous is None else previous.generation_id,
                "new_generation": generation.generation_id,
                "selection_ref": selection_ref,
                "publication_state": "active",
            }
        except BaseException:
            retained_pre_fiber_failure = (
                generation.load_error is not None
                and generation.fiber is None
                and generation.state == "failed"
                and self._active_generations.get(generation.plugin_id) is generation
            )
            selected_ref = self._selection.read()
            retained_failed_fiber = (
                generation.fiber is not None
                and generation.fiber.state == FiberState.FAILED
                and generation.fiber.error is not None
                and generation.input_ref is not None
                and self._selection_contains(selected_ref, generation.input_ref)
                and self._active_generations.get(generation.plugin_id) is generation
            )
            if retained_failed_fiber:
                generation.load_error = generation.fiber.error
                generation.state = "failed"
                await self._dispose_generation(
                    generation, state="failed", retain_selected_failed=True,
                )
            elif not retained_pre_fiber_failure and (
                generation.state != "active"
                or self._active_generations.get(generation.plugin_id) is generation
            ):
                try:
                    await self._dispose_generation(generation, state="discarded")
                except BaseException:
                    # Selection B remains committed; the draining owner is retained for explicit retry.
                    raise
            raise

    def _selection_contains(self, selection_ref: str | None, input_ref: str) -> bool:
        """Check the exact persisted selection without accepting a missing one."""
        return selection_ref is not None and input_ref in self._selection_components(selection_ref)

    def _generation_is_locally_ready(self, generation: PluginGeneration) -> bool:
        """Return readiness for an already-owned local generation."""
        if (
            generation.state != "active"
            or generation.fiber is None
            or generation.fiber.state != FiberState.ACTIVE
        ):
            return False
        try:
            self._require_local_generation_ready(generation)
        except RuntimeError:
            return False
        return True

    # 退役旧代只用本次操作剩余期限的一半等在途调用，另一半留给启动新代；等不完时旧代已停止接纳，
    # 调用与资源原样保留，丢弃本次准备的新代，"旧调用结束→启用已选新代"交给宿主后台续接。
    async def _retire_or_hand_off(
        self, previous: PluginGeneration, generation: PluginGeneration, handoff: Handoff,
    ) -> bool:
        try:
            with reserve_retirement(handoff.branch), self._bounded_drain():
                await self._dispose_generation(previous, state="retired")
        except BaseException as error:
            if self._stopping or not _drain_timed_out(error):
                raise
            await self._dispose_generation(generation, state="discarded")
            handoff.timed_out = True
            _ = handoff.defer(self._capture_local_readiness((previous,)))
            self._defer_handoff(previous.plugin_id, handoff)
            return False
        return True

    # 把本操作里的排空等待收窄到剩余期限的一半；消费者的排空经同一上下文继承。
    @contextmanager
    def _bounded_drain(self) -> Iterator[None]:
        operation = current_operation.get()
        now = asyncio.get_running_loop().time()
        token = drain_deadline.set(
            None if operation is None else now + max(0.0, operation.deadline - now) / 2,
        )
        try:
            yield
        finally:
            drain_deadline.reset(token)

    # 登记一次后台续接；停机后不再登记，同一插件只保留一个。
    def _defer_handoff(self, plugin_id: str, handoff: Handoff) -> None:
        if self._stopping or plugin_id in self._handoffs:
            raise RuntimeError(f"无法登记插件换代续接: {plugin_id}")
        handoff.task = asyncio.create_task(
            self._continue_handoff(plugin_id, handoff), name=f"plugin-handoff:{plugin_id}", context=TaskContext(),
        )
        self._handoffs[plugin_id] = handoff
        handoff.task.add_done_callback(lambda done: self._handoff_finished(plugin_id, done))
        logger.info("%s", self._handoff_message(plugin_id))
        self._notify_updates(handoff.update_id)

    def _handoff_finished(self, plugin_id: str, task: asyncio.Task[None]) -> None:
        handoff = self._handoffs.get(plugin_id)
        if handoff is not None and handoff.task is task:
            handoff.reservation.close()
            del self._handoffs[plugin_id]
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("插件 %s 的新版本续接失败，需显式 retry: %s", plugin_id, error)
        self._notify_updates(None if handoff is None else handoff.update_id)

    async def _continue_handoff(self, plugin_id: str, handoff: Handoff) -> None:
        def overdue() -> None:
            handoff.overdue = True
            self._notify_updates(handoff.update_id)

        # 同原排空预算，单次唤醒观察者，不延长操作期限，也不强退调用。
        alarm = asyncio.get_running_loop().call_later(self.POST_PUBLISH_TIMEOUT_SECONDS / 2, overdue)
        try:
            await self._drive_handoff(plugin_id, handoff)
        except BaseException as error:
            if self._stopping and isinstance(error, asyncio.CancelledError):
                raise
            handoff.outcome = "failed"
            # 业务异常正文可能含凭据，跨边界只返回准确阶段和异常类型。
            reason = f"后台换代失败，阶段为{handoff.stage}（{type(error).__name__[:80]}），请检查后显式恢复"
            self._remember_handoff(plugin_id, handoff, reason)
            try:
                if handoff.update_id is not None:
                    self._record_update_failure(handoff.update_id, handoff.input_ref, reason)
                if handoff.config_request_id is not None:
                    self._reload_journal.finish_config_update(handoff.config_request_id, "failed", reason)
            except Exception as journal_error:
                raise BaseExceptionGroup("换代与失败记录均未完成", [error, journal_error]) from None
            raise
        else:
            if not self._stopping:
                self._remember_handoff(plugin_id, handoff)
        finally:
            alarm.cancel()

    def _remember_handoff(self, plugin_id: str, handoff: Handoff, error: str = "") -> None:
        _ = self._last_handoffs.pop(plugin_id, None)
        if len(self._last_handoffs) >= 64:
            del self._last_handoffs[next(iter(self._last_handoffs))]
        self._last_handoffs[plugin_id] = HandoffResult(
            handoff.update_id, {**handoff.summary(handoff.outcome), "error": error},
        )

    # 旧代调用全部结束后排队进入普通插件操作完成换代；仍有调用超出期限就回去继续等。
    async def _drive_handoff(self, plugin_id: str, handoff: Handoff) -> None:
        while not self._stopping:
            # 1. 等待本批实际许可释放或开始协作监听，不等整个 Task 或整张图。
            await handoff.wait()
            if self._stopping:
                return
            # 2. 排队超时说明别的操作还在进行，重启待定就等准入重开；两者都回到第 1 步。
            label = f"启用 {plugin_id} 的新版本"
            try:
                async with self._admitted(label):
                    operation = self._start_operation(
                        lambda: self._finish_handoff(plugin_id, handoff), label=label, background=True,
                        update_id=handoff.update_id, resuming=True,
                    )
            except OperationBusyError:
                continue
            except RestartRejectedError:
                handoff.pause()
                await self._restart_gate.wait_until_open()
                continue
            # 只有排队失败可以重排。插件运行时抛出同名异常也必须结算。
            if await self._observe(operation):
                return

    # 续接操作：先看当前启停选择，已显式停用就走停用路径只关闭旧 owner 并移出运行选择；
    # 否则选择仍含该插件就关闭旧 owner 并按已选输入启动新代，期间已卸载就只关闭旧代。
    async def _finish_handoff(self, plugin_id: str, handoff: Handoff) -> bool:
        handoff.stage = "核对选择"
        disabled = self._explicitly_disabled(plugin_id)
        selection_ref = self._selection.read()
        selected = () if selection_ref is None else tuple(
            ref for ref in self._selection_components(selection_ref)
            if self._selection.read_input(ref).get("plugin_id") == plugin_id
        )
        handoff.outcome = "superseded" if disabled or handoff.input_ref not in selected else "active"
        if handoff.outcome == "superseded" and handoff.update_id is not None and handoff.input_ref is not None:
            self._reload_journal.supersede_update(handoff.update_id)
        active = self._active_generations.get(plugin_id)
        if (not disabled and not self._draining_generations.get(plugin_id) and active is not None
                and active.input_ref in selected and self._generation_is_locally_ready(active)):
            self._finish_recovered_config_updates()
            return True
        try:
            handoff.stage = "关闭旧版本"
            with self._bounded_drain():
                if disabled:
                    affected = self._capture_local_readiness(() if active is None else (active,))
                    if handoff.defer(affected):
                        # 停用也先提交选择，再等待旧调用。包列表会看到已落地的制品，
                        # 重复的同版本命令可直接返回原 ID，不再尝试安装。
                        if selected:
                            _ = self._commit_plugin_selection(selection_ref, plugin_id, None)
                        return False
                    with reserve_retirement(affected):
                        await self._reconcile_disabled_and_drain(plugin_id)
                elif selected:
                    result = await self._retry_runtime_recovery(plugin_id, handoff=handoff)
                    if result["publication_state"] == "handoff_pending":
                        return False
                    if result["publication_state"] == "restart_required" and handoff.outcome == "active":
                        handoff.outcome = "restart_required"
                        if handoff.update_id is not None:
                            self._reload_journal.require_contract_restart(handoff.update_id)
                elif active is not None:
                    await self._dispose_generation(active, state="retired")
                for generation in tuple(self._draining_generations.get(plugin_id, ())):
                    await self._dispose_generation(generation, state="retired")
        except BaseException as error:
            if self._stopping or not _drain_timed_out(error):
                raise
            handoff.timed_out = True
            _ = handoff.defer(self._capture_local_readiness(tuple(self._draining_generations.get(plugin_id, ()))))
            self._notify_updates(handoff.update_id)
            return False
        # 配置换代的回执停在 selected：新代就绪后按实际实例结算，免得挡住之后的离线发布。
        handoff.stage = "结算配置"
        self._finish_recovered_config_updates()
        return True

    # 只看换代时实际受影响的分支；状态读取不另扫全图。
    def _handoff_fibers(self, plugin_id: str) -> tuple[Fiber, ...]:
        handoff = self._handoffs.get(plugin_id)
        if handoff is None:
            return ()
        return tuple(dict.fromkeys(fiber for fiber, _, _ in Fiber.handoff_calls(handoff.branch)))

    def _handoff_message(self, plugin_id: str) -> str:
        return str(self._handoffs[plugin_id].view(plugin_id, disabled=self._explicitly_disabled(plugin_id))["message"])

    def _supersede_pending(self, plugin_id: str) -> None:
        pending = self._handoffs.get(plugin_id)
        if (pending is not None and not pending.task.done()
                and pending.update_id is not None and pending.input_ref is not None):
            self._reload_journal.supersede_update(pending.update_id)

    # 持久启停选择里关掉的插件；没有选择行时与调和同一默认：内置身份启用、带 @ 的安装身份不启用。
    def _explicitly_disabled(self, plugin_id: str) -> bool:
        return plugin_choices(self._workspace, self._distribution.root).get(plugin_id, "@" not in plugin_id) is False

    # 残留排空占住的插件 -> 占住它的排空插件：旧代及其消费者，加上它们仍固定持有的上游提供方。
    # 换代这些插件会等同一批调用或撞上仍被持有的服务；闭包外的插件照常更新。
    def _drain_blocked_plugins(self) -> dict[str, str]:
        root = self._live_root
        blocked: dict[str, str] = {}
        for plugin_id in sorted({*self._handoffs, *(key for key, items in self._draining_generations.items() if items)}):
            owners = tuple(
                fiber for generation in self._draining_generations.get(plugin_id, ())
                for fiber in self._generation_fibers(generation)
            )
            if root is not None and owners:
                # 固定边找仍持有旧服务的消费者，声明边找等新代服务的消费者，再加它们持有的上游。
                holders = (*owners, *root.consumers(owners), *root.consumers(owners, declared=True))
                owners = (*holders, *root.providers(holders))
            for fiber in owners:
                if fiber.runtime is not None:
                    _ = blocked.setdefault(fiber.runtime.plugin_id, plugin_id)
            _ = blocked.setdefault(plugin_id, plugin_id)
        return blocked

    def _drain_busy_text(self, plugin_id: str, source: str) -> str:
        holder = "它的旧版本" if source == plugin_id else f"与它有依赖关系的 {source} 的旧版本"
        if source in self._handoffs:
            return f"{plugin_id} 暂不能换代：{holder}还在排空（{self._handoff_message(source)}），完成后再试"
        return f"{plugin_id} 暂不能换代：{holder}仍有未关闭的资源 owner；必须显式 retry/terminate"

    # 全量调和里落在排空闭包内的插件本次跳过，结果如实报告被谁占住。
    def _drain_skip(self, plugin_id: str, selection_ref: str | None) -> dict[str, object] | None:
        source = self._drain_blocked_plugins().get(plugin_id)
        if source is None:
            return None
        return {"plugin_id": plugin_id, "publication_state": "draining", "selection_ref": selection_ref,
                "message": self._drain_busy_text(plugin_id, source)}

    # 在本进程（Core）的环境里检测前置条件；检测可能连 Workload Controller，放到线程里。
    async def unmet_prerequisites(self, needs: list[str]) -> list[str]:
        declared = parse_needs(needs, "前置条件检测请求")
        return await asyncio.to_thread(unmet, declared)

    async def set_plugin_enabled(
        self, plugin_id: str, enabled: bool, *, if_update: str | None = None,
    ) -> dict[str, object]:
        if enabled and if_update is not None:
            raise ValueError("更新条件只适用于停用")
        images: tuple[str, ...] = ()
        disabled = False
        if enabled:
            async with self._admitted(f"检查 {plugin_id}"):
                self.require_installed_plugin(plugin_id)
                images = self._plugin_images(plugin_id)
                disabled = self._explicitly_disabled(plugin_id)
            if images:
                await asyncio.shield(self.prepare_images(images))
        return await self._run_operation(lambda: self._set_plugin_enabled(plugin_id, enabled, images, disabled, if_update),
                                         label=f"{'启用' if enabled else '停用'} {plugin_id}")

    # 用户启停：写入持久选择后在同一 live Root 内生效，公开合同变化才留到重启。
    async def _set_plugin_enabled(
        self, plugin_id: str, enabled: bool, images: tuple[str, ...], disabled: bool, if_update: str | None,
    ) -> dict[str, object]:
        # 1. 只接受已安装或发行版自带的插件，选择与 CLI plugin-enable 同源。
        self.require_installed_plugin(plugin_id)
        # 兼容旧客户端的条件停用仅对原来那次等待有效。重新选择同一输入也不延续许可。
        pending = self._handoffs.get(plugin_id)
        if if_update is not None:
            update = self._reload_journal.update(if_update)
            if (pending is None or pending.task.done() or pending.update_id != if_update
                    or update.plugin_id != plugin_id or update.input_ref is None or update.superseded
                    or pending.input_ref != update.input_ref or self._explicitly_disabled(plugin_id)
                    or not self._selection_contains(self._selection.read(), update.input_ref)
                    or (pointers := read_pointers(update.plugin_base, validate_content=False)) is None
                    or pointers.stable != update.candidate or pointers.latest != update.candidate
                    or (update.package is not None and update.package.head != await run_file_io(
                        lambda: installed_head(self.installed_plugins_home, plugin_id)))):
                raise SelectionConflictError(f"{plugin_id} 的安装选择已变化，不能按原请求停用")
        else:
            await self._settle_before_choice(plugin_id)
        # 外部前置条件（docker、命令行工具）曾未满足而被关闭的插件，启用前重新检测。
        if enabled:
            if pending is not None:
                raise OperationBusyError(self._drain_busy_text(plugin_id, plugin_id))
            if images != self._plugin_images(plugin_id) or (images and disabled != self._explicitly_disabled(plugin_id)):
                raise RuntimeError("镜像声明或启停选择已改变，请重新启用")
            await run_file_io(lambda: check_before_enable(self._workspace, plugin_id, installed_head(self.installed_plugins_home, plugin_id)))
        self._check_operation_commit()
        _ = set_plugin_choice(self._workspace, plugin_id, enabled=enabled, distribution=self._distribution.root)
        if not enabled:
            self._supersede_pending(plugin_id)
        # 只在确实还等一批许可时委托续接。操作可能已经完成，结束回调尚未来得及摘除记录。
        if if_update is not None and pending is not None and pending.batch and not pending.task.done():
            self._notify_updates()
            return {"plugin_id": plugin_id, "publication_state": "handoff_pending",
                    "message": self._handoff_message(plugin_id)}
        # 2. 停用沿用排空路径，依赖它的插件由组合图转入等待。
        if not enabled:
            await self._reconcile_disabled_and_drain(plugin_id)
            self._notify_updates()
            return {"plugin_id": plugin_id, "publication_state": "disabled"}
        # 3. 已选中的输入按变化调和；调和不报告未变化的插件，已在运行即视为启用完成。
        results = await self._reconcile_changed(frozenset({plugin_id}), ready=frozenset(images))
        result: dict[str, object] | None = next((item for item in results if item.get("plugin_id") == plugin_id), None)
        if result is None and plugin_id in self._active_generations:
            result = {"plugin_id": plugin_id, "publication_state": "unchanged"}
        # 4. 只有确实未选入的插件才按安装路径准备新 generation。
        elif result is None or result.get("publication_state") == "unselected_source":
            result = await self._select_enabled(plugin_id, frozenset(images))
        self._notify_updates()
        return result

    async def _settle_before_choice(self, plugin_id: str) -> None:
        """上次提交后若附属记录写入失败，先补齐同一决定，避免绕过检查或日后覆盖本次选择。"""
        self._check_operation_commit()
        settled = await run_file_io(lambda: self._reload_journal.settle_orphaned_installs(
            self.installed_plugins_home, plugin_id=plugin_id,
        ))
        for identity, _, _ in settled:
            self._notify_updates(identity)
        self._check_operation_commit()

    # 把重新启用的插件准备为新 generation 并挂入当前 Root。
    async def _select_enabled(self, plugin_id: str, ready: frozenset[str]) -> dict[str, object]:
        mods, _failures = self._discover_modules(record_source_failures=True)
        mod = next((item for item in mods if _resolve_plugin_id(item) == plugin_id), None)
        if mod is None:
            return {"plugin_id": plugin_id, "publication_state": "source_unavailable"}
        generation = await self._prepare_one_with_source_diagnostics(mod)
        if generation is None:
            return {"plugin_id": plugin_id, "publication_state": "source_unavailable"}
        expected_ref = self._selection.read()
        if result := await self._defer_candidate(generation, expected_ref, ready):
            return result
        return await self._update_live_generation(generation, None, expected_ref=expected_ref)

    async def reconcile_disabled_and_drain(self, plugin_id: str) -> None:
        await self._run_operation(lambda: self._reconcile_disabled_and_drain(plugin_id), label=f"停用并排空 {plugin_id}")

    async def _reconcile_disabled_and_drain(self, plugin_id: str) -> None:
        manifest = plugin_choices(self._workspace, self._distribution.root)
        if manifest.get(plugin_id, False):
            raise RuntimeError(f"插件尚未禁用: {plugin_id}")
        for generation in tuple(self._draining_generations.get(plugin_id, ())):
            await self._dispose_generation(generation, state="retired")
        selection_ref = self._selection.read()
        selected = False
        if selection_ref is not None:
            selected = any(
                self._selection.read_input(ref).get("plugin_id") == plugin_id
                for ref in self._selection_components(selection_ref)
            )
        if selected:
            _ = await self._deactivate_plugin(plugin_id, expected_ref=selection_ref)
        elif (active := self._active_generations.get(plugin_id)) is not None:
            # 停用选择已经提交，等待结束后只需退役仍在服务的旧代。
            self._check_operation_commit()
            await self._dispose_generation(active, state="retired")
        for generation in tuple(self._draining_generations.get(plugin_id, ())):
            await self._dispose_generation(generation, state="retired")
        if self._draining_generations.get(plugin_id):
            raise RuntimeError(f"插件仍有未关闭的资源 owner，须先 recovery/terminate: {plugin_id}")

    async def _deactivate_plugin(
        self, plugin_id: str, *, expected_ref: str | None = None,
        accepted: asyncio.Future[dict[str, object]] | None = None,
        clear_adoption: bool = False,
    ) -> dict[str, object]:
        """Remove one generation from the selection and the same live Root."""
        active = self._active_generations.get(plugin_id)
        if expected_ref is None:
            expected_ref = self._selection.read()
        selection_ref = self._commit_plugin_selection(expected_ref, plugin_id, None, clear_adoption=clear_adoption)
        if accepted is not None and not accepted.done():
            accepted.set_result({
                "plugin_id": plugin_id,
                "state": "accepted",
                "selection_ref": selection_ref,
            })
        if active is not None:
            await self._dispose_generation(active, state="retired")
        return {
            "plugin_id": plugin_id, "old_generation": None if active is None else active.generation_id,
            "new_generation": None, "selection_ref": selection_ref,
            "publication_state": "disabled",
        }


    async def retry_runtime_recovery(self, plugin_id: str) -> dict[str, object]:
        return await self._run_operation(lambda: self._retry_runtime_recovery(plugin_id), label=f"恢复 {plugin_id}")

    async def _retry_runtime_recovery(self, plugin_id: str, *, handoff: Handoff | None = None) -> dict[str, object]:
        """关闭保留的局部 owner 后重新加载当前已选安装模块。"""
        if handoff is None and plugin_id in self._handoffs:
            return {"plugin_id": plugin_id, "publication_state": "handoff_pending",
                    "message": self._handoff_message(plugin_id)}
        root = self._live_root
        selection_ref = self._selection.read()
        if root is None or selection_ref is None:
            raise RuntimeError("没有该插件的局部 live retry selection")
        selected = tuple(
            ref for ref in self._selection_components(selection_ref)
            if self._selection.read_input(ref)["plugin_id"] == plugin_id
        )
        if len(selected) != 1:
            raise RuntimeError("selection 未提供该插件的唯一局部重试输入")
        record = self._selection.read_input(selected[0])
        if await self._restart_required(ResolvedPluginSource(
            Path(str(record["code"])), cast(Literal["builtin", "installed"], record["source_type"]),
            plugin_name=plugin_id.partition("@")[0],
        )):
            return {"plugin_id": plugin_id, "publication_state": "restart_required"}
        owners: list[PluginGeneration] = []
        active = self._active_generations.get(plugin_id)
        if active is not None:
            owners.append(active)
        owners.extend(self._draining_generations.get(plugin_id, ()))
        unique_owners = tuple(
            owner for index, owner in enumerate(owners)
            if not any(owner is prior for prior in owners[:index])
        )
        affected = self._capture_local_readiness(unique_owners)

        async def close_owners() -> None:
            self._check_operation_commit()
            for owner in unique_owners:
                await self._dispose_generation(owner, state="retired")
            self._check_operation_commit()

        if handoff is None:
            # 显式恢复沿用清理优先的顺序，损坏的新输入不能阻止清理旧 owner。
            with reserve_retirement(affected):
                await close_owners()
        else:
            if handoff.defer(affected):
                return {"plugin_id": plugin_id, "publication_state": "handoff_pending"}
            handoff.stage = "核对和导入已选输入"
        fresh = self._selected_generations(
            selected, root, workspace=self._workspace, sources={}, register_live=False,
        )[plugin_id]
        try:
            if handoff is not None:
                if (fresh.source_revision != record["source_revision"]
                        or fresh.config_revision != record["config_revision"]
                        or self._selection.read() != selection_ref):
                    raise SelectionConflictError(f"{plugin_id} 换代等待期间输入已变更，请重新加载")
                # 最后一次检查后的导入也在保留范围内，不获取正式资源。失败时保持旧服务。
                with reserve_retirement(affected):
                    await self._load_live_generation(fresh)
                    handoff.stage = "关闭旧版本"
                    await close_owners()
                handoff.stage = "启动新版本"
            await self._start_local_generation(fresh, affected=affected)
        except BaseException:
            retained_pre_fiber_failure = (
                fresh.load_error is not None
                and fresh.fiber is None
                and fresh.state == "failed"
                and self._active_generations.get(fresh.plugin_id) is fresh
            )
            if not retained_pre_fiber_failure:
                try:
                    await self._dispose_generation(fresh, state="discarded")
                except BaseException:
                    raise
            raise
        if handoff is None:
            self._finish_recovered_config_updates()
            last = self._last_handoffs.get(plugin_id)
            if (last is not None and last.summary["phase"] == "failed"
                    and last.summary["input_ref"] == fresh.input_ref):
                last.summary["phase"] = "recovered"
        return {
            "plugin_id": plugin_id,
            "publication_state": "recovered",
            "generation_id": fresh.generation_id,
            "retry_receipt": "selected-local-generation-retried",
        }


    def plugin_status(self) -> dict[str, object]:
        """展示制品库存、bundle 选择、generation 与当前操作。"""
        manifest = plugin_choices(self._workspace, self._distribution.root)
        selection_ref = self._selection.read()
        selected_refs: dict[str, str] = {}
        if selection_ref is not None:
            for input_ref in self._selection_components(selection_ref):
                descriptor = self._selection.read_input(input_ref)
                plugin_id = descriptor.get("plugin_id")
                if not isinstance(plugin_id, str):
                    raise TypeError("selection 输入缺少 plugin_id")
                if plugin_id in selected_refs:
                    raise RuntimeError(f"selection 重复包含插件: {plugin_id}")
                selected_refs[plugin_id] = input_ref

        def cleanup_pending(generation: PluginGeneration) -> bool:
            return any(
                item is generation
                for item in self._draining_generations.get(generation.plugin_id, ())
            )

        def error_text(generation: PluginGeneration) -> str | None:
            if generation.load_error is None:
                return None
            return str(generation.load_error) or type(generation.load_error).__name__

        def generation_status(generation: PluginGeneration) -> dict[str, object]:
            return {
                "generation_id": generation.generation_id,
                "input_ref": generation.input_ref,
                "state": generation.state,
                "load_error": error_text(generation),
                "cleanup_pending": cleanup_pending(generation),
                "fiber_state": (
                    None if generation.fiber is None else generation.fiber.state.value
                ),
            }

        operation_view = None if self._operation is None else self._operation.status()
        operation_plugin_id = (
            None if operation_view is None else operation_view["plugin_id"]
        )

        disabled_reasons, disabled_problem = load_disabled(self._workspace)
        installed = self._installed_ids()
        plugin_ids = (
            set(installed) | set(manifest)
            | set(selected_refs)
            | set(self._active_generations)
            | set(self._draining_generations)
        )
        if operation_plugin_id is not None:
            plugin_ids.add(operation_plugin_id)
        plugins: list[dict[str, object]] = []
        for plugin_id in sorted(plugin_ids):
            active = self._active_generations.get(plugin_id)
            draining = tuple(self._draining_generations.get(plugin_id, ()))
            disabled_reason = None
            if "@" not in plugin_id:
                cache_exists = False
            else:
                plugin_name, marketplace = _split_installed_plugin_id(plugin_id)
                base = self.installed_plugins_home / "cache" / marketplace / plugin_name
                cache_exists = base.exists()
                reason = disabled_reasons.get(plugin_id)
                if cache_exists and manifest.get(plugin_id) is False and reason and reason.get("head"):
                    # 包按固定提交 detached checkout。状态查询不启动 git，也不把旧制品的原因
                    # 显示在后来手动停用的另一版上。
                    try:
                        pointers = read_pointers(base, validate_content=False)
                        if pointers is not None and pointers.stable.path is not None:
                            head = base / pointers.stable.path / ".git" / "HEAD"
                            if head.read_text(encoding="ascii").strip() == reason["head"]:
                                disabled_reason = reason["reason"]
                    except (OSError, ValueError):
                        disabled_problem = disabled_problem or f"无法核对 {plugin_id} 停用原因对应的制品"
            plugins.append({
                "plugin_id": plugin_id,
                "installed": plugin_id in installed,
                "enabled": manifest.get(plugin_id),
                "selected_ref": selected_refs.get(plugin_id),
                "selected_distribution_source": (
                    self._selection.read_input(selected_refs[plugin_id]).get("distribution_source")
                    if plugin_id in selected_refs else None
                ),
                "distribution_available": any(
                    f"{source.plugin_name}@{source.marketplace}" == plugin_id
                    for source in self._distribution.sources
                ),
                "cache_exists": cache_exists,
                "disabled_reason": disabled_reason,
                "draining_generations": [generation_status(item) for item in draining],
                # 已受理、等旧版本调用结束后自动启用新版本的后台续接。
                "handoff": None if plugin_id not in self._handoffs else self._handoffs[plugin_id].view(
                    plugin_id, disabled=manifest.get(plugin_id, "@" not in plugin_id) is False,
                ),
                "last_handoff": (dict(self._last_handoffs[plugin_id].summary)
                                 if plugin_id in self._last_handoffs else None),
                # Keep the original flat projection for existing status consumers.
                "generation_id": None if active is None else active.generation_id,
                "input_ref": None if active is None else active.input_ref,
                "state": None if active is None else active.state,
                "load_error": None if active is None else error_text(active),
                "cleanup_pending": (
                    False if active is None else cleanup_pending(active)
                ),
                "fiber_state": (
                    None if active is None or active.fiber is None
                    else active.fiber.state.value
                ),
                "version": None if active is None or active.static_manifest is None else active.static_manifest.version,
                "description": str(getattr(active.instance, "desc", "")) if active is not None else "",
            })
        source_failures = [
            {
                "source_root": str(failure.source_root),
                "source_type": failure.source_type,
                "phase": failure.phase,
                "error_type": failure.error_type,
                "error_text": failure.error_text,
                "plugin_id": failure.plugin_id,
            }
            for failure in sorted(
                self._source_failures.values(),
                key=lambda item: (str(item.source_root), item.source_type),
            )
        ]
        return {
            "selection_ref": selection_ref,
            "selection_components": list(selected_refs.values()),
            "plugins": plugins,
            # 前置条件原因记录损坏时给出可见提示（条目按"未知，需重新检测"处理）。
            "disabled_reasons_problem": disabled_problem,
            "source_failures": source_failures,
            "operation": operation_view,
            "preset": self._preset_status(manifest, selected_refs),
        }

    # preset 声明且启用的行必须在选择中；发行版命名空间里启用、既不被发行版自带、也没有被选择的已安装输入，
# 才汇报为退役（没有任何可用来源）；已从外置仓库装上并被选择的是换了代码来源，不算退役。
    def _preset_status(
        self, choices: Mapping[str, bool], selected_refs: Mapping[str, str],
    ) -> dict[str, object] | None:
        root = self._distribution.root
        if root is None:
            return None
        provided = {f"{source.plugin_name}@{source.marketplace}" for source in self._distribution.sources}
        marketplaces = {source.marketplace for source in self._distribution.sources}
        selected_names = {plugin_id.rpartition("@")[0] for plugin_id in selected_refs}
        installed_selected = {
            plugin_id for plugin_id, ref in selected_refs.items()
            if self._selection.read_input(ref)["source_type"] == "installed"
        }
        return {
            "bundle": os.environ.get("AKASHIC_PLUGIN_BUNDLE", "base"),
            "missing": sorted(
                plugin_id for plugin_id in preset_plugin_ids(root)
                if choices.get(plugin_id, False) and plugin_id not in selected_refs
                and plugin_id.rpartition("@")[0] not in selected_names
            ),
            "retired": sorted(
                plugin_id for plugin_id, enabled in choices.items()
                if enabled and plugin_id.rpartition("@")[2] in marketplaces and plugin_id not in provided
                and plugin_id not in installed_selected
            ),
        }


    async def _prepare_one(
        self,
        mod: dict[str, str],
    ) -> PluginGeneration | None:
        """准备当前安装输入，不导入或挂载插件代码。"""
        plugin_id = _resolve_plugin_id(mod)
        if plugin_choices(self._workspace, self._distribution.root).get(plugin_id, "@" not in plugin_id) is False:
            return None
        selection_ref = self._selection.read()
        selected_ids = set() if selection_ref is None else {
            self._selection.read_input(ref)["plugin_id"] for ref in self._selection_components(selection_ref)
        }
        prepared = await run_file_io(lambda: prepare_plugin_input(
            mod, workspace=self._workspace, selection=self._selection, initial=plugin_id not in selected_ids,
        ))
        plugin_id = prepared.plugin_id
        # 1. Preparation owns only the returned generation; no candidate Root is built.
        namespace = secrets.token_hex(12)
        module_path = f"_akashic_input_{namespace}"
        generation_id = f"{plugin_id}:input:{namespace}"
        scope = PluginScope(plugin_id, generation_id=generation_id)
        source = PluginGeneration(
            plugin_id=plugin_id, generation_id=generation_id, module_path=module_path,
            source_revision=prepared.source_revision, config_revision=prepared.config_revision,
            runtime_revision=prepared.runtime_revision,
            plugin_dir=prepared.plugin_dir, data_dir=prepared.data_dir, instance=None, scope=scope,
            config_projection=prepared.config, input_ref=prepared.input_ref,
            static_manifest=prepared.static_manifest,
            code_dir_path=prepared.code_dir, source_type=prepared.source_type,
            state="prepared",
        )
        return source


    def _selected_generations(
        self,
        components: tuple[str, ...],
        root: CompositionRoot,
        *,
        workspace: Path,
        sources: Mapping[str, PluginGeneration],
        register_live: bool = True,
    ) -> dict[str, PluginGeneration]:
        """从固定输入创建只属于当前 Root 的模块、Scope 和 generation。"""

        records = tuple(self._selection.read_input(ref) for ref in components)
        # 防线：已被 Core 吸收的外置身份（例如手工改了选择文件而仍被选中）在加载前跳过，不能让核心插件因重复注册陪着失败。
        absorbed = absorbed_plugin_ids(self._distribution.root)
        if absorbed:
            kept = [(ref, record) for ref, record in zip(components, records, strict=True)
                    if not (record["source_type"] == "installed" and record["plugin_id"] in absorbed)]
            for ref, record in zip(components, records, strict=True):
                if (ref, record) not in kept:
                    logger.warning("插件 %s 已并入 Core 的 %s，跳过加载", record["plugin_id"], absorbed[cast(str, record["plugin_id"])])
            components, records = tuple(ref for ref, _ in kept), tuple(record for _, record in kept)
        for record in records:
            if record["version"] not in {5, 6} or record["runtime"] != {
                "python_tag": sys.implementation.cache_tag,
                "binding_api": PLUGIN_INPUT_API,
            }:
                raise RuntimeError("插件选择格式或运行合同不兼容；请显式升级选择或重新安装")
        generations: dict[str, PluginGeneration] = {}
        namespace = secrets.token_hex(12)
        for index, (ref, record) in enumerate(zip(components, records, strict=True)):
            code_dir = Path(cast(str, record["code"])).resolve(strict=True)
            is_distribution_input(record, code_dir)
            revision, runtime_revision = source_revisions(code_dir)
            plugin_id = cast(str, record["plugin_id"])
            if plugin_id in generations:
                raise ValueError(f"选择重复包含插件: {plugin_id}")
            source = sources.get(plugin_id)
            data_dir = workspace / cast(str, record["data_dir"])
            validate_workspace_plugin_data_path(data_dir, workspace)
            module_path = f"_akashic_plugin_{namespace}_{index}"
            generation_id = f"{plugin_id}:{namespace}:{index}"
            scope = PluginScope(plugin_id, generation_id=generation_id)
            manifest = load_static_plugin_manifest(code_dir)
            if manifest.name != plugin_id.split("@", 1)[0]:
                raise ValueError(f"已安装插件身份改变: {plugin_id}")
            projection, config_revision = load_config(data_dir)
            generation = PluginGeneration(
                plugin_id=plugin_id, generation_id=generation_id, module_path=module_path,
                source_revision=revision, config_revision=config_revision,
                runtime_revision=runtime_revision,
                plugin_dir=code_dir if source is None else source.plugin_dir,
                data_dir=data_dir, config_projection=cast(dict[str, object], projection),
                instance=None, scope=scope,
                static_manifest=manifest,
                source_type=cast(Literal["builtin", "installed"], record["source_type"]),
                input_ref=ref,
                code_dir_path=code_dir,
                state="prepared",
            )
            generations[plugin_id] = generation
            if register_live:
                existing = self._active_generations.get(plugin_id)
                if existing is not None and existing is not generation:
                    raise RuntimeError(f"live generation owner 已存在: {plugin_id}")
                self._active_generations[plugin_id] = generation
                self._building_roots[root] = tuple(generations.values())
        return generations

    @staticmethod
    def _generation_input_ref(generation: PluginGeneration) -> str:
        if generation.input_ref is None:
            raise RuntimeError(f"插件缺少当前输入身份: {generation.plugin_id}")
        return generation.input_ref


    async def _close_building_root(self, root: CompositionRoot) -> None:
        """关闭成功才解除构建 owner，调用者取消仍等待真实清理结束。"""

        async def close() -> None:
            await root.dispose()
            # Root.dispose 自己合并并发关闭；各等待者确认同一成功结果。
            self._building_roots.pop(root, None)

        try:
            _, cancelled = await _complete_critical(close())
        except BaseException as error:
            operation = current_operation.get()
            if operation is not None and operation.revoked and isinstance(error, Exception):
                raise BaseExceptionGroup(
                    "Root 清理期间调用者取消且清理失败",
                    [asyncio.CancelledError(), error],
                ) from None
            raise
        if cancelled:
            raise asyncio.CancelledError


    async def _provide_composition_services(self, root: CompositionRoot, mount_order: tuple[PluginGeneration, ...]) -> None:
        """把固定安装事实和宿主输入交给装配层，不解释产品 Service。"""
        self._live_execution_access, self._live_credentials = await provide_host_services(
            root, mount_order, boot_id=self._host_boot_id,
            resolve_command=self._resolve_runtime_command,
            runtime_generations=lambda: (self._active_generations, self._draining_generations),
            runtime_updating=lambda: self._operation is not None and not self._operation.task.done(),
            live_root=lambda: self._live_root, installer=self,
            tasks=self._plugin_tasks,
            restart_gate=self._restart_gate,
            host_ready=self._host_ready,
        )


    async def _mount_generation_composition(
        self,
        root: CompositionRoot,
        generation: PluginGeneration,
    ) -> None:
        """用 generation 自己的正式 runtime 挂载一个 v3 插件。"""

        plugin = cast(ComposablePlugin, generation.instance)
        workspace = self._workspace
        resources, resource_error = resource_resolvers(generation.code_dir, workspace)
        try:
            generation.fiber = await root._mount_module(  # pyright: ignore[reportPrivateUsage]
                plugin.apply,
                name=generation.plugin_id,
                inject=plugin.inject,
                plugin_module=plugin.module,
                runtime=PluginRuntime(
                    plugin_id=generation.plugin_id,
                    generation_id=generation.generation_id,
                    plugin_dir=generation.code_dir,
                    data_dir=generation.data_dir,
                    workspace=workspace,
                    config=copy.deepcopy(generation.config_projection),
                    workspace_roots=plugin.workspace_roots,
                    workspace_files=plugin.workspace_files,
                    resources=resources,
                    resource_error=resource_error,
                ),
            )
        except BaseException:
            # Keep the exact runtime-identified Fiber if the kernel retained it.
            generation.fiber = next(
                (
                    fiber for fiber in root.fibers()
                    if fiber.runtime is not None
                    and fiber.runtime.plugin_id == generation.plugin_id
                    and fiber.runtime.generation_id == generation.generation_id
                ),
                None,
            )
            raise


    def _resolve_runtime_command(
        self,
        generation: PluginGeneration,
        command: tuple[str, ...],
        cwd: str,
    ) -> tuple[str, ...]:
        """把命令指向安装固定的环境，不重新验收已发布材料。"""
        manifest = generation.static_manifest
        runtimes = () if manifest is None else manifest.python
        runtime_root = command_python_runtime(generation.code_dir, command, cwd, runtimes)
        environment = None
        if runtime_root is not None:
            if generation.input_ref is None:
                raise RuntimeError("外部 runtime 缺少代码归档")
            record = self._selection.read_input(generation.input_ref)
            refs = cast(Mapping[str, str], record["python_environments"])
            if runtime_root not in refs:
                raise RuntimeError("插件命令缺少固定 Python 环境；请通过安装流程准备")
            environment = self._python_environments.open(refs[runtime_root])
        return materialize_command(
            generation.code_dir, runtimes, command, cwd, environment_root=environment
        )

    def _record_root_failure(
        self,
        generation: PluginGeneration,
        error: BaseException,
        *,
        resource: str = "root",
        formal_effects: tuple[str, ...],
        recovery_target: RecoveryTarget | None = None,
    ) -> None:
        """Persist one executable runtime failure without releasing its owner."""

        tx_id = self._ensure_runtime_recovery_transaction(generation)
        self._reload_journal.annotate(tx_id, {
            "event": "runtime_failure_owner",
            "runtime_generation_id": generation.generation_id,
        })
        action: RecoveryActionName = (
            "retry_generation_cleanup" if resource == "generation-cleanup"
            else "retry_runtime_recovery"
        )
        phase: ReloadPhase = "degraded" if action == "retry_runtime_recovery" else "cleanup_failed"
        failure_resource = f"{resource}:{generation.generation_id}"
        failure_error = str(error) or type(error).__name__
        self._reload_journal.advance(
            tx_id,
            phase,
            error=failure_error,
            resource=failure_resource,
            formal_effects=formal_effects,
            recovery_action=action,
            recovery_target=(
                recovery_target
                if recovery_target is not None
                else self._composition_recovery_target(
                    generation,
                    tx_id=tx_id,
                )
            ),
        )

    def _ensure_runtime_recovery_transaction(
        self,
        generation: PluginGeneration,
    ) -> str:
        """Create a durable owner when cleanup fails outside an active reload."""

        tx_id = generation.reload_tx_id
        if tx_id is not None:
            phase = self._reload_journal.get(tx_id).phase
            if phase not in {"complete", "aborted", "recovered"}:
                return tx_id

        # Persist the actual generation and boot owner; selection is unchanged.
        base_generation = self._active_generations.get(generation.plugin_id)
        tx_id = self._reload_journal.begin(
            plugin_id=generation.plugin_id,
            base_snapshot_id=None,
            base_generation_id=(
                None if base_generation is None else base_generation.generation_id
            ),
            generation_id=generation.generation_id,
            source_revision=generation.source_revision,
            config_revision=generation.config_revision,
            details={"base_selection_ref": self._selection.read()},
        )
        generation.reload_tx_id = tx_id
        boot_id = os.environ.get("AKASHIC_BOOT_ID", "").strip()
        if boot_id:
            self._reload_journal.mark_runtime_owner(tx_id, boot_id)
        return tx_id

    def _composition_recovery_target(
        self, generation: PluginGeneration, *, tx_id: str | None = None,
    ) -> RecoveryTarget:
        """仅用于故障诊断；恢复输入始终从唯一完整 selection 读取。"""
        ref = self._selection.read()
        if ref is not None and generation.input_ref in self._selection_components(ref):
            return "candidate"
        return "base"


    # 公共合同变化，或已安装插件的依赖环境变化且旧环境模块已导入：当前进程不能原位换代，只能重启。
    async def _restart_required(self, source: ResolvedPluginSource) -> bool:
        if await run_file_io(lambda: public_contracts.restart_required(source)):
            return True
        try:
            site = self._dependency_site(source.plugin_root, source.source_type)
        except DependencyEnvironmentError:
            # 版本不匹配等错误留给加载阶段，只让该插件失败，不能中断本次批量操作。
            return False
        if site is not None and dependency_paths.restart_needed(source.plugin_name, site, self._installed_plugin_names()):
            # 进程内记一笔：本进程里对账不再重试加载它；只在内存里，重启后状态回到真实情况。
            dependency_paths.mark_restart_pending(source.plugin_name)
            return True
        return False

    # 当前选择里所有已安装来源插件的名字；进程里挂着不在其中的依赖环境说明有已卸载插件的残留。
    def _installed_plugin_names(self) -> frozenset[str]:
        reference = self._selection.read()
        if reference is None:
            return frozenset()
        records = [self._selection.read_input(ref) for ref in self._selection_components(reference)]
        return frozenset(str(item["plugin_id"]).partition("@")[0] for item in records
                         if item["source_type"] == "installed")

    # 只对已安装来源、且插件根 requirements.txt 有环境的插件；其余插件的加载路径不变。
    def _dependency_site(self, code: Path, source_type: str) -> Path | None:
        if source_type != "installed":
            return None
        environment = root_environment(code, self._python_environments)
        return None if environment is None else site_packages(environment)

    # 1. 导入插件模块前挂载依赖环境；2. 版本不匹配等错误只使该插件加载失败。
    def _attach_dependencies(self, generation: PluginGeneration) -> None:
        site = self._dependency_site(generation.code_dir, generation.source_type)
        if site is not None:
            dependency_paths.attach(generation.plugin_id.split("@", 1)[0], site)

    def _import_plugin(self, module_name: str, plugin_root: Path) -> None:
        """只从固定制品根导入普通 plugin.py，不接受入口别名。"""
        path = plugin_root / "plugin.py"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"插件 plugin.py 必须是普通文件: {path}")
        self._fresh_importer.register(module_name, plugin_root)
        spec = self._fresh_importer.root_spec(module_name, path)
        if spec is None or spec.loader is None:
            self._fresh_importer.unregister(module_name)
            raise ImportError(f"无法加载插件文件: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        # 调用者已在导入前登记 Root cleanup；异常时不能越过 Scope 卸载模块。
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        if module.__file__ is None or Path(module.__file__).resolve(strict=True) != path.resolve(strict=True):
            raise RuntimeError("插件 module 文件与固定制品 plugin.py 不一致")

    def _remove_module_tree(self, module_name: str) -> None:
        self._fresh_importer.unregister(module_name)
        for imported_name in tuple(sys.modules):
            if imported_name == module_name or imported_name.startswith(
                f"{module_name}."
            ):
                _ = sys.modules.pop(imported_name, None)

    async def terminate_all(self) -> None:
        """同步撤销当前操作，再有限等待同一次全量关闭；超时仍保留任务。"""
        deadline = asyncio.get_running_loop().time() + self.POST_PUBLISH_TIMEOUT_SECONDS
        operation = self._begin_termination(deadline=deadline)
        await observe_operation(operation, deadline=deadline, cancel=False)

    def _begin_termination(self, *, deadline: float | None = None) -> ManagerOperation:
        """停止接纳并交接唯一 owner；重复调用返回同一关闭任务。"""
        previous = self._operation
        if previous is not None and current_operation.get() is previous and not previous.task.done():
            raise RuntimeError("cleanup 不能等待其所属 PluginManager 操作")
        if self._stopping and previous is not None and previous.task.done():
            if not previous.task.cancelled() and previous.task.exception() is None:
                return previous
        if deadline is None:
            deadline = asyncio.get_running_loop().time() + self.POST_PUBLISH_TIMEOUT_SECONDS
        if not self._stopping or previous is None or previous.task.done():
            # 停止标记与撤销之间没有 await；旧操作从此不能提交或重开接纳。
            self._stopping = True
            if previous is not None:
                previous.revoke()
            # 停机后不再启动新代：撤掉等旧调用的续接，旧代由下面的全量关闭接管。
            for pull in self._pulls.values():
                _ = pull.cancel()
            for handoff in self._handoffs.values():
                _ = handoff.task.cancel()
            operation = ManagerOperation(deadline)
            self._operation = operation
            operation.task = asyncio.create_task(
                run_operation(operation, lambda: self._finish_termination(previous)),
                name="plugin-manager-terminate",
            )
            operation.task.add_done_callback(lambda _: self._operation_finished(operation))
        else:
            operation = previous
        return operation

    async def _finish_termination(self, previous: ManagerOperation | None) -> None:
        """关闭任务持有原操作，等实际工作结束后才接管资源。"""
        if previous is not None and not previous.task.done():
            # 不再次 cancel；此前的关闭或不可取消线程仍沿原调用栈结束。
            await asyncio.wait((previous.task,))
        if self._pulls:
            _ = await asyncio.wait(tuple(self._pulls.values()))
        if self._handoffs:
            _ = await asyncio.wait(tuple(handoff.task for handoff in self._handoffs.values()))
        # 各 Fiber 的在途调用排空预留停机收尾窗口，避免 Fiber 排空超时与外层操作截止同刻触发而冲掉 GenerationCleanupPending 交接。
        operation = current_operation.get()
        fiber_deadline: float | None = None
        if operation is not None:
            remaining = max(0.0, operation.deadline - asyncio.get_running_loop().time())
            reserve = min(20.0, remaining * 0.2)
            fiber_deadline = operation.deadline - reserve
        token = drain_deadline.set(fiber_deadline)
        try:
            await self._terminate_all()
        finally:
            drain_deadline.reset(token)

    async def _terminate_all(self) -> None:
        """Close the one live Root and each retained resource owner."""

        # The shutdown task owns all resources after the previous operation exits.
        # Fiber unload waits for in-flight calls: close new work at the gate, then cancel
        # and drain the running Tasks before any provider unloads under them.
        self._restart_gate.close()
        _, externally_cancelled = await _complete_critical(self._plugin_tasks.drain())
        live_root = self._live_root
        exiting_boot = (self._restart_gate.boot_id if self._restart_gate.stop_prepared
                        and os.environ.get("AKASHIC_DOCKER_RUNTIME") == "1" else None)
        generations = list(reversed(tuple(self._active_generations.values())))
        for tracked in self._draining_generations.values():
            generations.extend(tracked)
        # The same failed generation can be both selected and draining.
        owners = {generation.generation_id: generation for generation in generations}
        pending: list[str] = []
        for generation in owners.values():
            try:
                _, cancelled = await _complete_critical(
                    self._dispose_generation(generation, state="retired", hand_off_cleanup=exiting_boot is not None)
                )
                externally_cancelled = externally_cancelled or cancelled
            except GenerationCleanupPending as error:
                pending.extend(error.transactions)
        _, cancelled = await _complete_critical(self._plugin_tasks.close())
        externally_cancelled = externally_cancelled or cancelled
        if pending:
            if externally_cancelled:
                raise asyncio.CancelledError
            assert exiting_boot is not None
            eligible = {a.tx_id for a in self._reload_journal.pending_recovery()
                        if self._reload_journal.is_boot_generation_cleanup(a, exiting_boot)}
            if self._building_roots or not set(pending).issubset(eligible):
                raise RuntimeError("插件关闭失败涉及未完成的 Root 或非本 boot 代清理")
            # Keep the failed Fibers and their providers alive until the verified container exit.
            raise GenerationCleanupPending(tuple(pending))
        if live_root is not None:
            _, cancelled = await _complete_critical(live_root.dispose())
            externally_cancelled = externally_cancelled or cancelled
            self._live_root = None
            self._live_execution_access = None
            self._live_credentials = None
        # An unfinished Root build retains its exact cleanup owner.
        for root in tuple(self._building_roots):
            await self._close_building_root(root)
        # A failed cleanup remains in the drain map for an explicit retry.
        for tracked in tuple(self._draining_generations.values()):
            for generation in tuple(tracked):
                _, cancelled = await _complete_critical(
                    self._dispose_generation(generation, state="retired")
                )
                externally_cancelled = externally_cancelled or cancelled
        if externally_cancelled:
            raise asyncio.CancelledError


# 失败只来自旧 owner 的在途调用超出排空期限：资源与调用都还保留，调用结束后可以续接。
def _drain_timed_out(error: BaseException) -> bool:
    if isinstance(error, BaseExceptionGroup):
        group = cast("BaseExceptionGroup[BaseException]", error)
        return all(_drain_timed_out(item) for item in group.exceptions)
    return isinstance(error, OwnerCallDrainTimeout)


def _plugins_home(installed_cache_root: Path | None) -> Path:
    if installed_cache_root is not None:
        return installed_cache_root.parent
    return plugins_root()


def _source_failure_key(failure: PluginSourceFailure) -> str:
    """Key one source diagnostic by normalized root and source kind."""
    return _source_failure_key_for_root(failure.source_root, failure.source_type)


def _source_failure_key_for_root(
    source_root: Path,
    source_type: Literal["builtin", "installed"],
) -> str:
    """Build a diagnostic key without fabricating a failure record."""
    return f"{source_type}:{source_root.resolve(strict=False)}"


def _source_failure_key_for_mod(mod: Mapping[str, str]) -> str:
    """Build the diagnostic key used by a discovered source module."""
    return _source_failure_key_for_root(
        Path(mod["plugin_root"]).resolve(strict=False),
        cast(Literal["builtin", "installed"], mod["source_type"]),
    )


def _source_metadata_revision(plugin_dir: Path) -> bytes:
    """按原顺序读取当前文件元数据，不为每个条目构造 Path。"""
    digest = hashlib.sha256()
    excluded = SOURCE_EXCLUDED_NAMES
    for current, directories, filenames in os.walk(plugin_dir, followlinks=False):
        directories[:] = sorted(name for name in directories if name not in excluded)
        relative_dir = os.path.relpath(current, plugin_dir)
        for name in [*directories, *sorted(filenames)]:
            if name in excluded:
                continue
            path = os.path.join(current, name)
            relative = name if relative_dir == "." else os.path.join(relative_dir, name)
            try:
                metadata = os.lstat(path)
            except FileNotFoundError:
                continue
            digest.update(relative.encode())
            digest.update(str(metadata.st_mtime_ns).encode())
            digest.update(str(metadata.st_size).encode())
            if stat.S_ISLNK(metadata.st_mode):
                digest.update(os.readlink(path).encode())
    return digest.digest()


def _path_metadata(path: Path) -> bytes:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return f"{path}:missing".encode()
    return f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode()
