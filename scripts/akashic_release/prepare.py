from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from scripts.akashic_release.bridge import prepare_bridge_venv, prepare_runtime_checkout
from scripts.akashic_release.ownership import (
    operator_environment,
    release_to_owner,
    resolve_runtime_owner,
    runtime_user_prefix,
)
from scripts.akashic_release.bridge import verify_bridge
from scripts.akashic_release.host_plugins import prepare_host_plugins
from scripts.akashic_release.image import prepare_core_image
from scripts.akashic_release.manifest import read_json, write_json
from scripts.akashic_release.model import ReleasePaths
from scripts.verify_host_runtime_deployment import verify_deployment_image
from utils.timing import measure

Run = Callable[..., subprocess.CompletedProcess[str]]


def verify_host_prerequisites(*, mise: Path, run: Run) -> None:
    """Verify the narrow host commands required by preparation and activation."""

    missing = [
        name
        for name in ("docker", "git", "sudo", "systemctl")
        if shutil.which(name) is None
    ]
    if missing:
        raise RuntimeError(f"宿主缺少安装依赖: {', '.join(missing)}；按 README 先安装")
    if not mise.is_file() or not os.access(mise, os.X_OK):
        raise RuntimeError(f"mise 不存在或不可执行: {mise}；按 README 先安装 mise（curl https://mise.run | sh）")
    for command, hint in ((["docker", "info"], "当前用户连不上 Docker：确认 Docker 已启动，并把自己加入 docker 组后重新登录"),
                          (["docker", "compose", "version"], "缺少 docker compose 插件（Debian/Ubuntu：docker-compose-v2 或 docker-compose-plugin）")):
        if run(command, check=False, capture_output=True, text=True).returncode != 0:
            raise RuntimeError(hint)


# Core 接在共享服务网络上（维护者的外围服务也挂这里）；新机器没有这个网络就建一个空的。
def ensure_services_network(*, name: str, run: Run) -> None:
    if run(["docker", "network", "inspect", name], check=False, capture_output=True, text=True).returncode != 0:
        run(["docker", "network", "create", name], check=True, capture_output=True, text=True)


def prepare_generation(
    *,
    paths: ReleasePaths,
    bootstrap_checkout: Path,
    commit: str,
    origin: str,
    mise: Path,
    run: Run,
    runtime_env: Path | None = None,
    installed_unit: Path | None = None,
) -> dict[str, object]:
    """Prepare and publish one immutable Core plus Bridge generation."""

    manifest_path = paths.release(commit)
    source = paths.source(commit)
    bridge_venv = paths.bridge_venv(commit)
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        bridge_python = bridge_venv / "bin/python"
        if (
            manifest.get("sourceCommit") != commit
            or manifest.get("runtimeCheckout") != str(source)
            or manifest.get("bridgePython") != str(bridge_python)
            or manifest.get("releaseRoot") != str(paths.root)
            or not source.is_dir()
        ):
            raise RuntimeError("既有 release manifest identity 漂移")
        if not bridge_python.is_file():
            raise RuntimeError("既有 release 缺少 Bridge Python")
        host_identity = manifest.get("hostToolchainIdentity")
        if not isinstance(host_identity, dict):
            raise RuntimeError("既有 release 缺少 Host Bridge identity")
        verify_deployment_image(manifest_path, str(manifest.get("imageId")))
        verify_bridge(
            manifest=manifest_path,
            checkout=source,
            mise=mise,
            bridge_python=bridge_python,
            toolchain_digest=str(host_identity.get("toolchainDigest")),
        )
        return manifest
    if source.exists() or bridge_venv.exists() or bridge_venv.is_symlink():
        raise RuntimeError("发现未发布的同 commit generation，需先人工审计")

    # 安装产物必须属于运行时属主，而不是 sudo 会话；否则下一轮启动才会以
    # Permission denied 暴露出来。
    user, owner_uid, owner_gid, owner_home = resolve_runtime_owner(
        installed_unit=installed_unit,
        runtime_env=runtime_env,
        environ=os.environ,
        fallback_uid=os.getuid(),
        fallback_gid=os.getgid(),
    )
    temporary_manifest = paths.releases / f".{commit}.{os.getpid()}.preparing.json"
    try:
        with measure("release.checkout"):
            prepare_runtime_checkout(bootstrap_checkout, commit, source, origin)
            prepare_host_plugins(source)
        with measure("release.permissions", artifact="source"):
            release_to_owner(source, uid=owner_uid, gid=owner_gid)
        with measure("release.image"):
            manifest = prepare_core_image(
                checkout=source, commit=commit, manifest=temporary_manifest,
                image_tag=f"akashic-core:{commit[:12]}",
            )
        with measure("release.bridge"):
            bridge_python = prepare_bridge_venv(
                checkout=source, target=bridge_venv, mise=mise, run=run,
                env=operator_environment(owner_home),
                command_prefix=runtime_user_prefix(
                    user=user, owner_uid=owner_uid, invoking_uid=os.geteuid(),
                ),
            )
        with measure("release.permissions", artifact="bridge"):
            release_to_owner(bridge_venv, uid=owner_uid, gid=owner_gid)
        host_identity = manifest.get("hostToolchainIdentity")
        if not isinstance(host_identity, dict):
            raise RuntimeError("release manifest 缺少 Host Bridge identity")
        with measure("release.bridge.verify"):
            verify_bridge(
                manifest=temporary_manifest,
                checkout=source,
                mise=mise,
                bridge_python=bridge_python,
                toolchain_digest=str(host_identity["toolchainDigest"]),
            )
        manifest.update(
            {
                "runtimeCheckout": str(source),
                "bridgePython": str(bridge_python),
                "releaseRoot": str(paths.root),
                "origin": origin,
            }
        )
        write_json(manifest_path, manifest)
        release_to_owner(manifest_path, uid=owner_uid, gid=owner_gid)
        return manifest
    except BaseException:
        if source.exists():
            shutil.rmtree(source)
        if bridge_venv.is_symlink():
            bridge_venv.unlink()
        elif bridge_venv.exists():
            shutil.rmtree(bridge_venv)
        raise
    finally:
        if temporary_manifest.exists():
            temporary_manifest.unlink()
