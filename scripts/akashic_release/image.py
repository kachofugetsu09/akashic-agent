from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from scripts.akashic_release.manifest import write_json
from scripts.build_host_runtime_release import build_distribution_release
from scripts.host_toolchain_identity import declared_toolchain_identity

# 发布流水线为 main 上每个提交推送的 Core 发行镜像；AKASHIC_IMAGE_REPOSITORY 可换成自建仓库，空字符串表示只在本机构建。
_DEFAULT_REPOSITORY = "ghcr.io/kachofugetsu09/akashic-core"
_BASE_IMAGE = "archlinux@sha256:345a872f6c95e082d4b8c050af637eebb57402c6e2177b411c3acf7df84eb33b"
_ARCH_SNAPSHOT = "2026/08/09"


def prepare_core_image(
    *,
    checkout: Path,
    commit: str,
    manifest: Path,
    image_tag: str,
) -> dict[str, object]:
    """Pull the published Core distribution for this commit, or build it locally when none is published."""

    result = _pull_published(checkout=checkout, commit=commit, image_tag=image_tag)
    if result is None:
        if subprocess.run(["docker", "buildx", "version"], check=False, capture_output=True).returncode != 0:
            raise RuntimeError("本机构建需要 docker buildx 插件（Arch：docker-buildx；Debian/Ubuntu：docker-buildx 或 docker-buildx-plugin）")
        result = build_distribution_release(
            repository=checkout,
            requested_commit=commit,
            image_tag=image_tag,
            output_manifest=manifest,
            base_image=_BASE_IMAGE,
            arch_snapshot=_ARCH_SNAPSHOT,
        )
    # The public release transaction still prepares a host Bridge checkout.
    # Keep its identity in the distribution manifest without making the image
    # builder fall back to shipping that checkout as Core source.
    result["hostToolchainIdentity"] = declared_toolchain_identity(
        commit, (checkout / "mise.toml").read_bytes()
    )
    write_json(manifest, result)
    return result


# 拉取同一提交的已发布镜像，并核对镜像内 runtime-info 的 commit 与 tree 与本地检出一致；
# 没有发布（自部署到分支上的提交、仓库不可达）就返回 None，由本机构建兜底。
def _pull_published(*, checkout: Path, commit: str, image_tag: str) -> dict[str, object] | None:
    repository = os.environ.get("AKASHIC_IMAGE_REPOSITORY", _DEFAULT_REPOSITORY)
    if not repository:
        return None
    reference = f"{repository}:{commit}"
    # 1. 拉不到不算失败，打印原因后走本机构建。
    pulled = subprocess.run(["docker", "pull", "--quiet", reference], check=False, capture_output=True, text=True)
    if pulled.returncode != 0:
        print(f"没有可用的预构建镜像 {reference}，改为本机构建：{pulled.stderr.strip()[-200:]}", flush=True)
        return None
    # 2. 身份核对：镜像必须正好是这个提交和源码树，否则拒绝而不是悄悄改用本机构建。
    image_id = _output("docker", "image", "inspect", reference, "--format", "{{.Id}}")
    runtime_info = json.loads(_output("docker", "run", "--rm", "--entrypoint", "/bin/cat", image_id,
                                      "/opt/akashic/runtime-info.json"))
    tree = _output("git", "-C", str(checkout), "rev-parse", f"{commit}^{{tree}}")
    if runtime_info.get("sourceCommit") != commit or runtime_info.get("sourceTree") != tree:
        raise RuntimeError(f"预构建镜像 {reference} 的源码身份与目标提交不一致")
    _output("docker", "tag", image_id, image_tag)
    return {
        "schemaVersion": 2,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "repository": str(checkout),
        "imageTag": image_tag,
        "imageId": image_id,
        "pulledFrom": reference,
        "runtimeInfo": runtime_info,
        "sourceCommit": commit,
        "sourceTree": tree,
        "coreSha256": runtime_info.get("coreSha256"),
        "distributionReportSha256": runtime_info.get("distributionReportSha256"),
        "baseImage": runtime_info.get("baseImage"),
        "archSnapshot": runtime_info.get("archSnapshot"),
        "pypiIndexUrl": runtime_info.get("pypiIndexUrl"),
    }


def _output(*command: str) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
