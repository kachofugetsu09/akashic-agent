#!/usr/bin/env python3
"""从固定提交生成纯 Core 发行版。组合只声明插件身份，代码由 extra 提供。"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

# 只打包宿主运行入口；业务 plugins/ 不进入 Core，也没有开发源码路径。
CORE_PATHS = (
    "agent",
    "bootstrap",
    "core",
    "infra",
    "utils",
    "migrations",
    "main.py",
    "config.example.toml",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "sdk/python",
    "scripts/install_plugin_distribution.py",
    "scripts/distribution_runtime.py",
    "scripts/start.py",
    "scripts/first_install.py",
    "scripts/akashic_release/__init__.py",
    "scripts/akashic_release/extra.py",
    "scripts/akashic_release/manifest.py",
    "scripts/akashic_release/model.py",
    "scripts/akashic_release/snapshot.py",
    "scripts/akashic_release/wheels.py",
    "docker/host-runtime",
)

_BUNDLE_PATHS = tuple(Path("bundles") / (mode + ".toml") for mode in ("base", "headless", "minimal", "absorbed"))
_RUNTIME_WIRING = (
    ("docker/host-runtime/Dockerfile.distribution", "Dockerfile.distribution"),
    ("docker/host-runtime/distribution-entrypoint.sh", "distribution-entrypoint.sh"),
)


def git(repository: Path, *args: str) -> bytes:
    """只执行明确 Git 参数，失败保留命令与 stderr。"""

    return subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def _git_file(repository: Path, revision: str, path: str) -> bytes | None:
    try:
        return git(repository, "show", f"{revision}:{path}")
    except subprocess.CalledProcessError:
        return None


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _source_file_record(
    repository: Path, commit: str, path: str
) -> dict[str, str] | None:
    content = _git_file(repository, commit, path)
    if content is None:
        return None
    return {"path": path, "sha256": _hash_bytes(content)}


def _subtree_listing_hash(repository: Path, commit: str, path: str) -> str | None:
    try:
        content = git(repository, "ls-tree", "-r", "--full-tree", commit, "--", path)
    except subprocess.CalledProcessError:
        return None
    if not content:
        return None
    return _hash_bytes(content)


def _runtime_dependency_record(
    repository: Path,
    commit: str,
    tree: str,
) -> dict[str, object]:
    """记录 SDK 和 Python 锁的固定来源。"""

    python_files = (
        "pyproject.toml",
        "requirements.txt",
        "requirements-dev.txt",
        "docker/host-runtime/requirements.lock",
    )
    records = [
        record
        for path in python_files
        if (record := _source_file_record(repository, commit, path)) is not None
    ]
    return {
        "schema_version": 1,
        "source_commit": commit,
        "source_tree": tree,
        "python": {
            "files": records,
            "sdk": {
                "path": "sdk/python",
                "tree_listing_sha256": _subtree_listing_hash(
                    repository, commit, "sdk/python"
                ),
            },
        },
        "node": {"files": [], "web_build_commands": []},
    }


def _tar_info(
    name: str,
    *,
    mode: int,
    mtime: int,
    size: int = 0,
    type: bytes = tarfile.REGTYPE,
) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.mode = mode
    info.mtime = mtime
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.size = size
    info.type = type
    return info


def _append_bytes(
    archive: bytes,
    name: str,
    content: bytes,
    *,
    mtime: int,
    mode: int = 0o644,
    type: bytes = tarfile.REGTYPE,
) -> bytes:
    stream = io.BytesIO(archive)
    with tarfile.open(fileobj=stream, mode="a", format=tarfile.PAX_FORMAT) as output:
        output.addfile(
            _tar_info(
                name,
                mode=mode,
                mtime=mtime,
                size=len(content),
                type=type,
            ),
            io.BytesIO(content),
        )
    return stream.getvalue()


def _copy_bundles(repository: Path, commit: str, output: Path) -> list[dict[str, str]]:
    """发布固定提交的完整声明文件，不在构建时替用户选择 mode。"""
    records = []
    for path in _BUNDLE_PATHS:
        content = _git_file(repository, commit, path.as_posix())
        if content is None:
            raise ValueError(f"固定提交缺少 bundle: {path}")
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        records.append({"path": path.as_posix(), "sha256": _hash_bytes(content)})
    return records


def _copy_runtime_wiring(
    repository: Path, commit: str, output: Path
) -> list[dict[str, str]]:
    """Copy only the distribution Docker wiring from the fixed source tree."""

    copied: list[dict[str, str]] = []
    for source_path, output_name in _RUNTIME_WIRING:
        content = _git_file(repository, commit, source_path)
        if content is None:
            raise ValueError(
                f"固定提交缺少发行 runtime wiring: {source_path}"
            )
        target = output / output_name
        target.write_bytes(content)
        if target.name.endswith(".sh"):
            target.chmod(0o755)
        copied.append({"path": output_name, "source_path": source_path, "sha256": _hash_bytes(content)})
    return copied


def build(repository: Path, revision: str, output: Path) -> dict[str, object]:
    """固定源提交生成 Core、组合声明和身份报告。"""

    # 1. 固定源提交；输出必须新建，失败产物保留供检查，不覆盖旧恢复材料。
    commit = git(
        repository,
        "rev-parse",
        "--verify",
        "--end-of-options",
        revision + "^{commit}",
    ).decode().strip()
    tree = git(repository, "rev-parse", f"{commit}^{{tree}}").decode().strip()
    commit_epoch = int(git(repository, "show", "-s", "--format=%ct", commit).decode())
    files = git(repository, "ls-tree", "-r", "--name-only", commit).decode().splitlines()
    output.mkdir(parents=True, exist_ok=False)

    runtime_dependencies = _runtime_dependency_record(repository, commit, tree)
    core_paths = [
        path
        for path in CORE_PATHS
        if any(item == path or item.startswith(path + "/") for item in files)
    ]
    core = git(repository, "archive", "--format=tar", commit, "--", *core_paths)

    # 发布插件仓库使用的 staging / Web 构建助手不属于 Core 构建链。
    core = _append_bytes(
        core,
        "runtime-dependencies.json",
        (json.dumps(runtime_dependencies, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(),
        mtime=commit_epoch,
    )
    (output / "core.tar").write_bytes(core)
    (output / "requirements.lock").write_bytes(
        git(repository, "show", f"{commit}:docker/host-runtime/requirements.lock")
    )
    report: dict[str, object] = {
        "schema_version": 3,
        "source_commit": commit,
        "source_tree": tree,
        "core": {
            "file": "core.tar",
            "sha256": hashlib.sha256(core).hexdigest(),
            "source_paths": core_paths,
            "config_example": "config.example.toml" in core_paths,
        },
        "web": {"enabled": False},
        "runtime_dependencies": runtime_dependencies,
        "plugins": [],
    }

    # 保留 marketplace 与完整 preset，安装时从官方仓库按同一身份补齐。
    report["bundles"] = _copy_bundles(repository, commit, output)
    report["marketplace"] = "release"
    report["runtime_wiring"] = _copy_runtime_wiring(repository, commit, output)
    (output / "distribution.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.repository.resolve(), args.revision, args.output.resolve()),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
