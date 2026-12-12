"""Operator tools run outside the application and never import writable workspace code."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

_REPOSITORY = "https://github.com/kachofugetsu09/akashic-plugins.git"


def _pin(checkout: Path) -> str:
    commit = (checkout / "OFFICIAL_REF").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("OFFICIAL_REF 必须是官方仓完整提交 SHA")
    return commit


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def prepare_host_plugins(checkout: Path) -> None:
    # Inside the unpublished generation; prepare_generation cleans up on failure.
    root = checkout / ".host-tools"
    root.mkdir()
    commit = _pin(checkout)
    _git(root, "init", "-q")
    for attempt in (1, 2):
        try:
            _git(root, "fetch", "-q", "--no-auto-maintenance", "--no-tags", "--depth=1", _REPOSITORY, commit)
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(2)
    _git(root, "sparse-checkout", "set", "plugins")
    _git(root, "checkout", "-q", "--detach", commit)
    verify_host_plugins(checkout)


def verify_host_plugins(checkout: Path) -> Path:
    root = checkout / ".host-tools"
    if root.is_symlink() or not (root / ".git").is_dir() or _git(root, "rev-parse", "HEAD") != _pin(checkout):
        raise RuntimeError("宿主插件工具版本不符")
    if _git(root, "status", "--porcelain", "--untracked-files=all", "--", "plugins"):
        raise RuntimeError("宿主插件工具已改变")
    return root


def bind_host_plugins(checkout: Path) -> None:
    # Old generations still carry their own operators; rollback must work offline.
    root = verify_host_plugins(checkout) if (checkout / "OFFICIAL_REF").exists() else checkout
    entry = str(root)
    if entry not in sys.path:
        sys.path.append(entry)
