from __future__ import annotations

import shutil
import sys
import tempfile
import subprocess
import grp
import os
from collections.abc import Mapping
import pwd
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

Run = Callable[..., subprocess.CompletedProcess[str]]
_UNITS = ("akashic-host-bridge.service", "akashic-core.service")
_SYSTEM_UNIT_ROOT = Path("/etc/systemd/system")
# sudoers 只免密放行 /tmp/akashic-units-*/ 下的单元；部署者常把 TMPDIR 改到别处，暂存目录要固定。
_UNIT_STAGING_ROOT = Path("/tmp")


def require_unit_install(
    *, checkout: Path, run: Run, unit_root: Path = _SYSTEM_UNIT_ROOT, runtime_env: Path | None = None,
) -> None:
    """停机前确认能写入变化的系统单元；sudo 要密码时停机后才失败会让生产停在 inactive。"""

    if unit_root != _SYSTEM_UNIT_ROOT:
        return
    changed, rendered = _unit_changes(checkout=checkout, unit_root=unit_root, runtime_env=runtime_env)
    # root 安装本身能写单元，但服务账号之后的自部署仍要免密规则与 linger。
    if os.geteuid() == 0:
        ensure_self_deploy_access(service_user=_unit_changes_user(rendered), run=run)
        return
    denied: list[str] = []
    with tempfile.TemporaryDirectory(prefix="akashic-units-", dir=_UNIT_STAGING_ROOT) as temporary_root:
        for name, _, target in changed:
            # 1. 把已安装内容原样装回：命令形状与正式安装一致，验证 sudoers 放行而不改变单元。
            staged = Path(temporary_root) / name
            command = ["sudo", "-n", "true"]
            if target.exists():
                shutil.copy2(target, staged)
                command = ["sudo", "-n", "install", "-m", "0644", str(staged), str(target)]
            if run(command, check=False, capture_output=True, text=True).returncode != 0:
                denied.append(name)
    # 2. 有终端时（首次安装、手动升级）在停机前输一次密码；无终端的自部署 worker 只能靠首装写好的 sudoers。
    if denied and sys.stdin.isatty() and run(["sudo", "-v"], check=False).returncode == 0:
        denied = []
    if denied:
        raise RuntimeError(f"目标版本更新了 systemd 单元 {', '.join(denied)}，当前用户不能免密写入；请用 root 部署，生产未停机")
    # 3. 自部署授权也在停机前补齐：缺权就在这里失败，安装与回退路径不再做机器配置。
    ensure_self_deploy_access(service_user=_unit_changes_user(rendered), run=run)


def install_units(
    *,
    checkout: Path,
    backup_root: Path | None,
    run: Run,
    unit_root: Path = _SYSTEM_UNIT_ROOT,
    runtime_env: Path | None = None,
) -> bool:
    """安装发生变化的单元；备份由部署者选择。"""

    changed, rendered_units = _unit_changes(checkout=checkout, unit_root=unit_root, runtime_env=runtime_env)
    # 2. 预检必须在写任何单元之前完成：环境文件缺失是启动期故障，不是安装期发现。
    verify_rendered_units(rendered_units)
    if not changed:
        if unit_root == _SYSTEM_UNIT_ROOT:
            run(["sudo", "systemctl", "enable", *_UNITS], check=True)
        return False

    backup = None
    if backup_root is not None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = backup_root / f"systemd-{timestamp}"
        backup.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="akashic-units-", dir=_UNIT_STAGING_ROOT) as temporary_root:
        for name, rendered, target in changed:
            if target.exists() and backup is not None:
                shutil.copy2(target, backup / target.name)
            staged = Path(temporary_root) / name
            staged.write_bytes(rendered)
            if unit_root != _SYSTEM_UNIT_ROOT:
                temporary = target.with_name(f".{target.name}.installing")
                shutil.copy2(staged, temporary)
                temporary.chmod(0o644)
                temporary.replace(target)
            else:
                run(["sudo", "install", "-m", "0644", str(staged), str(target)], check=True)
    if unit_root == _SYSTEM_UNIT_ROOT:
        run(["sudo", "systemctl", "daemon-reload"], check=True)
        run(["sudo", "systemctl", "enable", *_UNITS], check=True)
    return True


_SUDOERS = Path("/etc/sudoers.d/akashic-release")


def _unit_changes_user(rendered: Mapping[str, bytes]) -> str:
    for line in rendered[_UNITS[0]].decode("utf-8").splitlines():
        if line.startswith("User="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("单元缺少 User=")


# 自部署在无终端的 worker 里停起服务、换单元，只能用免密 sudo；首次装单元时（此刻有终端可输密码）
# 写一份只放行这些固定命令的 sudoers，并开 linger 让 systemd-run --user 的 worker 常驻。已放行的机器不动。
def ensure_self_deploy_access(*, service_user: str, run: Run) -> None:
    systemctl = _sudo_command_path("systemctl")
    install = _sudo_command_path("install")
    rules = [f"{systemctl} stop {' '.join(_UNITS[::-1])}", *(f"{systemctl} start {unit}" for unit in _UNITS),
             f"{systemctl} enable {' '.join(_UNITS)}", f"{systemctl} daemon-reload"]
    if not _nopasswd_covers(rules, service_user=service_user, run=run):
        # sudo 1.9.10 起参数可写正则；更早的版本不放行单元替换，自部署遇到单元变化时会在停机前拒绝。
        if _sudo_supports_regex(run):
            rules += [f"{install} ^-m 0644 /tmp/akashic-units-[A-Za-z0-9_-]+/{unit.replace('.', '[.]')} "
                      f"/etc/systemd/system/{unit.replace('.', '[.]')}$" for unit in _UNITS]
        text = "".join(f"{service_user} ALL=(root) NOPASSWD: {rule}\n" for rule in rules)
        with tempfile.TemporaryDirectory(prefix="akashic-sudoers-") as temporary:
            staged = Path(temporary) / "akashic-release"
            staged.write_text(text, encoding="utf-8")
            run(["sudo", "visudo", "-cf", str(staged)], check=True, capture_output=True, text=True)
            run(["sudo", "install", "-m", "0440", "-o", "root", "-g", "root", str(staged), str(_SUDOERS)], check=True)
    linger = run(["loginctl", "show-user", service_user, "-p", "Linger", "--value"], check=False, capture_output=True, text=True)
    if linger.stdout.strip() != "yes":
        run(["sudo", "loginctl", "enable-linger", service_user], check=True)


# 列出当前用户的 sudo 规则，逐条确认停启命令都标了 NOPASSWD。只看 `sudo -l <命令>` 的退出码不够：
# 要密码的 ALL 规则也会让它成功，-k 只能排除凭据缓存。换单元的 install 规则写法各机器不同，不在此核对。
def _nopasswd_covers(rules: list[str], *, service_user: str, run: Run) -> bool:
    # root 安装时列的是服务账号的规则，而不是 root 自己的。
    target = ["-U", service_user] if os.geteuid() == 0 and service_user != "root" else []
    listing = run(["sudo", "-k", "-n", *target, "-l"], check=False, capture_output=True, text=True)
    if listing.returncode != 0:
        return False
    allowed: set[str] = set()
    for line in listing.stdout.splitlines():
        if "NOPASSWD:" in line:
            allowed.update(part.strip() for part in line.split("NOPASSWD:", 1)[1].split(", "))
    return all(rule in allowed for rule in rules)


# 规则里的命令路径不取调用者 PATH（/bin 可能排在前面）：优先 /usr/bin，与 hua-home 既有规则逐字一致；
# usr 合并的发行版上 /bin、/usr/sbin 指向同一文件，sudo 按文件本身匹配，sudo 实际从 secure_path 找到哪条都能命中。
_SECURE_PATH = ("/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin", "/usr/local/sbin")


def _sudo_command_path(name: str) -> str:
    for directory in _SECURE_PATH:
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return f"/usr/bin/{name}"


def _sudo_supports_regex(run: Run) -> bool:
    output = run(["sudo", "-V"], check=False, capture_output=True, text=True).stdout
    first = output.splitlines()[0] if output else ""
    numbers = [int(part) for part in first.rsplit(" ", 1)[-1].split("p")[0].split(".") if part.isdigit()]
    return tuple(numbers) >= (1, 9, 10)


# 按服务账号渲染发行版单元，返回与已安装内容不同的部分。
def _unit_changes(
    *, checkout: Path, unit_root: Path, runtime_env: Path | None,
) -> tuple[list[tuple[str, bytes, Path]], dict[str, bytes]]:
    source_root = checkout / "docker" / "host-runtime" / "systemd"
    service_user, service_group, service_home = resolve_service_account(
        installed_unit=(unit_root / _UNITS[0]) if unit_root.joinpath(_UNITS[0]).exists() else None,
        runtime_env=runtime_env,
        environ=os.environ,
        fallback_uid=os.getuid(),
        fallback_gid=os.getgid(),
    )
    if not service_home.is_absolute():
        raise RuntimeError("service user home 必须为绝对路径")
    changed: list[tuple[str, bytes, Path]] = []
    rendered_units: dict[str, bytes] = {}
    for name in _UNITS:
        source = source_root / name
        target = unit_root / name
        if not source.is_file():
            raise RuntimeError(f"release 缺少 systemd unit: {source}")
        rendered = _render_unit(source, service_user, service_group, service_home)
        _require_preserved_environment_file(target, rendered)
        rendered_units[name] = rendered
        if not target.exists() or target.read_bytes() != rendered:
            changed.append((name, rendered, target))
    return changed, rendered_units


def resolve_service_account(
    *,
    installed_unit: Path | None,
    runtime_env: Path | None,
    environ: Mapping[str, str],
    fallback_uid: int,
    fallback_gid: int,
) -> tuple[str, str, Path]:
    """解析运行时服务身份，绝不用 sudo 会话的 euid 覆盖已发布的属主。

    安装链可能以 root 身份被调用（`sudo akashic-release install`），此时
    `os.getuid()` 是 root，会把单元渲染成 `User=root` 和 `/root/.config/...`，
    让下一轮启动因为环境文件不存在而失败。所以按下面的优先级取身份。
    """

    # 1. 已安装单元是运行时属主的权威来源：重装必须保持同一个身份。
    installed = _installed_account(installed_unit)
    if installed is not None:
        return installed
    # 2. 操作者环境文件的所有者就是运行时属主。
    owner = _file_owner(runtime_env)
    if owner is not None:
        return owner
    # 3. sudo 调用者身份优先于 euid；root 调用者不构成"操作者是 root"的证据。
    caller = environ.get("SUDO_USER", "")
    if caller and caller != "root":
        account = pwd.getpwnam(caller)
        raw_gid = environ.get("SUDO_GID", "")
        gid = int(raw_gid) if raw_gid.isdigit() else account.pw_gid
        return account.pw_name, grp.getgrgid(gid).gr_name, Path(account.pw_dir)
    # 4. 只有没有任何操作者证据时才退回当前进程身份。
    account = pwd.getpwuid(fallback_uid)
    return account.pw_name, grp.getgrgid(fallback_gid).gr_name, Path(account.pw_dir)


def _installed_account(unit: Path | None) -> tuple[str, str, Path] | None:
    """读取已安装单元声明的属主；缺失或无效返回 None。"""

    if unit is None or not unit.is_file():
        return None
    user = group = ""
    for line in unit.read_text(encoding="utf-8").splitlines():
        if line.startswith("User="):
            user = line.split("=", 1)[1].strip()
        elif line.startswith("Group="):
            group = line.split("=", 1)[1].strip()
    if not user or not group:
        return None
    try:
        account = pwd.getpwnam(user)
    except KeyError as error:
        raise RuntimeError(f"已安装单元引用了不存在的用户: {user}") from error
    return account.pw_name, group, Path(account.pw_dir)


def _file_owner(path: Path | None) -> tuple[str, str, Path] | None:
    """以运行时环境文件的所有者作为操作者身份。"""

    if path is None:
        return None
    try:
        status = path.stat()
    except OSError:
        return None
    account = pwd.getpwuid(status.st_uid)
    return account.pw_name, grp.getgrgid(status.st_gid).gr_name, Path(account.pw_dir)


def environment_files(rendered: bytes | str) -> tuple[str, ...]:
    """列出单元声明的 EnvironmentFile；保留 systemd 的可选前缀语义。"""

    text = rendered.decode("utf-8") if isinstance(rendered, bytes) else rendered
    values: list[str] = []
    for line in text.splitlines():
        if not line.startswith("EnvironmentFile="):
            continue
        value = line.split("=", 1)[1].strip()
        values.append(value[1:] if value.startswith("-") else value)
    return tuple(values)


def verify_rendered_units(rendered: Mapping[str, bytes]) -> None:
    """写单元之前证明它们引用的环境文件真实存在且为绝对路径。"""

    problems: list[str] = []
    for name, text in sorted(rendered.items()):
        for value in environment_files(text):
            path = Path(value)
            if not path.is_absolute():
                problems.append(f"{name}: EnvironmentFile 必须是绝对路径: {value}")
            elif not path.is_file():
                problems.append(f"{name}: EnvironmentFile 不存在: {value}")
    if problems:
        raise RuntimeError("systemd unit 预检失败，未写入任何单元: " + "; ".join(problems))


def _require_preserved_environment_file(target: Path, rendered: bytes) -> None:
    """重装不得悄悄改变已安装单元的环境文件路径。"""

    if not target.is_file():
        return
    before = set(environment_files(target.read_bytes()))
    after = set(environment_files(rendered))
    if before and after and before != after:
        raise RuntimeError(
            f"systemd unit 重装会改变 EnvironmentFile: {sorted(before)} -> {sorted(after)}"
        )


def _render_unit(
    source: Path,
    service_user: str,
    service_group: str,
    service_home: Path,
) -> bytes:
    text = source.read_text(encoding="utf-8")
    if text.count("User=huashen") != 1 or text.count("Group=huashen") != 1:
        raise RuntimeError(f"systemd unit 用户模板结构无效: {source}")
    rendered = (
        text.replace("User=huashen", f"User={service_user}")
        .replace("Group=huashen", f"Group={service_group}")
        .replace("%h", str(service_home))
    )
    if (
        rendered.count(f"User={service_user}") != 1
        or rendered.count(f"Group={service_group}") != 1
    ):
        raise RuntimeError(f"systemd unit 用户模板未完整渲染: {source}")
    return rendered.encode("utf-8")


def install_operator_entrypoint(
    *,
    checkout: Path,
    backup_root: Path | None,
    target: Path,
) -> bool:
    """安装固定 CLI 入口；备份由部署者选择。"""

    source = checkout / "scripts" / "akashic-release"
    if target.exists() and target.read_bytes() == source.read_bytes():
        return False
    if backup_root is not None and target.exists():
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = backup_root / f"operator-cli-{timestamp}"
        backup.mkdir(parents=True, exist_ok=False)
        shutil.copy2(target, backup / target.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.installing")
    shutil.copy2(source, temporary)
    temporary.chmod(0o755)
    temporary.replace(target)
    return True


# 全新机器首次安装时单元还没装，没有可停的服务；否则两个一起停（命令形状与 sudoers 放行的一致）。
def stop_runtime(*, run: Run) -> None:
    if not any((_SYSTEM_UNIT_ROOT / unit).exists() for unit in _UNITS):
        return
    run(["sudo", "systemctl", "stop", *_UNITS[::-1]], check=True)


def start_bridge(*, run: Run) -> None:
    run(["sudo", "systemctl", "start", _UNITS[0]], check=True)
    run(["systemctl", "is-active", "--quiet", _UNITS[0]], check=True)


def start_core(*, run: Run) -> None:
    run(["sudo", "systemctl", "start", _UNITS[1]], check=True)
    run(["systemctl", "is-active", "--quiet", _UNITS[1]], check=True)
