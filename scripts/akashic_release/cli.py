from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from scripts.akashic_release.activate import activate_release, resume_release
from scripts.akashic_release.doctor import read_environment, verify_release
from scripts.akashic_release.extra import ExtraOptions
from scripts.akashic_release.manifest import read_json, release_lock
from scripts.akashic_release.migrate import migration_plan
from scripts.akashic_release.model import ReleasePaths
from scripts.akashic_release.prepare import (
    ensure_services_network,
    prepare_generation,
    verify_host_prerequisites,
)
from scripts.akashic_release.source import commit_subject, resolve_target
from scripts.akashic_release.source import verify_bootstrap_checkout
from scripts.akashic_release.warm import StateCacheWarmer

_DEFAULT_ORIGIN = "https://github.com/kachofugetsu09/akashic-agent.git"
_DEFAULT_ROOT = Path("/srv/data/services/akashic")
_DEFAULT_ENV = Path.home() / ".config/akashic-container/runtime.env"
_FALLBACK_MISE = Path.home() / ".local/bin/mise"


# PATH 里的 mise 优先（pacman/apt/brew 装在 /usr/bin），没有再用官方安装脚本的位置。
def _default_mise() -> Path:
    found = shutil.which("mise")
    return Path(found) if found else _FALLBACK_MISE


# 自部署沿用已安装版本记录的 mise（runtime.env 的 AKASHIC_MISE）；没有记录时同 _default_mise。
def _resolve_mise(args: argparse.Namespace) -> None:
    if getattr(args, "mise", True) is not None:
        return
    environment = getattr(args, "runtime_env", None)
    if args.command == "submit" and environment is not None and environment.exists():
        recorded = read_environment(environment).get("AKASHIC_MISE")
        if recorded:
            args.mise = Path(recorded)
            return
    args.mise = _default_mise()


_run = subprocess.run


def _confirm(commit: str, subject: str, current: str | None, *, yes: bool) -> None:
    print(f"当前版本：{current[:12] if current else '未安装'}")
    print(f"目标版本：{commit[:12]}  {subject}")
    if yes:
        return
    if not sys.stdin.isatty():
        raise RuntimeError("非交互安装必须显式传 --yes")
    if input("开始安装？[Y/n] ").strip().lower() not in ("", "y", "yes"):
        raise RuntimeError("已取消安装")


def install(args: argparse.Namespace, *, self_deploy: dict[str, object] | None = None) -> dict[str, object]:
    paths = ReleasePaths(args.root.resolve())
    checkout = args.source_checkout.resolve(strict=True)
    commit = resolve_target(args.origin, args.commit, run=_run)
    verify_bootstrap_checkout(checkout, commit, args.origin, run=_run)
    active_path = paths.activation / "active.json"
    current = (
        str(read_json(active_path).get("targetCommit"))
        if active_path.exists()
        else None
    )
    _confirm(commit, commit_subject(checkout, run=_run), current, yes=args.yes)

    if args.inputs is not None and args.plan is None:
        raise ValueError("--inputs 需要 --plan")
    if args.no_activate and (args.plan is not None or args.backup):
        raise ValueError("--no-activate 只准备产物；部署清单和备份选项在实际安装时提供")

    with release_lock(paths.run / "release.lock"):
        paths.create_layout()
        verify_host_prerequisites(mise=args.mise, run=_run)
        existing = read_environment(args.runtime_env) if args.runtime_env.exists() else {}
        ensure_services_network(name=existing.get("AKASHIC_SERVICES_NETWORK", "akashic-services"), run=_run)
        # 页缓存跨进程保留：只准备产物的一轮也预热，自部署 worker 停机前即可命中。
        warmer = StateCacheWarmer(paths.state / "workspace")
        warmer.start()
        manifest = prepare_generation(
            paths=paths,
            bootstrap_checkout=checkout,
            commit=commit,
            origin=args.origin,
            mise=args.mise,
            run=_run,
            runtime_env=args.runtime_env,
            installed_unit=args.unit_root / "akashic-host-bridge.service",
        )
        status = "prepared"
        if args.no_activate:
            warmer.wait()
        else:
            status = activate_release(
                paths=paths,
                manifest_path=paths.release(commit),
                environment_file=args.runtime_env,
                mise=args.mise,
                run=_run,
                plan=args.plan,
                inputs=args.inputs,
                backup=args.backup,
                unit_root=args.unit_root, cli_path=args.cli_path,
                self_deploy=self_deploy, warmer=warmer,
                extra=ExtraOptions(enabled=not getattr(args, "no_extra", False),
                                   repo=getattr(args, "extra_repo", None),
                                   inputs=getattr(args, "extra_inputs", None),
                                   allow_retire=getattr(args, "allow_retire", False),
                                   profile=getattr(args, "profile", None),
                                   groups=tuple(item for item in getattr(args, "groups", "").split(",") if item),
                                   assume_yes=getattr(args, "yes", False), reselect=getattr(args, "reselect", False)),
            )
    # 全新安装激活后直接给出登录链接；升级不打印。
    if status == "activated" and current is None and self_deploy is None:
        print(login_link(args.runtime_env), file=sys.stderr)
    # 降级的外置插件进入 install 结果，自部署 worker 的 status 也能看到。
    runtime_check = (read_json(paths.activation / "active.json").get("runtimeCheck")
                     if status == "activated" else None)
    return {
        "status": status,
        "commit": commit,
        "imageId": manifest["imageId"],
        "backupRequested": args.backup,
        "extra": read_json(paths.activation / "active.json").get("extra") if status == "activated" else None,
        "degradedExternal": (runtime_check.get("degraded_external", {})
                             if isinstance(runtime_check, dict) else {}),
    }


# 一次性网页登录链接：在运行中的 Core 容器里签发，端口换成宿主映射出来的端口。
def login_link(runtime_env: Path) -> str:
    values = read_environment(runtime_env)
    command = ["docker", "exec", "--env", f"AKASHIC_PUBLIC_PORT={values.get('AKASHIC_PUBLISHED_WEB_PORT', '2236')}",
               values.get("AKASHIC_CONTAINER_NAME", "akashic-core"), "/opt/venv/bin/python", "/opt/akashic/source/main.py",
               "web-login", "--config", values["AKASHIC_CONFIG"], "--workspace", values["AKASHIC_WORKSPACE"]]
    return _run(command, check=True, capture_output=True, text=True).stdout.strip()


# 包管理转发到运行中的 Core 容器，自动带上这台机器的 config 与 workspace；退出码原样返回。
def pkg(args: argparse.Namespace) -> dict[str, object]:
    values = read_environment(args.runtime_env)
    command = ["docker", "exec", *(["-it"] if sys.stdin.isatty() and sys.stdout.isatty() else []), values.get("AKASHIC_CONTAINER_NAME", "akashic-core"),
               "/opt/venv/bin/python", "/opt/akashic/source/main.py", "pkg", *args.pkg_args,
               "--config", values["AKASHIC_CONFIG"], "--workspace", values["AKASHIC_WORKSPACE"]]
    raise SystemExit(subprocess.run(command, check=False).returncode)


def login(args: argparse.Namespace) -> dict[str, object]:
    print(login_link(args.runtime_env), file=sys.stderr)
    return {"status": "ok"}


def doctor(args: argparse.Namespace) -> dict[str, object]:
    verify_release(args.runtime_env)
    return {"status": "healthy", "runtimeEnv": str(args.runtime_env)}


def resume(args: argparse.Namespace) -> dict[str, object]:
    paths = ReleasePaths(args.root.resolve(strict=True))
    with release_lock(paths.run / "release.lock"):
        status = resume_release(paths=paths, attempt_path=args.attempt,
                                environment_file=args.runtime_env, mise=args.mise, run=_run,
                                unit_root=args.unit_root, cli_path=args.cli_path)
    return {"status": status, "attempt": str(args.attempt)}


# 只读：当前实例的用户 patch 相对正在运行的 preset 改了什么，以及哪些 row 已经和 preset 相同。
# preset 就是运行检出里的 bundles/；发行版市场的 row 指向检出里已没有的插件时列为 notShipped（退役或改名留下的），
# 同 DSH 的 patch 未匹配警告。
def preset_diff(args: argparse.Namespace) -> dict[str, object]:
    from agent.plugins.bundles import preset_differences
    from scripts.akashic_release.doctor import read_environment

    checkout = Path(read_environment(args.runtime_env)["AKASHIC_RUNTIME_CHECKOUT"])
    groups: dict[str, list[dict[str, object]]] = {"changed": [], "added": [], "same": []}
    for item in preset_differences(ReleasePaths(args.root).state / "workspace", checkout):
        groups[item.kind].append({
            "plugin": item.plugin, "fields": list(item.fields),
            "preset": None if item.preset is None else {"disabled": item.preset.disabled, "config": dict(item.preset.config)},
            "user": {"disabled": item.user.disabled, "config": dict(item.user.config)},
        })
    missing = [item["plugin"] for item in groups["added"]
               if str(item["plugin"]).endswith("@release")
               and not (checkout / "plugins" / str(item["plugin"]).split("@")[0]).is_dir()]
    return {"status": "ok", "preset": str(checkout / "bundles"), **groups, "notShipped": missing}


def restore_state(args: argparse.Namespace) -> dict[str, object]:
    from scripts.akashic_release.activate import restore_state as restore

    paths = ReleasePaths(args.root.resolve(strict=True))
    with release_lock(paths.run / "release.lock"):
        restore(paths=paths, attempt_path=args.attempt)
    return {"status": "restored", "attempt": str(args.attempt)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="akashic-release")
    subparsers = parser.add_subparsers(dest="command", required=True)

    install_parser = subparsers.add_parser("install")
    install_parser.add_argument("--source-checkout", type=Path, required=True)
    install_parser.add_argument("--commit")
    install_parser.add_argument("--origin", default=_DEFAULT_ORIGIN)
    install_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    install_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    install_parser.add_argument("--mise", type=Path, default=None)
    install_parser.add_argument(
        "--unit-root", type=Path, default=Path("/etc/systemd/system")
    )
    install_parser.add_argument(
        "--cli-path", type=Path, default=Path.home() / ".local/bin/akashic-release"
    )
    install_parser.add_argument("--yes", action="store_true", help="不确认直接部署；首次安装时也不提问（等于 --profile full）")
    install_parser.add_argument("--no-activate", action="store_true")
    install_parser.add_argument("--plan", type=Path, help="显式外置插件目标；省略时更新 Core/Bridge 与内置 preset，并先执行必要内置迁移")
    install_parser.add_argument("--inputs", type=Path, help="清单引用的 bundle/wheels 目录")
    install_parser.add_argument("--backup", action="store_true", help="停止期备份 state 和 runtime.env；默认不备份")
    install_parser.add_argument("--no-extra", action="store_true", help="不在停机前联网求 extra 插件（首装、换来源、升级）")
    install_parser.add_argument("--extra-repo", help="extra 仓库地址，默认取 AKASHIC_EXTRA_REPO 或内置常量")
    install_parser.add_argument("--extra-inputs", type=Path,
                                help="预先下载好的 extra 输入目录（此前联网部署留下的 .inputs 目录），不联网")
    install_parser.add_argument("--allow-retire", action="store_true",
                                help="确认让在用的内置插件随新发行版消失（发行版不再提供且 extra 上游也没有）；默认拒绝，自部署不传")
    install_parser.add_argument("--profile", choices=("full", "minimal", "custom"), help="首次安装的扩展包选择；不给且有终端就提问，没有终端（或 --yes）只装核心，扩展包在网页引导里挑选")
    install_parser.add_argument("--groups", default="", help="首次安装自选的包组（逗号分隔，隐含 custom）")
    install_parser.add_argument("--reselect", action="store_true", help="首次安装失败后重跑时重新选择（默认沿用上次的选择，不再提问）")
    install_parser.set_defaults(handler=install)

    doctor_parser = subparsers.add_parser("doctor")
    doctor_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    doctor_parser.set_defaults(handler=doctor)

    login_parser = subparsers.add_parser("login", help="打印一次性网页登录链接")
    login_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    login_parser.set_defaults(handler=login)

    pkg_parser = subparsers.add_parser("pkg", help="在 Core 容器里运行 akashic pkg（list / install / upgrade / source ...）")
    pkg_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    pkg_parser.add_argument("pkg_args", nargs=argparse.REMAINDER)
    pkg_parser.set_defaults(handler=pkg)

    resume_parser = subparsers.add_parser("resume", help="只重试已发布版本的启动和验收")
    resume_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    resume_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    resume_parser.add_argument("--mise", type=Path, default=None)
    resume_parser.add_argument("--attempt", type=Path, required=True)
    resume_parser.add_argument("--unit-root", type=Path, default=Path("/etc/systemd/system"))
    resume_parser.add_argument("--cli-path", type=Path, default=Path.home() / ".local/bin/akashic-release")
    resume_parser.set_defaults(handler=resume)

    restore_parser = subparsers.add_parser("restore-state", help="按部署回执里的恢复点还原选择、patch 与插件 cache 指针（先停服务）")
    restore_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    restore_parser.add_argument("--attempt", type=Path, required=True, help="部署回执（deploy-*.json），含恢复点与发布结果")
    restore_parser.set_defaults(handler=restore_state)

    migrate_parser = subparsers.add_parser("migrate")
    migrate_parser.add_argument("--snapshot-manifest", type=Path, required=True)
    migrate_parser.set_defaults(
        handler=lambda args: migration_plan(args.snapshot_manifest)
    )
    from scripts.akashic_release.self_deploy import submit, status, worker
    submit_parser = subparsers.add_parser("submit", help="在本次 Shell 回合正常结束并送达后部署")
    submit_parser.add_argument("--commit", required=True)
    submit_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    submit_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    submit_parser.add_argument("--mise", type=Path, default=None)
    submit_parser.add_argument("--timeout", type=int, default=600)
    submit_parser.add_argument("--backup", action="store_true")
    submit_parser.add_argument("--session", help="部署失败时注入并唤醒的会话；默认是发起调用的会话")
    submit_parser.set_defaults(handler=submit)
    diff_parser = subparsers.add_parser("preset-diff", help="只读：列出本实例相对 preset 的启停与配置覆盖")
    diff_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    diff_parser.add_argument("--runtime-env", type=Path, default=_DEFAULT_ENV)
    diff_parser.set_defaults(handler=preset_diff)
    status_parser = subparsers.add_parser("status", help="查询宿主部署任务，不启动模型回合")
    status_parser.add_argument("request_id")
    status_parser.add_argument("--root", type=Path, default=_DEFAULT_ROOT)
    status_parser.set_defaults(handler=status)
    worker_parser = subparsers.add_parser("self-deploy-worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--request", type=Path, required=True)
    worker_parser.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    worker_parser.set_defaults(handler=worker)
    return parser


_FAILURE_LABELS = {"install": "安装失败", "resume": "恢复启动失败", "submit": "提交自部署失败",
                   "login": "获取登录链接失败", "pkg": "包管理失败", "doctor": "检查失败", "status": "查询部署状态失败"}


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    # 与 start 同一条规则：离线输入已经决定了要装的包，不能再给 --profile/--groups。
    if getattr(args, "extra_inputs", None) and (getattr(args, "profile", None) or getattr(args, "groups", "")):
        parser.error("--extra-inputs 是预先下载好的输入目录，已经决定了要装的包，不能同时给 --profile/--groups")
    _resolve_mise(args)
    # 已知失败只打一行原因（按子命令说是哪一步失败）；完整调用栈留给 AKASHIC_DEBUG=1。
    try:
        result = args.handler(args)
    except (RuntimeError, ValueError, FileExistsError, FileNotFoundError, subprocess.CalledProcessError) as error:
        if os.environ.get("AKASHIC_DEBUG") == "1":
            raise
        detail = error.stderr.strip()[-600:] if isinstance(error, subprocess.CalledProcessError) and error.stderr else ""
        label = _FAILURE_LABELS.get(args.command, f"{args.command} 失败")
        print(f"{label}：{error}" + (f"\n{detail}" if detail else ""), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
