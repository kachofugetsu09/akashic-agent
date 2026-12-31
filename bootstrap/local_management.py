"""Workspace owner 的本地插件管理口。只转发给 live Root，不持有第二份安装状态。"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import stat
import struct
import sys
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import cast
from uuid import uuid4

from agent.plugin_composition import CompositionRoot, Context, PluginRuntime
from agent.plugin_composition.plugin_updates import PLUGIN_UPDATES, PackageTarget
from agent.plugins.extra_repo import list_heads
from agent.plugins.prerequisites import CONTROLLER_TIMEOUT_S
from agent.restart import RESTART_GATE
from core.common.file_io import run_file_io
from core.common.unix_socket import prepare_unix_socket, socket_alias_path


def _endpoint(workspace: Path, *, create: bool = False) -> Path:
    directory = workspace / "runtime" / "operator"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"本地管理目录必须由当前用户独占: {directory}")
    path = directory / "pkg.sock"
    return path if len(os.fsencode(path)) < 104 else socket_alias_path(directory, path.name)


def _check_peer(stream: socket.socket) -> None:
    # Linux 双向核对内核给出的 UID；其他 Unix 由私有目录限制访问。
    if hasattr(socket, "SO_PEERCRED"):
        raw = stream.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
        if struct.unpack("iII", raw)[1] != os.geteuid():
            raise PermissionError("本地管理只接受实例运行用户")


async def _dispatch(ctx: Context, args: object) -> dict[str, object]:
    updates = ctx.require(PLUGIN_UPDATES)
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in cast(list[object], args)):
        raise ValueError("管理请求必须是字符串数组")
    match cast(list[str], args):
        case ["plugin-status"]:
            return {**updates.status(ctx), "native_install": True, "package_install": True}
        case ["plugin-status", identity] if 0 < len(identity) <= 256:
            status = updates.read(ctx, identity)
            if status is None:
                raise ValueError(f"找不到更新: {identity}")
        case ["plugin-install", source, market, ref, identity, *sparse] if (
            0 < len(source) <= 4096 and 0 < len(market) <= 128 and len(ref) <= 1024
            and 0 < len(identity) <= 256 and len(sparse) <= 128
        ):
            status = await updates.install(ctx, identity, source=source, marketplace=market,
                                           ref=ref, sparse=tuple(sparse))
        case ["plugin-install-native", source, market, ref, raw, proof, *target] if (
            0 < len(source) <= 4096 and 0 < len(market) <= 128 and len(ref) <= 1024
            and len(raw) <= 4096 and len(proof) <= 512
        ):
            package = None
            if target:
                if (len(target) != 2 or not 0 < len(target[0]) <= 128
                        or not re.fullmatch("[0-9a-f]{40}", ref)
                        or (target[1] and not re.fullmatch("[0-9a-f]{40}", target[1]))):
                    raise ValueError("包安装需要名称、固定提交与同一批的索引版本")
                package = PackageTarget(*target)
            elif re.fullmatch("[0-9a-f]{40}", ref):
                # 第一版原生包命令只传 release 提交。尚未登记来源，先核对它仍是唯一匹配的版本。
                heads, index_ref = await run_file_io(lambda: list_heads(source))
                names = [name for name, head in heads.items() if head == ref]
                if len(names) != 1:
                    raise ValueError("无法为旧客户端确认唯一 release 包，请用新版 pkg 重新检查")
                package = PackageTarget(names[0], index_ref)
            # 仅给本次新请求登记来源，禁止拿已有 update_id 改投。登记完即释放业务插件作用域。
            identity = uuid4().hex
            bound = bool(raw and proof) and await updates.bind_origin(
                ctx, identity, raw, proof, ctx.require(RESTART_GATE).boot_id,
            )
            try:
                status = await updates.install(ctx, identity, source=source, marketplace=market, ref=ref, package=package)
            except Exception:
                # 只有 journal 已记下真实失败时才把异常转换成可查回执。
                recorded = updates.read(ctx, identity)
                if recorded is None or recorded.state != "failed":
                    raise
                status = recorded
            return {**asdict(status), "terminal": status.state != "accepted",
                    "notification": "bound" if bound else "unbound"}
        case ["plugin-uninstall", plugin_id] if 0 < len(plugin_id) <= 256:
            return await updates.uninstall(ctx, plugin_id)
        case ["plugin-prerequisites", *needs] if len(needs) <= 32:
            return {"unmet": await updates.unmet(ctx, needs)}
        case ["plugin-set-enabled", plugin_id, switch] if switch in ("on", "off") and 0 < len(plugin_id) <= 256:
            return await updates.set_enabled(ctx, plugin_id, switch == "on")
        case ["plugin-set-enabled", plugin_id, "off", identity] if 0 < len(plugin_id) <= 256 and 0 < len(identity) <= 256:
            return await updates.set_enabled(ctx, plugin_id, False, if_update=identity)
        case _:
            raise ValueError("未知管理命令或参数无效")
    return {**asdict(status), "terminal": status.state != "accepted"}


async def _listen(ctx: Context) -> None:
    connections: set[asyncio.Task[None]] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            connections.add(task)
        try:
            _check_peer(writer.get_extra_info("socket"))
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=5)
                if not line:
                    return
                async with ctx.runtime_scope():
                    permit = ctx.require(RESTART_GATE).acquire()
                    try:
                        result = await _dispatch(ctx, json.loads(line))
                    finally:
                        permit.release()
                response = json.dumps({"result": result})
            except Exception as error:
                response = json.dumps({"error": str(error) or type(error).__name__})
            writer.write(response.encode() + b"\n")
            await asyncio.wait_for(writer.drain(), timeout=5)
        except (ConnectionError, PermissionError, TimeoutError):
            pass
        finally:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            except (ConnectionError, OSError, TimeoutError, asyncio.CancelledError):
                pass
            if task is not None:
                connections.discard(task)

    async def setup() -> Callable[[], Awaitable[None]]:
        path = _endpoint(ctx.runtime.workspace, create=True)
        prepare_unix_socket(path)
        server = await asyncio.start_unix_server(handle, path=path, start_serving=False)
        try:
            path.chmod(0o600)
            await server.start_serving()
        except BaseException:
            server.close()
            raise

        async def stop() -> None:
            server.close()
            if sys.version_info < (3, 13):
                path.unlink(missing_ok=True)
            for conn in tuple(connections):
                _ = conn.cancel()
            if connections:
                _ = await asyncio.gather(*connections, return_exceptions=True)
            await server.wait_closed()

        return stop

    _ = await ctx.effect(setup, label="local-management")


async def mount(root: CompositionRoot, workspace: Path) -> None:
    if os.name == "posix":
        runtime = PluginRuntime("core:operator", root.generation_id, Path(__file__).parent,
                                workspace / "runtime" / "operator", workspace, {})
        _ = await root.mount(_listen, name=runtime.plugin_id, runtime=runtime, inject=(PLUGIN_UPDATES, RESTART_GATE))


def request(workspace: Path, *args: str) -> dict[str, object]:
    with socket.socket(socket.AF_UNIX) as stream:
        # 启用与在线安装可能先在管理操作之外等待 Controller 准备镜像。
        preparing = args[:1] in (("plugin-install",), ("plugin-install-native",)) or (
            args[:1] == ("plugin-set-enabled",) and args[-1] == "on"
        )
        stream.settimeout(300 + CONTROLLER_TIMEOUT_S if preparing else 300)
        stream.connect(str(_endpoint(workspace)))
        _check_peer(stream)
        stream.sendall(json.dumps(args).encode() + b"\n")
        with stream.makefile("rb") as response:
            raw = response.readline()
        if not raw:
            raise ConnectionError("本地插件管理连接已关闭")
        payload = cast(dict[str, object], json.loads(raw))
        if "error" in payload:
            raise RuntimeError(str(payload["error"]))
        return cast(dict[str, object], payload["result"])


async def management(arguments: tuple[str, ...], *, workspace: Path, config_path: Path, command: str) -> int:
    if command == "plugin-install":
        parser = argparse.ArgumentParser(prog=command)
        _ = parser.add_argument("--source", required=True)
        _ = parser.add_argument("--marketplace", default="local")
        _ = parser.add_argument("--ref", default="")
        _ = parser.add_argument("--sparse", default="")
        _ = parser.add_argument("--update-id", default=uuid4().hex)
        options = parser.parse_args(arguments)
        arguments = (options.source, options.marketplace, options.ref, options.update_id,
                     *(part.strip() for part in str(options.sparse).split(",") if part.strip()))
    elif command in ("plugin-status", "plugin-uninstall"):
        arguments = tuple(arg for arg in arguments if arg != "--json")
    try:
        result = await asyncio.to_thread(request, workspace, command, *arguments)
    except (FileNotFoundError, ConnectionRefusedError):
        print("没有可连接的本地插件管理端点", file=sys.stderr)
        return 3
    except (RuntimeError, OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0
