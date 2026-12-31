# 使用手册

安装见 [README](../README.md)。这里是装好之后会用到的操作。

## 首次安装与恢复

安装器会准备 Docker 底座和固定版本的宿主工具，再从官方索引下载全量插件。第一次安装需要联网，下载或校验失败时请修复网络后重跑安装命令，不要手工删除工作区或编辑选择文件。网页引导只负责设置密码、模型和可选服务，不会再要求选择安装哪些功能。

宿主桥和工作负载控制器从 `OFFICIAL_REF` 固定的官方源码加载，独立于工作区内可热更新的插件。升级旧实例前请先备份；如果发布涉及数据库迁移，不要只把 Docker 镜像切回旧版本。

## 数据在哪里

全部在 `/srv/data/services/akashic` 下：`state/` 是配置、会话、插件和记忆，`runtime-sources/`、`releases/`、`bridge-venvs/` 是各个版本的程序，`activation/` 是每次部署的记录。服务的环境文件在 `~/.config/akashic-container/runtime.env`。各类数据的具体位置和恢复方法，见[持久状态地图](./design/persistence-state-map.md)。

备份就是先停服务，再打包 `state/`：

```bash
sudo systemctl stop akashic-core akashic-host-bridge
tar czf ~/akashic-state.tgz -C /srv/data/services/akashic state
sudo systemctl start akashic-host-bridge akashic-core
```

## 更新

直接对 Akashic 说“更新一下自己”：它会提交一次自部署，停机、换版本、启动并核对健康，失败时自动回到原版本，结束后在对话里告诉你结果。也可以自己重新运行 README 里的安装命令，它会显示当前版本和目标版本，确认后同样停机换版。

### 插件

功能插件单独更新，不需要更新整个程序。可以直接对 Akashic 说“检查一下插件更新”，也可以在“功能设置”→“插件”里操作。命令行用法：

```bash
akashic-release pkg list --remote   # 看哪些可以升级
akashic-release pkg upgrade         # 全部升级（官方与各私有源）
akashic-release pkg upgrade --source release   # 只升级官方插件
akashic-release pkg upgrade --source fleet     # 只升级私有源 fleet
akashic-release pkg upgrade calendar           # 只升级一个
```

每个包只从它原来的来源升级，不会换到别的来源。某个私有源连不上时，只有它自己的包报错，其余照常升级。

在线批量升级按来源索引里的依赖顺序处理本次选中的包。公共合同变化时，提供方及依赖它的新版本会显示 `restart-required`，当前版本继续运行，下次启动才切换。若提示镜像准备失败，修复后重新运行 `pkg upgrade <包名>`。磁盘热加载可手动重扫同一版本。

在线安装或升级返回 `in-progress` 和 `update_id` 时，宿主已接手。让发起更新的命令和当前回复结束，它们可能还在使用旧版本。等待期间旧版本通常继续服务。持续有请求时，宿主会逐步限制阻塞切换的插件接收新写入，等已接收的调用结束再切换。无需反复升级。

加 `--json` 可取得每个包的回执。带更新 ID 的 `in-progress` 本身不会导致退出码为 1。确认生效要看运行时 CLI 的 `plugin-status <update_id>` 返回 `active`。在 Akashic 的 Shell 里可运行

```sh
"$AKASHIC_RUNTIME_CLI" plugin-status '<update_id>' --config "$AKASHIC_CONFIG" --workspace "$AKASHIC_WORKSPACE"
```

`notification=bound` 表示已登记原会话，超出排空预算仍在等待时会有一次提醒，随后报告实际结果。`unbound` 表示没有登记会话，请保留更新 ID 自行查询。单独打开的命令行不会把结果发给最近聊天的人。旧版本缺少这些字段时也请主动查询。

如果回执写着“已安装但未启用”，请先补齐列出的前置条件，再启用插件。旧调用结束后，宿主会按停用选择关闭旧版本。`landed=true` 表示制品已安装，`disabled_reason` 记录当时缺少的条件。这个请求在排空结束后显示 `superseded`，重新启用后仍保留原结果。安装落地后启动或清理出错会显示 `failed`。

之后换到其他版本、停用或卸载插件，原先激活成功的更新也会显示 `superseded`。此时 `landed` 记录的是当时的安装结果。要看现在装了哪些包、哪些正在运行，请用 `pkg list` 和不带 ID 的 `plugin-status`。

在线更新由实例检查前置条件，缩短等待时间或退出命令不会跳过检查。旧实例不能接管有前置条件的包时，新命令会在提交前提示升级实例。请使用与实例配套的包命令。配置页里的等待提示记录命令结束时的情况，当前运行情况请看已装列表。

离线安装时，命令持有维护锁，在本机检查同一份包声明。返回的更新 ID 可在下次启动后查询，不会登记会话通知。发现前置条件记录损坏或无法核对指定索引时，请先解决错误再安装，不能根据过期缓存判断是否可以启用。

### 私有源

和 [akashic-plugins](https://github.com/kachofugetsu09/akashic-plugins) 同样结构的仓库都可以当插件来源，可以登记多个，类似 pacman 的仓库。

1. 仓库结构：`plugins/<插件目录>/`（每个目录一个插件，插件仓库也可以用 git submodule 放进来），加上根目录的 `groups.toml`（每个插件归入一个组，格式见官方仓库）。
2. 发布：插件的前端已经构建好并提交在仓库里时，用官方仓库的 `scripts/publish_source.py --root . --bare <临时目录> --remote <仓库地址>`，生成 `index` 分支和每个插件一条 `release/<插件名>` 分支。可以放进 GitHub Actions，推送后自动发布。
3. 登记：

```bash
akashic-release pkg source add fleet https://github.com/me/akashic-fleet.git --token <只读 token>   # 公开仓库不用 --token
akashic-release pkg source list
akashic-release pkg groups --source fleet
akashic-release pkg install fleet/calendar      # 也可以只写 calendar：按来源顺序取第一个有它的
akashic-release pkg source remove fleet         # 已装的包保留，只是不再随这个来源更新
```

- 来源名称就是插件 ID 的后缀（`calendar@fleet`），装过包以后不要改名。
- 私有仓库用 GitHub fine-grained token，只给这一个仓库的 Contents 只读权限。token 单独存放在插件目录的 `source-tokens/` 下，只在拉取时临时交给 git，不写进任何仓库配置。
- 同名包按来源顺序查找：官方源永远排第一，私有源按登记顺序。
- 已装的插件想换到另一个来源（比如私有源里的插件进了官方源）：`akashic-release pkg move calendar@fleet --source release`。插件 ID 会变成 `calendar@release`，数据目录和插件自己存的状态一起迁过去；新来源装不上时旧数据不动，可以从原来源重装。来源名与原 ID 后缀相同时（例如 `pkg move calendar@github --source github`）ID 不变，只是改从这个来源重装，适合修正 `pkg list` 里来源显示成 `git:...` 的包。

换来源时也请保留新安装的更新 ID。旧来源卸载后，新来源可能仍在应用、已安装但未启用，或已经落地但激活失败。安装结果未确认时会保留复制到新目录的数据。请先查原 ID 和当前选择，再决定如何处理目录。

## 换端口

默认端口是 2236。被其他程序占用，或想换一个时，在安装命令的 `sh` 前加 `AKASHIC_PORT=2237` 重新运行一次即可，之后的更新会沿用新端口。

## 登录

网页可以执行 Shell 命令和读写文件，所以带有登录门，只有你能进。用户名是 `akashic`。

- **一次性登录链接**：在运行 Akashic 的机器上执行 `akashic-release login`（在 `~/.local/bin` 下），会得到一条 2 分钟内有效、只能用一次的登录链接。
- **记住设备**：默认 90 天内免登录。在别人的电脑上登录时，请取消勾选“记住这台设备”。
- **忘记密码**：用上面的一次性登录链接进入即可。也可以在 Telegram 或 QQ 里让 Akashic 帮你重置。

SDK、CLI 等程序调用走本机 unix socket，不经过登录门。

## 从其他设备访问

默认只能在运行 Akashic 的那台机器上打开（`http://localhost:2236`）。

想在其他设备上通过域名访问，可以用 Cloudflare Tunnel、nginx、Caddy 等工具，把域名转发到这台机器的 `localhost:2236`。需要注意：

- 反向代理要把原始 Host 转给 Akashic，例如 nginx 写 `proxy_set_header Host $host;`。否则网页的写操作和实时连接会被同源检查拒绝。
- 公网访问请使用 HTTPS。

## 记忆

Akashic 的记忆怎么记、怎么查、怎么改，见[记忆手册](../_handbook/memory-markdown.md)。

## 网络代理（含 WSL2）

需要通过代理访问外网（例如 WSL2 `mirrored` 搭配宿主机 mihomo / Clash TUN）时，注意区分不同执行位置能连到的代理地址：

- **安装阶段**：在运行安装命令的终端里设置 `HTTP_PROXY` / `HTTPS_PROXY`（如本机 `http://127.0.0.1:7890`），并确保 WSL2 发行版内的 Docker Engine（`docker.service`）已配置可拉取镜像的代理。求取扩展包与依赖时会使用 `--network host` 容器并透传终端里的代理变量。
- **运行阶段**：`akashic-core` 运行在 Docker bridge 网络内，容器里的 `127.0.0.1` 指向容器自身。需要容器走代理时，在 `~/.config/akashic-container/runtime.env` 中配置**从 Core 容器内实测可达**的代理地址（例如开启代理的局域网监听或把宿主网桥端口中继到本机代理；以下 `172.17.0.1:17890` 仅为示例）：

```bash
HTTP_PROXY=http://172.17.0.1:17890
HTTPS_PROXY=http://172.17.0.1:17890
NO_PROXY=127.0.0.1,localhost,::1,172.17.0.1
```

改完后重启 `akashic-core` 即可生效。Core 自身健康检查与内部 workload 容器探活均已禁用环境代理，不会受 `HTTP_PROXY` 影响。
