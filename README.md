[![欢迎加入交流群](https://img.shields.io/badge/QQ%E4%BA%A4%E6%B5%81%E7%BE%A4-%E6%AC%A2%E8%BF%8E%E5%8A%A0%E5%85%A5-2ea44f?style=for-the-badge)](./COMMUNICATION.md)

# Akashic Agent

Akashic 是一个会主动找你的 AI 伙伴：能聊天，能根据你订阅的信息主动发消息，空闲时还会在后台帮你做事。

## 安装

支持 Linux（x86_64）。先装好这三样，安装脚本只检查、不代装：

- **Docker**（含 compose 插件），并把自己加入 `docker` 组后重新登录；
- **Git** 和 **python3**（发行版自带的即可）；
- **[mise](https://mise.jdx.dev/)**：`curl https://mise.run | sh`，或用发行版的包管理器装（如 `pacman -S mise`），装在 PATH 里任意位置都行。

然后复制这一行运行：

```bash
curl -fsSL https://raw.githubusercontent.com/kachofugetsu09/akashic-agent/main/scripts/install-akashic.sh | sh
```

中途会要一次 sudo 密码：在 `/srv/data/services/akashic` 建目录、装 systemd 服务，并写一份只放行"停止/启动 Akashic 服务"的免密规则（`/etc/sudoers.d/akashic-release`），以后 Akashic 就能自己更新自己。默认先拉取已构建好的镜像，几分钟内装完；拉不到时在本机构建，要多等一会儿，还需要 docker buildx 插件。装完后终端会打印一条登录链接，在浏览器里打开即可。管理命令 `akashic-release` 装在 `~/.local/bin` 下；有的发行版默认不把这个目录放进 `PATH`，可以用完整路径 `~/.local/bin/akashic-release`，或在 `~/.bashrc` 里加一行 `export PATH="$HOME/.local/bin:$PATH"`。

想从自己的 fork 安装和自部署：把命令里的地址换成 fork 里的脚本，并在 `sh` 前加 `AKASHIC_INSTALL_ORIGIN=https://github.com/<你>/akashic-agent.git`；以后 Akashic 自部署也从这个仓库取版本。

如果提示 2236 端口被占用，在命令前加上端口再运行一次：`curl -fsSL … | AKASHIC_PORT=2237 sh`。

Akashic 的 Shell 和文件工具直接在这台机器上以你的身份运行（和你自己在终端里操作一样），浏览器等重活在容器里。

### Windows（WSL2）

Windows 用户请通过 **WSL2**（推荐 Ubuntu 24.04）运行：

1. 在 WSL2 的 `/etc/wsl.conf` 中确认开启 systemd（改完在 Windows 端执行 `wsl --shutdown` 重启一次生效）：
   ```ini
   [boot]
   systemd=true
   ```
2. 在 WSL2 发行版内安装由 systemd 管理的 **Docker Engine**（需提供 `docker.service`，不要仅用 Docker Desktop 的 WSL2 集成），并准备好 `git`、`python3` 与 `mise`，随后按上方 Linux 安装命令执行即可。
3. **读写 Windows 文件**：Shell 与文件工具运行在 WSL2 宿主内，可通过 `/mnt/c`、`/mnt/d` 等路径直接操作 Windows 宿主机文件；默认发布端口下可在 Windows 浏览器打开 `http://localhost:2236`（如更改过 `AKASHIC_PORT` 或关闭了 WSL 端口转发，请按实际地址访问）。
4. **网络代理**：若 Windows 侧使用 Clash / mihomo 等代理（尤其是 `networkingMode=mirrored` + TUN 模式），安装与容器运行期的代理配置见[使用手册 · 网络代理（含 WSL2）](./docs/user-guide.md#网络代理含-wsl2)。

## 第一次打开

1. **设置密码**：页面会让你设置一个自己的密码，至少 10 个字符。以后在其他设备上登录时使用。
2. **跟着引导走**：
   - **连接模型**（必须）：选一个模型服务，填入它的 API Key：内置 DeepSeek、智谱 GLM 等预设；其他兼容 OpenAI 接口的服务选“自定义 API”，再填地址。
   - 聊天软件、记忆等后面几步都可以先跳过，以后在“功能设置”里随时开。
3. **开始对话**。

想要更多功能，可以直接对 Akashic 说“帮我装上某某功能”，也可以在“功能设置”→“插件”里安装。

## 插件与扩展

第一次安装会从[官方插件仓库](https://github.com/kachofugetsu09/akashic-plugins)取得完整的官方插件组合。无需挑选最小版或手动补装聊天界面。需要额外账号、设备或系统依赖的功能，仍需配置后才能使用。

- **本仓库**维护插件运行时、SDK、包管理和部署工具。Docker 镜像不包含业务插件。重新启动时恢复已提交的选择，不自动跟随上游分支升级。
- **官方插件仓库**维护 Agent 主循环、账本、模型、工具、Web、引导和其他功能。每个插件从自己的 `release/<插件名>` 分支安装。
- **管理插件**：打开“功能设置”→“插件”，或运行 `akashic-release pkg list`。普通插件可在线安装、换代，更新时相关功能可能暂不可用。更换底座、宿主工具或执行离线数据迁移仍需走部署流程。
- **私有源**：自己的插件可以放进一个和官方扩展仓库同样结构的仓库（私有仓库也行），用 `pkg source add <名称> <地址>` 登记成来源，可以登记多个；安装和更新跟官方插件走同一套命令，详见[使用手册](./docs/user-guide.md#私有源)。
- **自建插件**：想让 Akashic 自己扩展新能力时，它会按内置 Skill [`develop-akashic-plugin`](https://github.com/kachofugetsu09/akashic-plugins/blob/main/plugins/skills/bundled/develop-akashic-plugin/SKILL.md) 写插件源码并热加载。

## 手机

- **[Akashic Android Shell](https://github.com/kachofugetsu09/akashic-android-shell/releases)**：Android 原生外壳，在手机上用 Akashic，不依赖 Google 推送也能收到消息通知。
- **让 Akashic 操作手机**：在 Shell 里开启后台手机控制，再到“功能设置”里配置已安装的手机端侧插件（phone-use、phone-assist）。它在一块独立的后台虚拟屏上操作，不占用你正在看的屏幕；首次启用需要在 Wi-Fi 下开一次无线调试。

## 常用操作

| 想做的事 | 命令 |
| --- | --- |
| 停止 | `sudo systemctl stop akashic-core akashic-host-bridge` |
| 再次启动 | `sudo systemctl start akashic-host-bridge akashic-core` |
| 看日志 | `journalctl -u akashic-core -n 200` |
| 拿登录链接 | `~/.local/bin/akashic-release login` |
| 更新到最新版 | 重新运行安装命令，或直接对 Akashic 说“更新一下自己” |

更新、备份、换端口、从其他设备访问、忘记密码等操作，见[使用手册](./docs/user-guide.md)。

## 出问题了

1. 先看日志（见上表）里最后的报错。
2. 处理后重新运行启动命令。中途失败了，直接再运行一次即可，已完成的步骤不会重做。
3. 还是不行，就带上日志的最后 200 行，到 [Issues](https://github.com/kachofugetsu09/akashic-agent/issues) 提问，或者加[交流群](./COMMUNICATION.md)。

## 给 AI 助手的安装说明

如果你是正在帮用户安装 Akashic 的 AI 助手，按下面做：

- 先确认 `docker info`、`docker compose version`、`git --version`、`python3 --version`、`mise --version`（或 `~/.local/bin/mise --version`）都能运行；缺哪个让用户按 README 装上。
- 运行 `curl -fsSL https://raw.githubusercontent.com/kachofugetsu09/akashic-agent/main/scripts/install-akashic.sh | sh -s -- --yes`。sudo 密码让用户自己输入。
  - 退出码 0、最后一行 JSON 里 `"status": "activated"` 表示已就绪；失败时终端最后一行写明原因，修好后重跑同一条命令即可。
  - 把打印的登录链接交给用户。链接 2 分钟内有效、只能用一次，过期了用 `~/.local/bin/akashic-release login` 再拿。
- 换端口：命令里 `sh` 前加 `AKASHIC_PORT=2237`。
- 不要替用户填写 API Key 或密码，这两步留给用户在网页上完成。

## 文档

| 主题 | 文档 |
| --- | --- |
| 使用手册（更新、备份、远程访问、登录） | [使用手册](./docs/user-guide.md) |
| 官方插件仓库（extra） | [akashic-plugins](https://github.com/kachofugetsu09/akashic-plugins) |
| 插件开发与安装 | [插件能力手册](./docs/design/plugin-v3-capabilities.md)、[`develop-akashic-plugin`](https://github.com/kachofugetsu09/akashic-plugins/blob/main/plugins/skills/bundled/develop-akashic-plugin/SKILL.md)、[`plugin-system`](https://github.com/kachofugetsu09/akashic-plugins/blob/main/plugins/plugin_update/skills/plugin-system/SKILL.md) |
| 手机接入 | [Android Shell](https://github.com/kachofugetsu09/akashic-android-shell) |
| Python 客户端与协议 | [Python SDK](./sdk/python/README.md)、[协议 schema](./schema/app-server-v2.json) |
| 开发与部署 | [启动与部署说明](./docs/design/product-startup.md)、[部署操作手册](./docs/design/operator-deployment.md) |
| 项目需求与开发流程 | [工作手册索引](./docs/INDEX.md) |
