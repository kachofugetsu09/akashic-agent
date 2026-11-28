# Product startup

Status: implementation; local acceptance is recorded in the pull request.

`./start` owns product preparation. It reports terminal progress, builds one committed distribution, installs its default profile through the formal installer, and starts that distribution's Supervisor. Core does not discover or install business plugins.

```text
┌───────────────────────────────────────┐
│ Terminal: product preparation         │
│ dependencies → distribution → install │
└──────────────────┬────────────────────┘
                   │ start Supervisor, wait for readiness
┌──────────────────▼────────────────────┐
│ Supervisor owns port 2236              │
│ Web shell + plugin gateway ready       │
└──────────────────┬────────────────────┘
                   │ print URL and open browser
┌──────────────────▼────────────────────┐
│ existing onboarding → Chat             │
└───────────────────────────────────────┘
```

Preparation status is process-local terminal output. The launcher waits for `chatReady` and a successful Web bootstrap before opening the browser. `--no-browser` keeps URL output for headless machines and Agents. Failures return a nonzero exit code with the log path; fix the cause and run the same command again. Ctrl+C or SIGTERM stops the child process group before releasing the state lock. The launcher remains attached while Supervisor runs.

## State and versions

- `--state` contains config.toml, workspace, plugin-home, startup.json and per-launch logs.
- `startup.json` identifies the launcher-owned first installation and its software commit. It does not hold plugin choices or business progress. It remains the historical first-install marker, not the currently deployed revision; the current distribution/runtime identity is authoritative. A new distribution composes its built-in code before startup; required Core/built-in Yoyo migrations finish before selection publication and runtime startup; external migrations are excluded.
- `workspace/runtime/distribution-install.json` remains the formal install receipt. Later starts retain this receipt unchanged as legacy source evidence, compose current distribution sources with selected external inputs, and preserve disabled or uninstalled choices. See [0082](../decisions/0082-distribution-owned-plugin-composition.md).
- A nonempty installation without the launch marker is not adopted automatically. Use its original entry or a separate empty state directory.
- Native build cache is scoped to the checkout and committed revision. Failed staging directories and logs remain for inspection; completed environments are not moved because virtual environments contain absolute paths.
- Source builds reject tracked local edits. They do not silently build an older HEAD while claiming to run those edits.

面向用户的安装只有一条路：`scripts/install-akashic.sh` → `scripts/akashic_release`，与维护者的生产部署同一个发布器、同一个镜像和 Host Bridge 形态（见 [operator deployment](operator-deployment.md)）。镜像由 `.github/workflows/release-image.yml` 为 main 的每个提交构建并推到 `ghcr.io/<owner>/akashic-core:<commit>`；安装器按提交拉取并核对镜像内 `runtime-info.json` 的 commit 与 tree，拉不到时在本机构建。首次推送 GHCR 包后，包 owner 需要在 package settings 里把它设为 Public，否则普通用户只能走本机构建。

已知限制（评审后保留）：

- 自部署的 sudoers 放行把 `/tmp/akashic-units-*/` 下的单元文件装进 `/etc/systemd/system`，内容不受限，所以服务用户实际能以 root 执行任意单元。规则与维护者生产机一致；安装要求的 docker 组本身已等价 root，这条规则没有扩大实际权限。
- 预构建镜像只核对镜像内 `runtime-info.json` 自报的 commit 与 tree，不验证构建证明。能替换 ghcr 镜像的人同样能改源码仓库；需要更强保证时设 `AKASHIC_IMAGE_REPOSITORY=` 只在本机构建。

不再提供"工具只在容器里执行"的独立 Compose 镜像。`AKASHIC_EXECUTION_MODE=local` 仍保留给源码开发、CI 和基准环境。

## Development entry

For direct checkout development, prepare Python and Node dependencies, build the Web assets, and explicitly install the desired plugin distribution once. The product launcher is not a watcher for dirty business-plugin source.

```bash
uv venv
uv pip install -r requirements.txt -e sdk/python
npm ci
npm run build
uv run python main.py init
# Build and install a committed distribution into the chosen workspace/plugin home.
uv run python main.py
```

The full build/install API is `scripts/build_plugin_distribution.py --help` and `scripts/install_plugin_distribution.py --help`. Use explicit config, workspace and plugins-home paths for development isolation. Product starts and [operator deployment](operator-deployment.md) use the same distribution composition policy. Migration approval, backup and actual runtime readiness remain separate from the complete selection commit.

## Acceptance

Use isolated HOME, state, plugin home, cache, browser profile and Compose project. Verify the distribution commit, default profile, formal install receipt, selected runtime and actual Web bootstrap modules. Exercise cold start, warm start, failed preparation and rerun, port collision, stop/restart, and persistence. An HTTP 200 or a running container alone does not prove that the plugins loaded. Without model credentials, the browser must show onboarding and allow opening conversation and settings. Runtime UID must be nonzero; Core, dependencies and distribution sources must not be runtime-writable. Retained-volume recreation must preserve configuration, the install receipt and plugin selection.
