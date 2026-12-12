# 0171 · 完整版 Web 宿主主题扩展点：Core 只留默认纸感，额外配色迁往外置插件

- 状态：accepted / implemented for review
- 日期：2026-12-06
- 关联：[0142](0142-theme-families-and-palette-rules.md)、[0144](0144-paper-uses-the-corrected-palette.md)、[0167](0167-plugins-ship-from-extra.md)、[0170](0170-basic-shell-and-overlays.md)

## 背景

0142 和 0144 在 `packages/akashic-theme/src/theme-catalog.json` 内置了六套配色，但主题目录在 Vite 构建期静态打包进 Core 前端产物，导致新增或调整一套配色必须修改 Core 并重新部署重启。这与 0167 / 0170「Core 只留最小基底、外观与扩展走官方插件源热更新」的分层冲突。

## 决定

1. **Core 只保留默认「纸感」配色（`paper`：`light` / `dark`），并校准为 Paper & Ink 色系。** 亮色采用灰米纸面（`#ede9e3`）配深青墨强调（`#2a393c`），暗色采用深石板青墨（`#1e2729`）配暖白强调（`#d6d4cb`），`/basic` 毛坯页同步采用同一套默认明暗色值；其余五套配色（赭墨、苔绿、石灰、雾蓝·铜、暮色·低对比）及原暖纸感整体迁出 Core，交由官方插件仓库（`akashic-plugins`）的外部插件提供。
2. **在 Web Host 新增主题扩展点 `ctx.themes.register(family)`。**
   - `WebHostContextV1` 新增 `themes.register(family: ThemeFamilyRegistration): WebUiDisposer`，并把 `hostProtocolVersion` 升至 `3`，保证旧标签页热更新时自动刷新到支持 `ctx.themes` 的宿主外壳。
   - `@akashic/web-ui-v1` 新增 `useThemeFamilies()`；`shell_ui` 的「设置 → 外观」改用该 hook 订阅配色列表变化，热安装或卸载主题插件时菜单立即同步。
   - 外部注册必须提供完整的亮暗成对 `material` 角色与合法十六进制颜色；`domain` 和 `chart` 可选并按同明暗默认色补齐。禁止覆盖内置 `paper` / `light` / `dark` 或在同目录内重复注册，非法注册只隔离该插件本身。
3. **按目录会话隔离与原子提交。** `BrowserCatalogSession` 在独立实例内收集 `ctx.themes.register` 注册项，仅在目录真正切换生效时通过 `setExternalThemeFamilies` 原子更新运行时 CSS 与状态；预热失败或被导航守卫拦下的候选目录不会污染当前页面，换代时 `close({ keepThemes: true })` 衔接新目录，避免闪烁。
4. **外置主题首屏防闪烁。** 选中外置配色时将当前偏好的首屏双色（含 `system-<配色>` 的亮暗对）缓存至 `localStorage`（`akashic_theme_splash`），`vite-splash-plugin` 内联脚本严格校验十六进制后在首帧直接着色；待目录就绪后移除内联覆写，若外置插件已卸载则清理陈旧缓存并按原明暗极性平滑回落默认纸感。

## 2026-12-12 修订 · 配色覆盖与热切换

宿主协议 v4 在完整配色之外接受 `ctx.themes.override({themeId, priority, material, domain, chart})`。
颜色组可省略，至少提供一个合法角色。相同主题、相同优先级的冲突项全部停用，列出贡献方。
只提供配色的插件在入口同名 JSON 声明 `{"kind":"theme"}`，只能同步登记配色。
安装、卸载、损坏包隔离均保留现有页面和输入焦点，提交后使用新目录身份写入。
普通模块仍可提供配色，其余页面生命周期不变。

## 代价与验收

- 只装 Core、未装外置配色包的用户在「设置 → 外观」中仅看到默认「纸感」（亮 / 暗 / 跟随系统）；曾选中迁出配色的用户会先按原明暗极性回落纸感，安装外置配色插件后无需重新选择即自动恢复原偏好。
- 验收需在真实 Chromium 中覆盖：仅 Core 默认态、外置主题插件加载与切换、带延迟 bootstrap 的刷新首屏零闪烁、卸载回落与重装恢复、以及非法主题插件的故障隔离。
