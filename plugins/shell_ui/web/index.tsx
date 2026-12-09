import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type KeyboardEvent } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { akashicBrandIcon, markup } from "@akashic/plugin-kit/brand";
import { PluginInventory, inventoryResource, type InventoryResource } from "./plugin-inventory";
import { PluginSources } from "./plugin-sources";
import { SystemVersion } from "./system-version";
import { registerAppearance } from "./appearance";
import { FIRST_INSTALL_ROUTE, mountFirstInstall } from "./first-install";
import { holdWhileInstalling } from "./install-hold";
import { playSpaceCubeTransition } from "./space-transition";
import type {
  WebEntry,
  WebHostContextV1,
  WebMountView,
  WebUiDisposer,
} from "@akashic/web-ui-v1";
import type {
  RenderSettingsRoute,
  ShellRailAction,
  ShellSettingsPlugin,
  ShellSettingsSection,
  ShellSpaceItem,
  ShellSpacesControl,
  ShellSpacesSnapshot,
  ShellSpaceStatus,
  ShellSpaceTransitionGeometry,
} from "@akashic/shell-ui-v1";

type ShellPage = WebEntry & {
  label: string;
  route: string;
  iconSvg: string;
  presentation?: "band" | "space";
  subscribeStatus?: (listener: (status: ShellSpaceStatus) => void) => WebUiDisposer;
};

// The dock and transition can render the same icon at once. Use the brand's
// alpha channel directly rather than a document-wide SVG fragment ID.
const CHAT_SPACE_ICON = `<svg viewBox="0 0 96 96" aria-hidden="true"><rect width="96" height="96" fill="currentColor" style='mask: url("${akashicBrandIcon}") center / contain no-repeat; mask-mode: alpha'/></svg>`;

const PAGES_MOUNT = "shell.pages.v1";
const RAIL_ACTIONS_MOUNT = "shell.rail-actions.v1";
const SETTINGS_MOUNT = "shell.settings.v1";
const SETTINGS_PLUGINS_MOUNT = "shell.settings-plugins.v1";

/** “插件”是设置工作区的内置分节：条目来自 settings-plugins 目录，导航位置固定在模型（30）之后。 */
const SETTINGS_PLUGINS_ORDER = 40;
const SETTINGS_PLUGINS_LABEL = "插件";
const SETTINGS_PLUGINS_ROUTE = "plugins";
const SETTINGS_RAIL_ACTION = "shell.settings";
/** “版本与更新”展示当前运行提交、上次更新时间与最近部署记录，位置在新手引导（90）之前。 */
const SETTINGS_VERSION_ORDER = 80;
const SETTINGS_VERSION_LABEL = "版本与更新";
const SETTINGS_VERSION_ROUTE = "version";
const SETTINGS_VERSION_ICON = '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>';
const CHEVRON_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>';
const BACK_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg>';
const CLOSE_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>';
/** 窄屏时设置是两级页面：先选分节，再进分节内容；与 Shell 顶栏的窄屏断点一致。 */
const SETTINGS_NARROW = "(max-width: 760px)";
const SETTINGS_PLUGINS_ICON = '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19.439 7.85c-.049.322.059.648.289.878l1.568 1.568c.47.47.706 1.087.706 1.704s-.235 1.233-.706 1.704l-1.611 1.611a.98.98 0 0 1-.837.276c-.47-.07-.802-.48-.968-.925a2.501 2.501 0 1 0-3.214 3.214c.446.166.855.497.925.968a.979.979 0 0 1-.276.837l-1.61 1.61a2.404 2.404 0 0 1-1.705.707 2.402 2.402 0 0 1-1.704-.706l-1.568-1.568a1.026 1.026 0 0 0-.877-.29c-.493.074-.84.504-1.02.968a2.5 2.5 0 1 1-3.237-3.237c.464-.18.894-.527.967-1.02a1.026 1.026 0 0 0-.289-.877l-1.568-1.568A2.402 2.402 0 0 1 1.998 12c0-.617.236-1.234.706-1.704L4.23 8.77c.24-.24.581-.353.917-.303.515.077.877.528 1.073 1.01a2.5 2.5 0 1 0 3.259-3.259c-.482-.196-.933-.558-1.01-1.073-.05-.336.062-.676.303-.917l1.525-1.525A2.402 2.402 0 0 1 12 1.998c.617 0 1.234.236 1.704.706l1.568 1.568c.23.23.556.338.877.29.493-.074.84-.504 1.02-.968a2.5 2.5 0 1 1 3.237 3.237c-.464.18-.894.527-.967 1.02Z"/></svg>';

const SETTINGS_ICON = '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/></svg>';

/** 设置工作区的当前位置：顶层分节、插件列表（memberId 为 null）、插件详情页，或系统版本与更新页。 */
type SettingsTarget =
  | { kind: "section"; id: string }
  | { kind: "plugins"; memberId: string | null }
  | { kind: "version" };

type SettingsNavItem =
  | { kind: "section"; entry: ShellSettingsSection }
  | { kind: "plugins" }
  | { kind: "version" };

/** 插件列表里的一张卡片：单个成员，或 ≥2 个成员声明同一 family 合成的组合卡。 */
type PluginCard = { id: string; label: string; description: string; entries: ShellSettingsPlugin[] };

/** 插件配置区成员折叠成卡片：≥2 个成员的 family 合成一张组合卡，标签取自成员自带的 familyLabel。 */
function buildPluginCards(entries: ShellSettingsPlugin[]): PluginCard[] {
  const familyCount = new Map<string, number>();
  for (const entry of entries) {
    if (entry.family) familyCount.set(entry.family, (familyCount.get(entry.family) ?? 0) + 1);
  }
  const cards: PluginCard[] = [];
  const familyAt = new Map<string, number>();
  for (const entry of entries) {
    if (entry.family && (familyCount.get(entry.family) ?? 0) > 1) {
      const at = familyAt.get(entry.family);
      if (at === undefined) {
        familyAt.set(entry.family, cards.length);
        cards.push({ id: `family:${entry.family}`, label: entry.familyLabel ?? entry.family, description: entry.description ?? "", entries: [entry] });
      } else {
        cards[at].entries.push(entry);
      }
    } else {
      cards.push({ id: entry.id, label: entry.label, description: entry.description ?? "", entries: [entry] });
    }
  }
  return cards;
}

function settingsTargetForRoute(
  sections: readonly ShellSettingsSection[],
  plugins: readonly ShellSettingsPlugin[],
  route: string,
): SettingsTarget | undefined {
  const section = sections.find((entry) => entry.route === route);
  if (section) return { kind: "section", id: section.id };
  const member = plugins.find((entry) => entry.route === route);
  if (member) return { kind: "plugins", memberId: member.id };
  if (route === SETTINGS_PLUGINS_ROUTE) return { kind: "plugins", memberId: null };
  if (route === SETTINGS_VERSION_ROUTE) return { kind: "version" };
  // 带子路径的深链（#plugin-settings/<插件 ID>）落到所属的插件配置分节。
  const slash = route.indexOf("/");
  return slash > 0 ? settingsTargetForRoute(sections, plugins, route.slice(0, slash)) : undefined;
}

/** 对话框留在 Shell 组件内；底栏动作与快捷键经这个模块级入口打开它。 */
const settingsLauncher = { open: () => {} };

/** Register the ordinary Shell plugin as the only owner of the outer frame. */
export function activate(ctx: WebHostContextV1): WebUiDisposer {
  const inventory = inventoryResource(ctx);
  const disposers = [
    holdWhileInstalling(ctx.http, ctx.navigation),
    ctx.ui.inject("web.root.v1", (mount) => mount.register({
      id: "shell",
      children: [
        { id: PAGES_MOUNT, cardinality: "list" },
        { id: RAIL_ACTIONS_MOUNT, cardinality: "list" },
        { id: SETTINGS_MOUNT, cardinality: "list" },
        { id: SETTINGS_PLUGINS_MOUNT, cardinality: "list" },
      ],
      render(host, view) {
        const root = createRoot(host);
        root.render(<Shell
          pages={view.child(PAGES_MOUNT)}
          railActions={view.child(RAIL_ACTIONS_MOUNT)}
          settings={view.child(SETTINGS_MOUNT)}
          settingsPlugins={view.child(SETTINGS_PLUGINS_MOUNT)}
          http={ctx.http}
          navigation={ctx.navigation}
          branding={ctx.branding}
          inventory={inventory}
        />);
        return () => root.unmount();
      },
    })),
    ctx.ui.inject(RAIL_ACTIONS_MOUNT, (mount) => mount.register({
      id: SETTINGS_RAIL_ACTION,
      order: 100,
      label: "功能设置",
      iconSvg: SETTINGS_ICON,
      onActivate: () => settingsLauncher.open(),
    })),
    registerAppearance(ctx),
  ];
  return () => {
    for (const dispose of disposers.reverse()) dispose();
  };
}

function Shell({ pages, railActions, settings, settingsPlugins, http, navigation, branding, inventory }: {
  pages: WebMountView;
  railActions: WebMountView;
  settings: WebMountView;
  settingsPlugins: WebMountView;
  http: WebHostContextV1["http"];
  navigation: WebHostContextV1["navigation"];
  branding?: WebHostContextV1["branding"];
  inventory: InventoryResource;
}): React.ReactElement {
  // 旧版宿主在 Core 升级后原地激活新版模块时可能缺少 ctx.branding，做兜底防止整页崩溃。
  const subscribeBranding = useCallback(
    (listener: () => void) => branding?.subscribe ? branding.subscribe(listener) : () => undefined,
    [branding],
  );
  const assistantName = useSyncExternalStore(subscribeBranding, () => branding?.assistantName ?? "Akashic");
  const bandEntries = useMemo(() => checkPages(pages.entries), [pages.entries]);
  const railActionEntries = useMemo(() => checkRailActions(railActions.entries), [railActions.entries]);
  const sectionEntries = useMemo(() => checkSettingsSections(settings.entries), [settings.entries]);
  const pluginEntries = useMemo(() => checkSettingsPlugins(settingsPlugins.entries), [settingsPlugins.entries]);
  // 三个目录共用同一个 hash 路由命名空间，跨目录撞 route 是合同错误。
  // oxlint-disable-next-line react/void-use-memo
  useMemo(() => {
    const routes = [...bandEntries, ...sectionEntries, ...pluginEntries]
      .map((entry) => entry.route)
      .concat(SETTINGS_PLUGINS_ROUTE, SETTINGS_VERSION_ROUTE);
    if (new Set(routes).size !== routes.length) throw new Error("Shell 页面与设置分节的 route 不能重复");
    return routes.length;
  }, [bandEntries, sectionEntries, pluginEntries]);

  // 左栏导航是顶层分节按 order 排列；插件与版本与更新分节常驻。
  const settingsNav = useMemo(() => {
    const items: { order: number; item: SettingsNavItem }[] = sectionEntries.map((entry) => ({
      order: typeof entry.order === "number" ? entry.order : 0,
      item: { kind: "section", entry },
    }));
    items.push({ order: SETTINGS_PLUGINS_ORDER, item: { kind: "plugins" } });
    items.push({ order: SETTINGS_VERSION_ORDER, item: { kind: "version" } });
    return items.sort((left, right) => left.order - right.order).map(({ item }) => item);
  }, [sectionEntries]);
  const pluginCards = useMemo(() => buildPluginCards(pluginEntries), [pluginEntries]);

  const defaultPage = bandEntries.find((entry) => entry.route === "") ?? bandEntries[0];
  const requestedRoute = window.location.hash.slice(1);
  const requestedTarget = settingsTargetForRoute(sectionEntries, pluginEntries, requestedRoute);
  const [withdrawn, setWithdrawn] = useState(() =>
    !!requestedRoute && !bandEntries.some((entry) => entry.route === requestedRoute) && !requestedTarget);
  const [settingsOpen, setSettingsOpen] = useState(!!requestedTarget);
  const [settingsTarget, setSettingsTarget] = useState<SettingsTarget | undefined>(requestedTarget);
  const [activeId, setActiveId] = useState(() => (requestedTarget ? defaultPage : pageFromLocation(bandEntries, defaultPage))?.id ?? "");
  const pageHosts = useRef(new Map<string, HTMLElement>());
  const viewStackRef = useRef<HTMLDivElement>(null);
  const spaceStatusesRef = useRef(new Map<string, ShellSpaceStatus>());
  const spaceListenersRef = useRef(new Set<() => void>());
  const spacesSnapshotRef = useRef<ShellSpacesSnapshot>({ activeId: "", items: [] });
  const pendingCubeRef = useRef<{ fromId: string; toId: string; geometry?: ShellSpaceTransitionGeometry } | null>(null);
  const prevActiveIdRef = useRef(activeId);
  const settingsDialog = useRef<HTMLDialogElement>(null);
  const settingsContent = useRef<HTMLDivElement>(null);
  const settingsTabsRef = useRef<HTMLDivElement>(null);
  const bandTrack = useRef<HTMLDivElement>(null);
  const focusAfterNavigation = useRef(false);

  // 激活指示器：量当前按钮的内容区（扣除 12px padding），写入 track 的 CSS 变量滑动过去。
  useLayoutEffect(() => {
    const track = bandTrack.current;
    if (!track) return;
    const nav = track.parentElement;
    let lastNavWidth = nav?.clientWidth ?? 0;
    const ensureActiveVisible = (smooth: boolean) => {
      const current = track.querySelector<HTMLElement>('[aria-current="page"]');
      if (!current || !nav || nav.scrollWidth <= nav.clientWidth) return;
      const left = current.offsetLeft;
      const right = left + current.offsetWidth;
      const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const behavior: ScrollBehavior = smooth && !reduced ? "smooth" : "auto";
      if (left < nav.scrollLeft) {
        nav.scrollTo({ left: Math.max(0, left - 12), behavior });
      } else if (right > nav.scrollLeft + nav.clientWidth) {
        nav.scrollTo({ left: right - nav.clientWidth + 12, behavior });
      }
    };
    const measure = () => {
      const current = track.querySelector<HTMLElement>('[aria-current="page"]');
      if (current) {
        track.style.setProperty("--band-indicator-x", `${current.offsetLeft + 12}px`);
        track.style.setProperty("--band-indicator-scale", String(Math.max(0, current.offsetWidth - 24) / 100));
      } else {
        track.style.setProperty("--band-indicator-scale", "0");
      }
      if (nav && nav.clientWidth !== lastNavWidth) {
        lastNavWidth = nav.clientWidth;
        ensureActiveVisible(false);
      }
      requestAnimationFrame(() => { track.dataset.ready = "true"; });
    };
    measure();
    ensureActiveVisible(true);
    const observer = new ResizeObserver(measure);
    if (nav) observer.observe(nav);
    observer.observe(track);
    track.querySelectorAll<HTMLElement>("[data-band-item]").forEach((item) => observer.observe(item));
    return () => observer.disconnect();
  }, [activeId, bandEntries]);

  // 已卸载插件的分节不留在当前位置：落回导航第一项。
  const firstTarget = useMemo<SettingsTarget | undefined>(() => {
    const first = settingsNav[0];
    if (!first) return undefined;
    if (first.kind === "section") return { kind: "section", id: first.entry.id };
    if (first.kind === "version") return { kind: "version" };
    return { kind: "plugins", memberId: null };
  }, [settingsNav]);
  const currentTarget = useMemo<SettingsTarget | undefined>(() => {
    if (settingsTarget?.kind === "section" && sectionEntries.some((entry) => entry.id === settingsTarget.id)) return settingsTarget;
    if (settingsTarget?.kind === "version") return settingsTarget;
    if (settingsTarget?.kind === "plugins"
      && (settingsTarget.memberId === null || pluginEntries.some((entry) => entry.id === settingsTarget.memberId))) return settingsTarget;
    return firstTarget;
  }, [settingsTarget, sectionEntries, pluginEntries, firstTarget]);

  const activeCard = currentTarget?.kind === "plugins" && currentTarget.memberId !== null
    ? pluginCards.find((card) => card.entries.some((entry) => entry.id === currentTarget.memberId))
    : undefined;
  // 详情页渲染卡片的全部成员；插件列表本身不挂载成员表单。
  const settingsMembers = useMemo(() => activeCard?.entries ?? [], [activeCard]);
  // 窄屏两级页面：nav 是分节列表，content 是分节内容；宽屏两栏同时可见，这个状态不起作用。
  const [settingsPane, setSettingsPane] = useState<"nav" | "content">("content");
  // 插件分节的两个 tab：插件列表管理启停，插件配置是成员自己的设置表单。
  const [pluginsTab, setPluginsTab] = useState<"list" | "config" | "sources">("list");
  // 插件分节 tab 的滑动底线：测量当前选中 tab 的位置与宽度，与顶栏指示器保持同一连续过渡体验。
  useLayoutEffect(() => {
    const bar = settingsTabsRef.current;
    if (!bar) return;
    let frame = 0;
    // 对话框未 show 或已关闭时量到 0：不写位置并撤掉 ready，下次可量时直接就位，不从 0 拉伸。
    const measure = () => {
      const current = bar.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]');
      cancelAnimationFrame(frame);
      if (!current || current.offsetWidth === 0) {
        delete bar.dataset.ready;
        return;
      }
      bar.style.setProperty("--shell-tabs-x", `${current.offsetLeft}px`);
      bar.style.setProperty("--shell-tabs-scale", String(current.offsetWidth / 100));
      if (!bar.dataset.ready) frame = requestAnimationFrame(() => { bar.dataset.ready = "true"; });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(bar);
    bar.querySelectorAll<HTMLElement>('[role="tab"]').forEach((tab) => observer.observe(tab));
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [pluginsTab, settingsOpen, currentTarget]);
  // 插件列表是只读页：首次进入后保活，离开只隐藏，再进不重建也保留搜索与展开状态。
  const inventoryVisible = settingsOpen && currentTarget?.kind === "plugins" && currentTarget.memberId === null && pluginsTab === "list";
  const inventoryKept = useRef(false);
  if (inventoryVisible) inventoryKept.current = true;
  const versionVisible = settingsOpen && currentTarget?.kind === "version";
  const versionKept = useRef(false);
  if (versionVisible) versionKept.current = true;

  const openPage = useCallback((entry: ShellPage, geometry?: ShellSpaceTransitionGeometry): void => {
    if (entry.id === activeId) { setWithdrawn(false); setSettingsOpen(false); return; }
    const go = () => {
      if (geometry || entry.presentation === "space") {
        pendingCubeRef.current = { fromId: activeId, toId: entry.id, geometry };
      } else {
        pendingCubeRef.current = null;
      }
      focusAfterNavigation.current = true;
      setActiveId(entry.id); setWithdrawn(false); setSettingsOpen(false);
      const base = `${window.location.pathname}${window.location.search}`;
      window.history.replaceState(null, "", entry.route ? `${base}#${entry.route}` : base);
    };
    navigation.request("page", go);
  }, [activeId, navigation]);

  // 参与顶部 3×5 + 1×1 空间切换的页面：默认主页面（defaultPage）以及显式声明 presentation="space" 的扩展页。
  const spaceEntries = useMemo(() => {
    const hasSpaceExt = bandEntries.some((entry) => entry.presentation === "space");
    if (!hasSpaceExt) return [] as ShellPage[];
    const defaultId = defaultPage?.id;
    return bandEntries.filter((entry) => entry.presentation === "space" || (defaultId !== undefined && entry.id === defaultId));
  }, [bandEntries, defaultPage]);

  const buildSpacesSnapshot = useCallback((currentId: string): ShellSpacesSnapshot => ({
    activeId: currentId,
    items: spaceEntries.map((entry): ShellSpaceItem => {
      const status = spaceStatusesRef.current.get(entry.id);
      return {
        id: entry.id,
        label: entry.id === "conversation" ? assistantName : entry.label,
        route: entry.route,
        iconSvg: entry.id === "conversation" ? CHAT_SPACE_ICON : entry.iconSvg,
        ...(status?.alert ? { alert: true } : {}),
        ...(status?.live ? { live: true } : {}),
        ...(status?.summary ? { summary: status.summary } : {}),
      };
    }),
  }), [spaceEntries, assistantName]);

  const emitSpaces = useCallback((nextId: string) => {
    spacesSnapshotRef.current = buildSpacesSnapshot(nextId);
    for (const listener of spaceListenersRef.current) listener();
  }, [buildSpacesSnapshot]);

  const openPageRef = useRef(openPage);
  openPageRef.current = openPage;
  const spaceEntriesRef = useRef(spaceEntries);
  spaceEntriesRef.current = spaceEntries;

  // 稳定空间控制句柄：引用永不变化，防止页面切面时因 props 变化而卸载重建。
  const spacesControl = useMemo<ShellSpacesControl>(() => ({
    snapshot: () => spacesSnapshotRef.current,
    subscribe(listener) {
      spaceListenersRef.current.add(listener);
      return () => { spaceListenersRef.current.delete(listener); };
    },
    activate(id, geometry) {
      const target = spaceEntriesRef.current.find((entry) => entry.id === id);
      if (target) openPageRef.current(target, geometry);
    },
  }), []);

  useLayoutEffect(() => {
    emitSpaces(activeId);
  }, [activeId, emitSpaces]);

  useEffect(() => {
    const validIds = new Set(spaceEntries.filter((entry) => entry.subscribeStatus).map((entry) => entry.id));
    let pruned = false;
    for (const id of [...spaceStatusesRef.current.keys()]) {
      if (!validIds.has(id)) {
        spaceStatusesRef.current.delete(id);
        pruned = true;
      }
    }
    if (pruned) emitSpaces(prevActiveIdRef.current);
    const disposers: WebUiDisposer[] = [];
    for (const entry of spaceEntries) {
      if (!entry.subscribeStatus) continue;
      disposers.push(entry.subscribeStatus((status) => {
        spaceStatusesRef.current.set(entry.id, status ?? {});
        emitSpaces(prevActiveIdRef.current);
      }));
    }
    return () => {
      for (const dispose of disposers.reverse()) dispose();
    };
  }, [spaceEntries, emitSpaces]);

  // 设置页不再整页切换:功能设置是对话框内的双栏工作区,左栏分节导航,右栏就地渲染。
  // 打开、换节、关闭都先经 宿主导航守卫(ctx.navigation),当前分节里未保存的表单可以拦截并走自己的确认。
  const bandRoute = useCallback(() => {
    const entry = bandEntries.find((item) => item.id === activeId) ?? defaultPage;
    const base = `${window.location.pathname}${window.location.search}`;
    return entry?.route ? `${base}#${entry.route}` : base;
  }, [bandEntries, activeId, defaultPage]);

  const openSettings = useCallback((target?: SettingsTarget): void => {
    const next = target ?? currentTarget;
    if (!next) return;
    const route = next.kind === "section"
      ? sectionEntries.find((entry) => entry.id === next.id)?.route
      : next.kind === "version"
        ? SETTINGS_VERSION_ROUTE
        : next.memberId === null ? SETTINGS_PLUGINS_ROUTE : pluginEntries.find((entry) => entry.id === next.memberId)?.route;
    const go = () => {
      setSettingsTarget(next);
      // 窄屏从入口打开先给分节列表；点了具体分节或深链接时直接进内容。
      setSettingsPane(!target && !settingsOpen && window.matchMedia(SETTINGS_NARROW).matches ? "nav" : "content");
      setSettingsOpen(true);
      const base = `${window.location.pathname}${window.location.search}`;
      window.history.replaceState(null, "", route ? `${base}#${route}` : base);
    };
    navigation.request("page", go);
  }, [currentTarget, sectionEntries, pluginEntries, settingsOpen, navigation]);

  const closeSettings = useCallback((): void => {
    const go = () => {
      setSettingsOpen(false);
      window.history.replaceState(null, "", bandRoute());
    };
    navigation.request("page", go);
  }, [bandRoute, navigation]);

  // 分节拿到的 close 保持同一身份，Shell 路由变化不应重挂载正在编辑的分节。
  const closeSettingsRef = useRef(closeSettings);
  const settingsReturnFocus = useRef<HTMLElement | null>(null);
  closeSettingsRef.current = closeSettings;

  useLayoutEffect(() => {
    if (withdrawn) {
      const entry = bandEntries.find(item => item.id === activeId);
      const base = `${window.location.pathname}${window.location.search}`;
      window.history.replaceState(window.history.state, "", entry?.route ? `${base}#${entry.route}` : base);
    }
  }, []);

  useLayoutEffect(() => {
    if (!focusAfterNavigation.current) return;
    focusAfterNavigation.current = false;
    // 页面可见性已提交；弹窗不能在旧页面上猜测导航后的焦点。
    document.querySelector<HTMLButtonElement>('.product-band__track button[aria-current="page"]')?.focus();
  }, [activeId]);

  // 底栏动作入口与 Ctrl/Cmd+, 都打开同一个设置工作区；触发按钮在页面 iframe 内，
  // 宿主不直接管理它的焦点，对话框关闭后焦点回到触发侧是页面自己的职责。
  useEffect(() => {
    settingsLauncher.open = () => openSettings();
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key === ",") {
        event.preventDefault();
        if (settingsOpen) closeSettings();
        else openSettings();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      settingsLauncher.open = () => {};
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [settingsOpen, openSettings, closeSettings]);

  // React 状态拥有开关。面板用非模态 show() 加自管遮罩：showModal 把整页置为 inert，开关各触发一次
  // 全文档样式重算（侧栏加正文约 2000 节点时约 40ms，随页面规模增长）；Esc 与 Tab 在文档层接管。
  useEffect(() => {
    const dialog = settingsDialog.current;
    if (!dialog) return;
    // 打开后焦点落在面板本身而非首个导航项：Tab 仍从导航开始，但不在打开瞬间画出焦点环。
    if (settingsOpen && !dialog.open) {
      settingsReturnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      dialog.show();
      dialog.focus();
    } else if (!settingsOpen && dialog.open) {
      // 非模态 close 只在焦点仍在面板内时归还；焦点已掉到 body 时按原生模态的习惯回到触发处。
      const lost = document.activeElement === document.body || dialog.contains(document.activeElement);
      dialog.close();
      if (lost) settingsReturnFocus.current?.focus();
      settingsReturnFocus.current = null;
      // 设置面板盖在页面上，关上时页面并没有离开视口：通知页面重新显示了，好重读在设置里改过的数据。
      navigation.reveal();
    }
    if (!settingsOpen) return;
    // 焦点可能因内容重渲染落回 body：和原生模态一样在文档层收按键，不要求焦点在面板里。
    const onKeyDown = (event: globalThis.KeyboardEvent) => onSettingsKeyDown(event, dialog, () => closeSettingsRef.current());
    // 背后应用里被程序聚焦（如输入框的打字监听）时拉回面板；挂在 body 上的图层与原生模态不归这里管。
    const background = dialog.parentElement;
    const onFocusIn = (event: FocusEvent) => {
      const target = event.target;
      if (!(target instanceof Element) || !background?.contains(target) || dialog.contains(target) || target.closest("dialog:modal")) return;
      dialog.focus({ preventScroll: true });
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("focusin", onFocusIn);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("focusin", onFocusIn);
    };
  }, [settingsOpen, navigation]);

  // 设置工作区内的跨目录渲染：初始配置按 route 内嵌任意分节的表单，不关心它属于哪个目录。
  // route 可带「/后缀」：后缀作为 subroute 交给分节自己解释，比如声明式设置卡只渲染某个插件的表单。
  const renderSettingsRoute = useCallback<RenderSettingsRoute>((route, host, props) => {
    // 外框自己的表单嵌在别人的图层里（引导对话框）时没有外框样式：借外框自己注册的底栏条目把样式表绑到宿主元素上。
    if (route === FIRST_INSTALL_ROUTE) {
      const releaseStyle = railActions.style(SETTINGS_RAIL_ACTION, host);
      const dispose = mountFirstInstall(http, host, props);
      return () => { dispose(); releaseStyle(); };
    }
    const section = settings.entries.find((entry) => entry.route === route);
    if (section) return settings.render(section.id, host, props);
    const member = settingsPlugins.entries.find((entry) => entry.route === route);
    if (member) return settingsPlugins.render(member.id, host, props);
    const slash = route.indexOf("/");
    if (slash <= 0) return null;
    const base = settingsPlugins.entries.find((entry) => entry.route === route.slice(0, slash));
    return base ? settingsPlugins.render(base.id, host, { ...(props as object | undefined), subroute: route.slice(slash + 1) }) : null;
  }, [settings, settingsPlugins, railActions, http]);

  // 分节内容就地渲染进对话框；关闭或换节即销毁，同一分节不会同时挂载在两处。
  // 顶层分节由 settings 目录渲染；插件配置区把当前 tab 的成员挂进同一滚动页，
  // 成员间切换不重挂载，各自草稿与守卫独立。dispose 延迟到 microtask：layout cleanup
  // 阶段 React 无法同步 flush 子 root 的卸载提交，同步 dispose 会与渲染器竞争而崩。
  useLayoutEffect(() => {
    if (!settingsOpen || !currentTarget) return;
    const container = settingsContent.current;
    if (!container) return;
    if (currentTarget.kind === "section") {
      const host = document.createElement("div");
      host.className = "shell-settings-entry";
      container.replaceChildren(host);
      const dispose = settings.render(currentTarget.id, host, {
        pages: settings, railActions: railActionEntries, embedded: true, renderRoute: renderSettingsRoute, close: () => closeSettingsRef.current(),
      });
      return () => queueMicrotask(() => { dispose(); host.remove(); });
    }
    if (currentTarget.kind !== "plugins" || settingsMembers.length === 0) return;
    const mounts = settingsMembers.map((entry) => {
      const wrapper = document.createElement(settingsMembers.length > 1 ? "section" : "div");
      wrapper.className = settingsMembers.length > 1 ? "shell-settings-family-member" : "shell-settings-entry";
      wrapper.dataset.settingsMember = entry.id;
      if (settingsMembers.length > 1) {
        const heading = document.createElement("h3");
        heading.className = "shell-settings-member-title";
        heading.textContent = entry.label;
        wrapper.append(heading);
      }
      const host = document.createElement("div");
      wrapper.append(host);
      return { entry, wrapper, host };
    });
    container.replaceChildren(...mounts.map((item) => item.wrapper));
    const disposers = mounts.map((item) => settingsPlugins.render(item.entry.id, item.host, {
      pages: settingsPlugins, railActions: railActionEntries, embedded: true,
    }));
    return () => {
      queueMicrotask(() => {
        for (const dispose of disposers) dispose();
        for (const item of mounts) item.wrapper.remove();
      });
    };
  }, [settingsOpen, currentTarget, settingsMembers, settings, settingsPlugins, railActionEntries, renderSettingsRoute]);

  // 组合页内深链（如 #telegram_sender-settings）滚动到对应成员；单成员页天然在顶部。
  // 必须等 showModal 的被动 effect 之后执行：对话框未 open 时没有可滚动的布局。
  // 成员表单异步加载后才撑开高度，首帧滚动会被钳制；内容稳定后再对齐一次。
  useEffect(() => {
    if (!settingsOpen || currentTarget?.kind !== "plugins" || currentTarget.memberId === null || settingsMembers.length < 2) return;
    const memberId = currentTarget.memberId;
    const scroll = () => {
      const target = settingsContent.current?.querySelector<HTMLElement>(`[data-settings-member="${CSS.escape(memberId)}"]`);
      // 只滚分节页自己：scrollIntoView 会连带滚动 overflow:hidden 的对话框，手机上顶部返回和关闭被推出屏幕。
      const page = target?.closest<HTMLElement>(".shell-settings-page");
      if (target && page) page.scrollTop += target.getBoundingClientRect().top - page.getBoundingClientRect().top;
    };
    scroll();
    const timer = window.setTimeout(scroll, 800);
    return () => window.clearTimeout(timer);
  }, [settingsOpen, currentTarget, settingsMembers]);

  useLayoutEffect(() => {
    const disposers: WebUiDisposer[] = [];
    for (const entry of bandEntries) {
      const target = pageHosts.current.get(entry.id);
      if (target) disposers.push(pages.render(entry.id, target, { pages, railActions: railActionEntries, spaces: spacesControl }));
    }
    return () => {
      for (const dispose of disposers.reverse()) dispose();
    };
  }, [bandEntries, pages, railActionEntries, spacesControl]);

  // 页面切换：空间面走 120Hz 立方体翻转 + 3×5⇄1×1 FLIP 共享元素形变；普通页沿用 150ms 4px 轻浮淡入。
  useLayoutEffect(() => {
    const prevId = prevActiveIdRef.current;
    prevActiveIdRef.current = activeId;
    const pending = pendingCubeRef.current;
    pendingCubeRef.current = null;

    const stack = viewStackRef.current;
    const target = activeId ? pageHosts.current.get(activeId) : undefined;
    if (!target) return;

    if (prevId && prevId !== activeId && stack) {
      const fromIndex = spaceEntries.findIndex((entry) => entry.id === prevId);
      const toIndex = spaceEntries.findIndex((entry) => entry.id === activeId);
      const fromView = pageHosts.current.get(prevId);
      const snap = spacesSnapshotRef.current;
      const fromSpace = snap.items[fromIndex];
      const toSpace = snap.items[toIndex];
      if (fromIndex >= 0 && toIndex >= 0 && fromView && fromSpace && toSpace) {
        return playSpaceCubeTransition({
          stack,
          fromView,
          toView: target,
          fromSpace,
          toSpace,
          direction: toIndex > fromIndex ? 1 : -1,
          geometry: pending?.toId === activeId ? pending.geometry : undefined,
        });
      }
    }

    const styles = getComputedStyle(target);
    const duration = cssDurationMs(styles.getPropertyValue("--ak-sys-duration-short"));
    const easing = styles.getPropertyValue("--ak-sys-motion-standard").trim();
    if (!Number.isFinite(duration) || duration <= 0) return;
    const animation = target.animate(
      [{ opacity: 0, transform: "translateY(4px)" }, { opacity: 1, transform: "none" }],
      { duration, easing: easing || "ease-out" },
    );
    return () => animation.cancel();
  }, [activeId, spaceEntries]);

  useEffect(() => {
    const syncLocation = (): void => {
      const requested = window.location.hash.slice(1);
      // 深链接（如首次配置的"开始配置"、刷新的 #models）落到设置工作区对应分节。
      const target = settingsTargetForRoute(sectionEntries, pluginEntries, requested);
      if (target) { setWithdrawn(false); openSettings(target); return; }
      const entry = pageFromLocation(bandEntries, defaultPage);
      if (!entry) return;
      const missing = !!requested && !bandEntries.some((item) => item.route === requested);
      if (entry.id === activeId) {
        if (missing) window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}${entry.route ? `#${entry.route}` : ""}`);
        setWithdrawn(missing); return;
      }
      const previous = bandEntries.find(item => item.id === activeId);
      const base = `${window.location.pathname}${window.location.search}`;
      const restore = () => window.history.replaceState(window.history.state, "", previous?.route ? `${base}#${previous.route}` : base);
      const go = () => {
        window.history.replaceState(window.history.state, "", entry.route ? `${base}#${entry.route}` : base);
        focusAfterNavigation.current = true;
        setActiveId(entry.id); setWithdrawn(missing); setSettingsOpen(false);
      };
      if (navigation.request("page", go) !== "proceeded") restore();
    };
    // hash 路由只监听一次变化；同一次跳转的 popstate 会重复清除撤回提示。
    window.addEventListener("hashchange", syncLocation);
    return () => {
      window.removeEventListener("hashchange", syncLocation);
    };
  }, [activeId, defaultPage, bandEntries, sectionEntries, pluginEntries, openSettings, navigation]);

  const onBandKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    const buttons = [...event.currentTarget.querySelectorAll<HTMLButtonElement>("[data-band-item]")];
    const current = buttons.indexOf(event.target as HTMLButtonElement);
    if (current < 0) return;
    event.preventDefault();
    const next = (current + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
    buttons[next].focus();
  };

  // 只有一个页面、或其余页面全走侧栏 3×5+1×1 空间切换时：顶栏整条不渲染，页面占满视口。
  const bandNavEntries = useMemo(
    () => bandEntries.filter((entry) => entry.presentation !== "space"),
    [bandEntries],
  );
  const showBand = bandNavEntries.length > 1;
  return <div className={`unified-shell${showBand ? " has-band" : ""}`}>
    {withdrawn && <div role="status" className="config-hint">
      <span>所选页面暂不可用，已自动切换至默认页面。可在功能设置中查看已安装功能。</span>
      <button type="button" className="config-hint-close" aria-label="关闭提示" onClick={() => setWithdrawn(false)}>
        <span aria-hidden="true" dangerouslySetInnerHTML={markup(CLOSE_ICON)} />
      </button>
    </div>}
    {showBand && <header className="product-band" aria-label={`${assistantName} 主导航`}>
      <div className="product-band__brand" title={assistantName}>
        <img src={akashicBrandIcon} alt="" />
        <strong>{assistantName}</strong>
      </div>
      <nav
        className="product-band__nav"
        aria-label="主要功能"
        onKeyDown={onBandKeyDown}
      >
        <div className="product-band__track" ref={bandTrack}>
          {bandNavEntries.map((entry) => <button
            key={entry.id}
            type="button"
            data-band-item=""
            data-band-id={entry.id}
            className="product-band__item"
            aria-label={entry.label}
            title={entry.label}
            aria-current={activeId === entry.id ? "page" : undefined}
            onClick={() => openPage(entry)}
          >
            <span className="shell-page-icon" aria-hidden="true" dangerouslySetInnerHTML={markup(entry.iconSvg)} />
            <span>{entry.label}</span>
          </button>)}
          <div className="product-band__indicator" aria-hidden="true" />
        </div>
      </nav>
      {currentTarget && <button
        type="button"
        className="product-band__item shell-settings-button"
        aria-label="功能设置"
        aria-haspopup="dialog"
        aria-expanded={settingsOpen}
        title="功能设置 (Ctrl+,)"
        onClick={() => openSettings()}
      >
        <span className="shell-page-icon" aria-hidden="true" dangerouslySetInnerHTML={markup(SETTINGS_ICON)} />
      </button>}
    </header>}
    <div className="shell-settings-scrim" hidden={!settingsOpen} aria-hidden="true" />
    <dialog
      ref={settingsDialog}
      className="shell-settings-dialog"
      aria-label="功能设置"
      tabIndex={-1}
      data-pane={settingsPane}
      aria-modal="true"
    >
      <nav className="shell-settings-nav" aria-label="设置分节">
        <h2>功能设置</h2>
        {settingsNav.map((item) => {
          const plugins = item.kind === "plugins";
          const version = item.kind === "version";
          const current = plugins
            ? currentTarget?.kind === "plugins"
            : version
              ? currentTarget?.kind === "version"
              : currentTarget?.kind === "section" && currentTarget.id === item.entry.id;
          const nextTarget: SettingsTarget = plugins
            ? { kind: "plugins", memberId: null }
            : version
              ? { kind: "version" }
              : { kind: "section", id: item.entry.id };
          const icon = plugins ? SETTINGS_PLUGINS_ICON : version ? SETTINGS_VERSION_ICON : item.entry.iconSvg;
          const label = plugins ? SETTINGS_PLUGINS_LABEL : version ? SETTINGS_VERSION_LABEL : item.entry.label;
          return <button
            key={plugins ? "plugins" : version ? "version" : item.entry.id}
            type="button"
            aria-current={current ? "true" : undefined}
            onClick={() => openSettings(nextTarget)}
          >
            <span className="shell-page-icon" aria-hidden="true" dangerouslySetInnerHTML={markup(icon)} />
            <span className="shell-settings-nav-label">{label}</span>
            <span className="shell-settings-nav-chevron" aria-hidden="true" dangerouslySetInnerHTML={markup(CHEVRON_ICON)} />
          </button>;
        })}
      </nav>
      <button type="button" className="shell-settings-close" onClick={closeSettings} aria-label="关闭设置" title="关闭 (Esc)">
        <span aria-hidden="true" dangerouslySetInnerHTML={markup(CLOSE_ICON)} />
      </button>
      <div className="shell-settings-body">
        {/* 窄屏左上返回：插件详情回到插件列表，其余回到分节列表。 */}
        {activeCard
          ? <button type="button" className="shell-settings-back" onClick={() => openSettings({ kind: "plugins", memberId: null })}>
            <span aria-hidden="true" dangerouslySetInnerHTML={markup(BACK_ICON)} />{SETTINGS_PLUGINS_LABEL}
          </button>
          : <button type="button" className="shell-settings-back" onClick={() => setSettingsPane("nav")}>
            <span aria-hidden="true" dangerouslySetInnerHTML={markup(BACK_ICON)} />功能设置
          </button>}
        <div className="shell-settings-page">
          <SettingsHeading
            target={currentTarget}
            sections={sectionEntries}
            card={activeCard}
            back={() => openSettings({ kind: "plugins", memberId: null })}
          />
          {currentTarget?.kind === "plugins" && currentTarget.memberId === null && <>
            <div ref={settingsTabsRef} className="shell-settings-tabs" role="tablist" aria-label="插件">
              <button type="button" role="tab" aria-selected={pluginsTab === "list"} onClick={() => setPluginsTab("list")}>插件列表</button>
              <button type="button" role="tab" aria-selected={pluginsTab === "config"} onClick={() => setPluginsTab("config")}>插件配置</button>
              <button type="button" role="tab" aria-selected={pluginsTab === "sources"} onClick={() => setPluginsTab("sources")}>来源</button>
              <div className="shell-settings-tabs__indicator" aria-hidden="true" />
            </div>
            {pluginsTab === "sources" && <PluginSources http={http} active={settingsOpen} />}
            {pluginsTab !== "config" ? null : pluginCards.length === 0
              ? <p className="shell-inventory-empty">已启用的插件都没有设置项</p> : <PluginCardList
              cards={pluginCards}
              view={settingsPlugins}
              railActions={railActionEntries}
              open={(card) => openSettings({ kind: "plugins", memberId: card.entries[0].id })}
            />}
          </>}
          {inventoryKept.current && <div hidden={!inventoryVisible}>
            <PluginInventory http={http} inventory={inventory} active={inventoryVisible} />
          </div>}
          {versionKept.current && <div hidden={!versionVisible}>
            <SystemVersion http={http} active={versionVisible} />
          </div>}
          <div ref={settingsContent} className="shell-settings-mount" />
        </div>
      </div>
    </dialog>
    <div className="shell-view-stack" ref={viewStackRef}>
      {bandEntries.map((entry) => <section
        key={entry.id}
        ref={(node) => {
          if (node) pageHosts.current.set(entry.id, node);
          else pageHosts.current.delete(entry.id);
        }}
        className={`shell-view ${activeId === entry.id ? "is-active" : ""}`}
        aria-hidden={activeId !== entry.id}
      />)}
    </div>
  </div>;
}

// 分节标题：顶层分节用导航名；插件详情页带回到插件列表的面包屑与一句话说明。
function SettingsHeading({ target, sections, card, back }: {
  target: SettingsTarget | undefined;
  sections: readonly ShellSettingsSection[];
  card: PluginCard | undefined;
  back: () => void;
}): React.ReactElement | null {
  if (!target) return null;
  if (target.kind === "section") {
    const entry = sections.find((item) => item.id === target.id);
    return <header className="shell-settings-heading"><h3>{entry?.label}</h3></header>;
  }
  if (target.kind === "version") {
    return <header className="shell-settings-heading"><h3>{SETTINGS_VERSION_LABEL}</h3></header>;
  }
  if (!card) return <header className="shell-settings-heading"><h3>{SETTINGS_PLUGINS_LABEL}</h3></header>;
  return <header className="shell-settings-heading">
    <button type="button" className="shell-settings-crumb" onClick={back}>
      <span aria-hidden="true" dangerouslySetInnerHTML={markup(BACK_ICON)} />{SETTINGS_PLUGINS_LABEL}
    </button>
    <div className="shell-settings-detail-head">
      <h3>{card.label}</h3>
    </div>
    {card.description && <p>{card.description}</p>}
  </header>;
}

// 插件列表：每张卡片是标题、一句话说明和成员自己渲染的一行状态，点开进详情页。
function PluginCardList({ cards, view, railActions, open }: {
  cards: readonly PluginCard[];
  view: WebMountView;
  railActions: readonly ShellRailAction[];
  open: (card: PluginCard) => void;
}): React.ReactElement {
  const hosts = useRef(new Map<string, HTMLElement>());
  // 状态行由成员在 summary 模式下渲染；子 root 的销毁延后到 microtask，避免与本次提交竞争。
  useLayoutEffect(() => {
    const disposers: WebUiDisposer[] = [];
    for (const card of cards) {
      for (const entry of card.entries) {
        const host = hosts.current.get(entry.id);
        if (host) disposers.push(view.render(entry.id, host, { pages: view, railActions, embedded: true, mode: "summary" }));
      }
    }
    return () => queueMicrotask(() => { for (const dispose of disposers) dispose(); });
  }, [cards, view, railActions]);
  return <ul className="shell-plugin-cards">
    {cards.map((card) => <li key={card.id}>
      <button type="button" className="shell-plugin-card" onClick={() => open(card)}>
        <span className="shell-plugin-main">
          <strong>{card.label}</strong>
          {card.description && <span className="shell-plugin-desc">{card.description}</span>}
          <span className="shell-plugin-states">
            {card.entries.map((entry) => <span key={entry.id} className="shell-plugin-state">
              {card.entries.length > 1 && <span>{entry.label}</span>}
              <span ref={(node) => { if (node) hosts.current.set(entry.id, node); else hosts.current.delete(entry.id); }} />
            </span>)}
          </span>
        </span>
        <span className="shell-plugin-chevron" aria-hidden="true" dangerouslySetInnerHTML={markup(CHEVRON_ICON)} />
      </button>
    </li>)}
  </ul>;
}

// 时长 token 读成毫秒：构建会把 150ms 压成 .15s，直接 parseFloat 会得到 0.15ms。
function cssDurationMs(value: string): number {
  const text = value.trim();
  const amount = Number.parseFloat(text);
  if (text.endsWith("ms")) return amount;
  return text.endsWith("s") ? amount * 1000 : amount;
}

function checkPages(entries: readonly WebEntry[]): ShellPage[] {
  const pages = entries.map((entry) => {
    if ("section" in entry || "group" in entry || "family" in entry) {
      throw new Error(`Shell 页面合同无效: ${entry.id} 仍使用已退役的 section/group/family 字段`);
    }
    if (
      typeof entry.label !== "string"
      || typeof entry.route !== "string"
      || typeof entry.iconSvg !== "string"
      || !entry.iconSvg.startsWith("<svg")
      || (entry.presentation !== undefined && entry.presentation !== "band" && entry.presentation !== "space")
      || (entry.subscribeStatus !== undefined && typeof entry.subscribeStatus !== "function")
    ) {
      throw new Error(`Shell 页面合同无效: ${entry.id}`);
    }
    return entry as ShellPage;
  });
  if (new Set(pages.map((entry) => entry.route)).size !== pages.length) {
    throw new Error("Shell 页面 route 不能重复");
  }
  return pages;
}

function checkSettingsSections(entries: readonly WebEntry[]): ShellSettingsSection[] {
  const sections = entries.map((entry) => {
    if (
      typeof entry.label !== "string"
      || typeof entry.route !== "string"
      || typeof entry.iconSvg !== "string"
      || !entry.iconSvg.startsWith("<svg")
    ) {
      throw new Error(`Shell 设置分节合同无效: ${entry.id}`);
    }
    return entry as ShellSettingsSection;
  });
  if (new Set(sections.map((entry) => entry.route)).size !== sections.length) {
    throw new Error("Shell 设置分节 route 不能重复");
  }
  return sections;
}

function checkSettingsPlugins(entries: readonly WebEntry[]): ShellSettingsPlugin[] {
  const members = entries.map((entry) => {
    if (
      typeof entry.label !== "string"
      || typeof entry.route !== "string"
      || (entry.family !== undefined && typeof entry.family !== "string")
      || (entry.familyLabel !== undefined && typeof entry.familyLabel !== "string")
      || (entry.family !== undefined && !entry.familyLabel)
    ) {
      throw new Error(`Shell 插件配置分节合同无效: ${entry.id}`);
    }
    return entry as ShellSettingsPlugin;
  });
  // family 组合标签由成员自带，同一 family 的 familyLabel 必须一致。
  const familyLabels = new Map<string, string>();
  for (const entry of members) {
    if (!entry.family) continue;
    const label = familyLabels.get(entry.family);
    if (label === undefined) familyLabels.set(entry.family, entry.familyLabel!);
    else if (label !== entry.familyLabel) throw new Error(`Shell 插件配置组合 ${entry.family} 的 familyLabel 不一致`);
  }
  if (new Set(members.map((entry) => entry.route)).size !== members.length) {
    throw new Error("Shell 插件配置分节 route 不能重复");
  }
  return members;
}

function checkRailActions(entries: readonly WebEntry[]): ShellRailAction[] {
  const actions = entries.map((entry) => {
    if (
      typeof entry.label !== "string"
      || typeof entry.iconSvg !== "string"
      || !entry.iconSvg.startsWith("<svg")
      || typeof entry.onActivate !== "function"
    ) {
      throw new Error(`Shell 底栏动作合同无效: ${entry.id}`);
    }
    return entry as ShellRailAction;
  });
  if (new Set(actions.map((entry) => entry.id)).size !== actions.length) {
    throw new Error("Shell 底栏动作 id 不能重复");
  }
  return actions;
}

function pageFromLocation(entries: ShellPage[], fallback: ShellPage | undefined): ShellPage | undefined {
  const route = window.location.hash.slice(1);
  return entries.find((entry) => entry.route === route) ?? fallback;
}

const SETTINGS_TABBABLE = "a[href], button, input:not([type=hidden]), select, textarea, summary, [tabindex]";

// 非模态设置面板补回模态语义：Esc 关闭（子控件 preventDefault 时让位），Tab 在面板内首尾循环不落回背景。
function onSettingsKeyDown(event: globalThis.KeyboardEvent, dialog: HTMLDialogElement, close: () => void): void {
  // 1. 面板内再开的模态表单（如模型选择）自己处理按键。
  if (event.defaultPrevented || event.isComposing || (event.target instanceof Element && event.target.closest("dialog:modal"))) return;
  if (event.key === "Escape") {
    event.preventDefault();
    close();
    return;
  }
  if (event.key !== "Tab") return;
  // 2. 只在越过首尾时接管，面板内部的 Tab 顺序仍交给浏览器。
  // fieldset 禁用的后代自身没有 disabled 属性：按实际 :disabled 状态与 tabIndex 判断能否聚焦。
  const items = [...dialog.querySelectorAll<HTMLElement>(SETTINGS_TABBABLE)]
    .filter((item) => !item.matches(":disabled") && item.tabIndex >= 0 && item.getClientRects().length > 0);
  const first = items[0];
  const last = items[items.length - 1];
  if (!first || !last) return;
  const active = document.activeElement;
  if (!active || !dialog.contains(active)) {
    event.preventDefault();
    (event.shiftKey ? last : first).focus();
  } else if (event.shiftKey && (active === first || active === dialog)) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && active === last) {
    event.preventDefault();
    first.focus();
  }
}
