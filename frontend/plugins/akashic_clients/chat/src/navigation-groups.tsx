import { ChevronDown, Folder, FolderOpen, FolderPlus, Plus, SlidersHorizontal, Sparkles } from "lucide-react";
import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { NavigationControls, NavigationForm, NavigationFormControls, NavigationGroup, NavigationGroupView } from "@akashic/chat-ui-v1";
import { foregroundOverlay } from "@akashic/web-ui-v1";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { NavigationRowMenu, type NavigationRowAction } from "./navigation-row-menu";
import { IconSwap } from "./icon-swap";
import { SessionStatusLabel, SessionStatusMark, summarizeStatus, type SessionStatus } from "./session-status-mark";
import { MarqueeText } from "./marquee-text";
import { followingInView, motionTiming, settle, slideClose, slideOpen } from "./motion";
import { keepAt } from "./tool-result-view";
import { NavigationGroupMount, PluginUiSlot, navigationGroupSources, navigationGroupsPending, onPageShown, onPluginUiSlotInvalidated, usePluginUiCatalogVersion, type NavigationGroupSource } from "./plugin-ui-runtime";
import { InvokePluginRender, SafePluginBoundary } from "./chat-kernel-react";
import { createScopeFields } from "./scope-fields";
import { useScopeMeta } from "./scope-meta-store";

/** 会话所在的分组：会话维度名与它的一个取值。 */
export interface GroupRef {
  dimension: string;
  id: string;
}

export const groupKey = (ref: GroupRef): string => `${ref.dimension}:${ref.id}`;

/** 一个插件提供的侧栏分区：数据源与最近一次读到的分组。 */
export interface GroupSection {
  source: NavigationGroupSource;
  groups: readonly NavigationGroup[];
}

/** 打开一个分组对话框：新建取值，或某个分组的动作。 */
export interface GroupFormRequest {
  source: NavigationGroupSource;
  form: NavigationForm;
  group?: NavigationGroup;
}

export interface GroupSessionItem {
  id: string;
  title: string;
  active: boolean;
  status?: SessionStatus;
  pinned?: boolean;
  /** 搜索收窄时置位：行保留挂载但 hidden，不逐键卸载。 */
  hidden?: boolean;
}

/** 由侧栏提供的分组内会话行（带行菜单）；label 是分区名，例如“项目”。 */
export type GroupSessionRenderer = (item: GroupSessionItem, label: string) => ReactNode;

/** 分组展开后默认列出的会话条数：超出的收进“展开更多”，与 Codex 桌面端侧栏同一口径。 */
const GROUP_SESSION_LIMIT = 5;

/** 侧栏分组的宿主状态与动作；分组数据全部来自插件的 navigation.groups。 */
export interface NavigationGroupsState {
  sections: readonly GroupSection[];
  /** 每次重读递增；插件的提示区据此重新读取自己的状态。 */
  revision: number;
  /** 分组已定（各数据源都有了分组，或已等满期限）；之前侧栏不平铺带归属的会话。 */
  ready: boolean;
  /** 各数据源本次都从网络读到了分组（本机快照、等满期限都不算）；之前找不到的置顶分组算「还在读」，不算不可用。 */
  settled: boolean;
  active: (GroupRef & { label: string; icon?: string; color?: string }) | null;
  reload: () => void;
  startChat: (ref: GroupRef) => void;
}

function checkGroups(value: unknown): NavigationGroup[] {
  if (!Array.isArray(value)) throw new Error("分组列表无效");
  return value.map((item: unknown) => {
    const row = typeof item === "object" && item !== null ? item as Partial<Record<keyof NavigationGroup, unknown>> : null;
    if (!row || typeof row.id !== "string" || !row.id || typeof row.label !== "string"
      || (row.detail !== undefined && typeof row.detail !== "string")
      || (row.icon !== undefined && typeof row.icon !== "string")
      || (row.color !== undefined && typeof row.color !== "string")) throw new Error("分组记录无效");
    return {
      id: row.id,
      label: row.label,
      ...(row.detail ? { detail: row.detail } : {}),
      ...(row.icon ? { icon: row.icon } : {}),
      ...(row.color ? { color: row.color } : {}),
    };
  });
}

// 单个分区的读取期限；插件永不返回时只影响它自己的分区。
const LOAD_TIMEOUT_MS = 20_000;
// 等分组定下来的上限：读不到分组时，带归属的会话照常平铺，不一直藏着。
const READY_PATIENCE_MS = 5_000;
// 上次读到的分组按插件记在本机：数据源一就绪就先显示，不等一次往返；读到新结果再替换。
const SNAPSHOT_KEY = "akashic.chat.navigation-groups.v1";

const abortion = (signal: AbortSignal) => new Promise<never>((_, reject) => {
  signal.addEventListener("abort", () => reject(signal.reason instanceof Error ? signal.reason : new Error("读取已取消")), { once: true });
});

function readSnapshot(): Record<string, NavigationGroup[]> {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(SNAPSHOT_KEY) ?? "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    return Object.fromEntries(Object.entries(value).flatMap(([id, groups]) => {
      try { return [[id, checkGroups(groups)]]; } catch { return []; }
    }));
  } catch { return {}; }
}

function writeSnapshot(pluginId: string, groups: readonly NavigationGroup[]) {
  try { localStorage.setItem(SNAPSHOT_KEY, JSON.stringify({ ...readSnapshot(), [pluginId]: groups })); }
  catch { /* 存储不可用时下次照常等网络 */ }
}

interface GroupLoad {
  revision: number;
  controller: AbortController;
  timer?: number;
}

// 目录或重读请求变化时读取各分区；插件逐个激活不打断已在读的分区。
// 每个分区读完即显示，失败只报一次错、保留它上次的分组，并退避重读直到成功。
// 本机快照随插件激活就先画，不等聊天就绪；读取等 enabled（聊天就绪）再发。
export function useNavigationGroupSections(enabled: boolean, catalogVersion: number, reportError: (error: unknown) => void) {
  const [sources, setSources] = useState<NavigationGroupSource[]>([]);
  const [loaded, setLoaded] = useState<ReadonlyMap<string, readonly NavigationGroup[]>>(new Map());
  // 本次挂载里真正从网络读到的分区；本机快照只用来先画，证明不了快照里没有的分组已不存在。
  const [fetched, setFetched] = useState<ReadonlySet<string>>(new Set());
  const [revision, setRevision] = useState(0);
  const loads = useRef(new Map<string, GroupLoad>());
  const report = useRef(reportError);
  useEffect(() => { report.current = reportError; }, [reportError]);
  useEffect(() => {
    const next = navigationGroupSources();
    setSources((current) => current.length === next.length
      && current.every((source, index) => source.key === next[index].key) ? current : next);
  }, [catalogVersion]);
  useEffect(() => {
    const keys = new Set(sources.map((source) => source.key));
    const snapshot = readSnapshot();
    setLoaded((current) => new Map([
      ...sources.flatMap((source) => snapshot[source.pluginId] ? [[source.key, snapshot[source.pluginId]] as const] : []),
      ...[...current].filter(([key]) => keys.has(key)),
    ]));
    for (const [key, load] of loads.current) {
      if (keys.has(key)) continue;
      stopLoad(load);
      loads.current.delete(key);
    }
    const start = (source: NavigationGroupSource, failures: number) => {
      const own = new AbortController();
      const load: GroupLoad = { revision, controller: own };
      loads.current.set(source.key, load);
      const timer = window.setTimeout(() => own.abort(new Error("读取超时")), LOAD_TIMEOUT_MS);
      void Promise.race([source.provider.load(source.context(own.signal)), abortion(own.signal)])
        .then((value) => {
          const groups = checkGroups(value);
          setLoaded((current) => new Map(current).set(source.key, groups));
          setFetched((current) => current.has(source.key) ? current : new Set(current).add(source.key));
          writeSnapshot(source.pluginId, groups);
        })
        .catch((error: unknown) => {
          if (loads.current.get(source.key) !== load || (own.signal.aborted && own.signal.reason?.message !== "读取超时")) return;
          if (failures === 0) report.current(new Error(`${source.provider.label}读取失败：${error instanceof Error ? error.message : String(error)}`));
          load.timer = window.setTimeout(() => start(source, failures + 1), Math.min(30_000, 2_000 * 2 ** failures));
        })
        .finally(() => window.clearTimeout(timer));
    };
    for (const source of enabled ? sources : []) {
      const existing = loads.current.get(source.key);
      if (existing?.revision === revision) continue;
      if (existing) stopLoad(existing);
      start(source, 0);
    }
  }, [sources, revision, enabled]);
  useEffect(() => () => { loads.current.forEach(stopLoad); loads.current.clear(); }, []);
  const sections = useMemo(() => sources.flatMap((source) => {
    const groups = loaded.get(source.key);
    return groups ? [{ source, groups }] : [];
  }), [sources, loaded]);
  // 分组未定时侧栏先不平铺带归属的会话，否则分组一到整列跳动；最多等 READY_PATIENCE_MS。
  const [patienceOver, setPatienceOver] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setPatienceOver(true), READY_PATIENCE_MS);
    return () => window.clearTimeout(timer);
  }, []);
  const shown = useMemo(() => !navigationGroupsPending()
    && sources.every((source) => loaded.has(source.key)), [sources, loaded, catalogVersion]); // eslint-disable-line react-hooks/exhaustive-deps
  const settled = useMemo(() => !navigationGroupsPending()
    && sources.every((source) => fetched.has(source.key)), [sources, fetched, catalogVersion]); // eslint-disable-line react-hooks/exhaustive-deps
  const ready = patienceOver || shown;
  const reload = useCallback(() => setRevision((value) => value + 1), []);
  useEffect(() => {
    if (!enabled) return;
    const stopSlot = onPluginUiSlotInvalidated("navigation.groups", reload);
    const stopShown = onPageShown(reload);
    return () => { stopSlot(); stopShown(); };
  }, [enabled, reload]);
  return { sections, revision, ready, settled, reload };
}

function stopLoad(load: GroupLoad) {
  window.clearTimeout(load.timer);
  load.controller.abort();
}

/** 一个分区：标题与新建入口、插件提示、分组行；分组行与会话、展开、置顶都由宿主负责。 */
export function GroupNavigation({
  section, groups, revision, sessionsByGroup, active, pendingSessionId, expanded, searching, heading,
  onToggle, onSelectSession, onPrefetchSession, onOpenForm, onNewChat, onReload, actions, renderSession,
}: {
  section: GroupSection;
  groups: readonly NavigationGroup[];
  revision: number;
  sessionsByGroup: ReadonlyMap<string, GroupSessionItem[]>;
  active: GroupRef | null;
  pendingSessionId: string;
  expanded: ReadonlySet<string>;
  searching: boolean;
  heading: string;
  onToggle: (key: string) => void;
  onSelectSession: (sessionId: string) => void;
  onPrefetchSession?: (sessionId: string) => void;
  onOpenForm: (request: GroupFormRequest) => void;
  onNewChat: (ref: GroupRef) => void;
  onReload: () => void;
  actions: (group: NavigationGroup) => NavigationRowAction[];
  renderSession?: GroupSessionRenderer;
}) {
  const { provider } = section.source;
  const create = provider.create;
  const latest = useRef({ onNewChat, onReload });
  latest.current = { onNewChat, onReload };
  const extra = useMemo((): { navigation: NavigationControls } => ({ navigation: {
    reload: () => latest.current.onReload(),
    startChat: (id) => latest.current.onNewChat({ dimension: provider.dimension, id }),
  } }), [provider.dimension]);
  // 搜索没有命中任何分组时整节收起；插件提示只在非搜索时显示。
  if (searching && groups.length === 0) return null;
  const openCreate = create ? () => onOpenForm({ source: section.source, form: create }) : undefined;
  return <section className="navigation-section" aria-label={provider.label}>
    <header className="navigation-section__header">
      <span>{heading}</span>
      {openCreate ? <button type="button" className="navigation-section__icon" aria-label={`新建${provider.label}`}
        data-tip={`新建${provider.label}`} onClick={openCreate}>
        <Plus size={14} aria-hidden="true" />
      </button> : null}
    </header>
    {!searching && provider.notice ? <NavigationGroupMount source={section.source} renderer={provider.notice}
      extra={extra} scope={{ dimension: provider.dimension }} refreshToken={revision} /> : null}
    {groups.length === 0 && !searching && openCreate && heading === provider.label ? (
      <button type="button" className="navigation-section__empty" onClick={openCreate}>
        <FolderPlus size={16} aria-hidden="true" />
        <span>新建{provider.label}</span>
      </button>
    ) : null}
    {groups.map((group) => {
      const ref = { dimension: provider.dimension, id: group.id };
      return <GroupNavigationRow key={group.id} groupRef={ref} group={group}
        viewOwnerKey={section.source.key} groupView={section.source.view}
        items={sessionsByGroup.get(groupKey(ref)) ?? []}
        open={searching || expanded.has(groupKey(ref))}
        active={active?.dimension === ref.dimension && active.id === ref.id}
        pendingSessionId={pendingSessionId} searching={searching}
        onToggle={() => onToggle(groupKey(ref))} onNewChat={() => onNewChat(ref)}
        onSelectSession={onSelectSession} onPrefetchSession={onPrefetchSession} actions={actions(group)}
        renderSession={renderSession && ((item) => renderSession(item, provider.label))} />;
    })}
  </section>;
}

/** 分组默认文件夹图标；完整视觉与色板由业务插件通过 navigationViews 自包含渲染。 */
export function FolderMark({ size = 18, open = false }: {
  icon?: string;
  color?: string;
  size?: number;
  trigger?: "hover" | "parent" | "none";
  /** 展开时画打开的文件夹：开合状态由图标表示，行尾不再挂折叠箭头。 */
  open?: boolean;
}) {
  return open ? <FolderOpen size={size} aria-hidden="true" /> : <Folder size={size} aria-hidden="true" />;
}

function GroupHoverCard({ anchor, groupRef, group, hasActions, portalTarget, viewOwnerKey, groupView }: {
  anchor: DOMRect;
  groupRef: GroupRef;
  group: NavigationGroup;
  hasActions: boolean;
  portalTarget: Element;
  viewOwnerKey?: string;
  groupView?: NavigationGroupView;
}) {
  // 直接订阅共享 scope.meta 协调器：浮卡打开期间若数据抵达或失效重核，原地刷新，不依赖刮 DOM。
  const records = useScopeMeta({ dimension: groupRef.dimension, value: groupRef.id });
  const cardWidth = 264;
  const gap = 10;
  const margin = 12;
  const fitsRight = anchor.right + gap + cardWidth + margin <= window.innerWidth;
  const left = fitsRight
    ? anchor.right + gap
    : Math.max(margin, Math.min(anchor.left, window.innerWidth - cardWidth - margin));
  const estHeight = 48 + records.length * 54 + (group.detail ? 44 : 0) + (hasActions ? 36 : 0);
  const top = Math.max(margin, Math.min(anchor.top - 4, window.innerHeight - estHeight - margin));
  const defaultBody = <>
    <div className="group-hover-card__head">
      <span className="group-hover-card__icon">
        <Folder size={16} aria-hidden="true" />
      </span>
      <strong className="group-hover-card__title">{group.label}</strong>
    </div>
    {records.map(({ key, item }) => <div key={key} className="group-hover-card__section">
      <div className="group-hover-card__kicker">
        <span className={`group-hover-card__dot group-hover-card__dot--${item.tone ?? "muted"}`} aria-hidden="true" />
        <span className="group-hover-card__policy">{item.label}</span>
      </div>
      {item.description ? <p className="group-hover-card__desc">{item.description}</p> : null}
    </div>)}
    {group.detail ? <div className="group-hover-card__section group-hover-card__dir">
      <code className="group-hover-card__path">{group.detail}</code>
    </div> : null}
    {hasActions ? <div className="group-hover-card__foot">右键或点行尾菜单查看更多操作</div> : null}
  </>;
  const customBody = groupView?.renderHoverCard ? (
    <SafePluginBoundary key={viewOwnerKey ?? "group-hover"} fallback={defaultBody}>
      <InvokePluginRender
        render={() => groupView.renderHoverCard?.({
          group,
          meta: records.map((r) => r.item),
          metaRecords: records,
          hasActions,
        }) ?? defaultBody}
      />
    </SafePluginBoundary>
  ) : defaultBody;
  return createPortal(
    <div className="group-hover-card" role="tooltip" style={{ left, top }}>{customBody}</div>,
    portalTarget,
  );
}

/** 插件给分组行的动作，每项打开一个宿主对话框。 */
export function groupFormActions(source: NavigationGroupSource, group: NavigationGroup,
  onOpenForm: (request: GroupFormRequest) => void): NavigationRowAction[] {
  return (source.provider.actions?.(group) ?? []).map((action) => ({
    label: action.label,
    icon: action.icon === "sparkles"
      ? <Sparkles size={18} aria-hidden="true" />
      : action.icon === "folder"
        ? <Folder size={18} aria-hidden="true" />
        : <SlidersHorizontal size={18} aria-hidden="true" />,
    onSelect: () => onOpenForm({ source, form: action.form, group }),
  }));
}

/** 同一个分组行用于置顶和分区，展开状态由导航层按 groupKey 持有。 */
export function GroupNavigationRow({
  groupRef, group, viewOwnerKey, groupView, items, open, active, pendingSessionId, onToggle, onNewChat,
  onSelectSession, onPrefetchSession, actions, searching = false, renderSession,
}: {
  groupRef: GroupRef;
  group: NavigationGroup;
  viewOwnerKey?: string;
  groupView?: NavigationGroupView;
  items: GroupSessionItem[];
  open: boolean;
  active: boolean;
  pendingSessionId: string;
  onToggle: () => void;
  onNewChat: () => void;
  onSelectSession: (sessionId: string) => void;
  onPrefetchSession?: (sessionId: string) => void;
  actions?: NavigationRowAction[];
  searching?: boolean;
  renderSession?: (item: GroupSessionItem) => ReactNode;
}) {
  // 折叠时分组行汇总会话状态，展开后状态回到各自的会话前。
  const collapsedStatus = open ? undefined : summarizeStatus(items.map((item) => item.status));
  // 状态消失时图标还要淡出：退场期间 b 槽沿用上一个状态，不立刻变空。
  const [lastStatus, setLastStatus] = useState<SessionStatus | undefined>(collapsedStatus);
  if (collapsedStatus && collapsedStatus !== lastStatus) setLastStatus(collapsedStatus);
  // 只有用户显式点按开合（非初始挂载、非搜索驱动）才播展开 / 收起动画；
  // 搜索打开或离开搜索时 instant 置位，开合直接落位，下一帧恢复。
  const [wasOpen, setWasOpen] = useState(open);
  const [wasSearching, setWasSearching] = useState(searching);
  const [closing, setClosing] = useState(false);
  const [instant, setInstant] = useState(open || searching);
  if (open !== wasOpen || searching !== wasSearching) {
    const searchChanged = searching !== wasSearching;
    setWasOpen(open);
    setWasSearching(searching);
    if (searching || searchChanged) {
      if (closing) setClosing(false);
      if (!instant) setInstant(true);
    } else {
      if (instant) setInstant(false);
      if (!open) setClosing(true);
      else if (closing) setClosing(false);
    }
  }
  useEffect(() => {
    if (!instant || searching) return;
    const frame = window.requestAnimationFrame(() => setInstant(false));
    return () => window.cancelAnimationFrame(frame);
  }, [instant, searching]);
  // 开合走合成线程（design.md §2.3）：展开在内容挂上之后、收起在卸载之前，都在绘制前起步；
  // 收起时下方项目用 transform 盖上来，动画结束才卸载，卸载的同一次提交里撤掉 transform，位置与终点重合。
  const hostRef = useRef<HTMLDivElement>(null);
  const disclosureRef = useRef<HTMLDivElement>(null);
  const collapseAnchorRef = useRef<number | null>(null);
  const motionRef = useRef<Animation[]>([]);
  const previousOpen = useRef(open);
  useLayoutEffect(() => {
    const before = previousOpen.current;
    previousOpen.current = open;
    // 1. 搜索驱动（instant）时无论 open 变没变都先结算在途动画：开合途中进入搜索，遮盖、透明度、位移都不能留。
    if (instant) {
      settle(motionRef.current);
      motionRef.current = [];
      return;
    }
    if (before === open) return;
    settle(motionRef.current);
    motionRef.current = [];
    const host = hostRef.current;
    const disclosure = disclosureRef.current;
    const content = disclosure?.firstElementChild;
    if (!host || !disclosure || !(content instanceof HTMLElement)) return;
    const height = disclosure.getBoundingClientRect().height;
    const boundary = host.closest(".chat-sidebar__navigation") ?? document.body;
    const followers = followingInView(host, boundary, height);
    if (open) {
      collapseAnchorRef.current = null;
      motionRef.current = slideOpen(host, followers, content, height, motionTiming(host, "open"));
      return;
    }
    // 2. 滚到底或从吸顶行收起时，直接落位并由 keepAt 把标题行留在点击处，不做整段超长列表的位移覆盖。
    const clamped = collapseAnchorRef.current !== null
      || boundary.scrollTop > Math.max(0, boundary.scrollHeight - height - boundary.clientHeight) + 1;
    const animations = clamped ? [] : slideClose(host, followers, content, height, motionTiming(host, "close"));
    motionRef.current = animations;
    if (!animations.length) setClosing(false);
    else void animations[0].finished.then(() => { if (motionRef.current === animations) setClosing(false); }, () => undefined);
  }, [open, instant]);
  useLayoutEffect(() => {
    if (open || closing) return;
    settle(motionRef.current);
    motionRef.current = [];
    const anchor = collapseAnchorRef.current;
    collapseAnchorRef.current = null;
    if (anchor !== null) {
      const row = hostRef.current?.querySelector<HTMLElement>(":scope > .navigation-group__row") ?? null;
      keepAt(row, anchor);
    }
  }, [open, closing]);
  useEffect(() => () => settle(motionRef.current), []);
  // 项目内默认只铺前几条：一个项目攒下几十支会话时，全铺会把侧栏占满。
  // 搜索不做截断——匹配到的行都该在结果里；离开搜索后回到折叠态。
  const [allShown, setAllShown] = useState(false);
  // 只多出 1 条时直接显示：「展开更多（1）」本身也占一行，折起来不省高度，还多一次点击。
  const truncated = !searching && items.length > GROUP_SESSION_LIMIT + 1;
  const visibleItems = useMemo(() => {
    if (!truncated || allShown) return items;
    const head = items.slice(0, GROUP_SESSION_LIMIT);
    // 当前会话落在截断外时顶掉最后一条：列表守住上限，又不至于让人找不到正开着的那支。
    const activeItem = items.find((item) => item.active);
    return activeItem && !head.includes(activeItem)
      ? [...head.slice(0, GROUP_SESSION_LIMIT - 1), activeItem] : head;
  }, [items, truncated, allShown]);
  const openButtonRef = useRef<HTMLButtonElement>(null);
  const hoverTimerRef = useRef<number | null>(null);
  const [hoverCard, setHoverCard] = useState<{ anchor: DOMRect; portalTarget: Element } | null>(null);
  // 提前登记到页面级 scope.meta 协调器，同一批分组合成一次批量查询。
  useScopeMeta({ dimension: groupRef.dimension, value: groupRef.id });
  const defaultLeading = <FolderMark open={open} />;
  const leadingNode = groupView?.renderLeading ? (
    <SafePluginBoundary key={viewOwnerKey ?? "group-leading"} fallback={defaultLeading}>
      <InvokePluginRender
        render={() => groupView.renderLeading?.({ group, open }) ?? defaultLeading}
      />
    </SafePluginBoundary>
  ) : defaultLeading;
  const clearHoverCard = useCallback(() => {
    if (hoverTimerRef.current !== null) {
      window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    setHoverCard(null);
  }, []);
  const scheduleHoverCard = useCallback((pointerType: string) => {
    if (pointerType && pointerType !== "mouse") return;
    if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
    if (hoverTimerRef.current !== null) window.clearTimeout(hoverTimerRef.current);
    hoverTimerRef.current = window.setTimeout(() => {
      hoverTimerRef.current = null;
      const button = openButtonRef.current;
      if (!button || !button.isConnected) return;
      // 仅在真正可见的右键菜单或对话框打开时不叠出浮卡。
      if (button.closest("[data-state='open']") || foregroundOverlay()) return;
      setHoverCard({
        anchor: button.getBoundingClientRect(),
        portalTarget: button.closest(".akashic-chat") ?? document.body,
      });
    }, 240);
  }, []);
  useEffect(() => {
    if (!hoverCard) return;
    const hide = () => clearHoverCard();
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    window.addEventListener("keydown", hide);
    return () => {
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
      window.removeEventListener("keydown", hide);
    };
  }, [hoverCard, clearHoverCard]);
  useEffect(() => () => clearHoverCard(), [clearHoverCard]);

  return <div ref={hostRef} className={`navigation-group${active ? " active" : ""}${open || closing ? " is-open" : ""}`} data-group-key={groupKey(groupRef)}>
    <NavigationRowMenu title={group.label} className="navigation-group__row" actions={[
      { label: "新建对话", icon: <Plus size={18} aria-hidden="true" />, onSelect: onNewChat },
      ...(actions ?? []),
    ]}>
      {/* 搜索时只停用折叠，不禁用按钮：它是这一行唯一的键盘入口，行菜单（含"新建对话"）要靠它 Shift+F10 打开。 */}
      <button ref={openButtonRef} type="button" className="navigation-group__open" data-row-primary=""
        onClick={searching ? undefined : () => {
          clearHoverCard();
          if (open) {
            const host = hostRef.current;
            const row = host?.querySelector<HTMLElement>(":scope > .navigation-group__row") ?? null;
            const stuck = Boolean(host && row && row.getBoundingClientRect().top - host.getBoundingClientRect().top > 1);
            collapseAnchorRef.current = stuck && row ? row.getBoundingClientRect().top : null;
          } else {
            collapseAnchorRef.current = null;
          }
          onToggle();
        }}
        onPointerEnter={(event) => scheduleHoverCard(event.pointerType)}
        onPointerLeave={clearHoverCard}
        onPointerDown={clearHoverCard}
        onContextMenu={clearHoverCard}
        aria-expanded={open} aria-disabled={searching || undefined}>
        <IconSwap state={Boolean(collapsedStatus)} a={leadingNode}
          b={<span className="navigation-group__icon"><SessionStatusMark status={collapsedStatus ?? lastStatus} /></span>} />
        <SessionStatusLabel status={collapsedStatus} />
        <span className="navigation-group__name" data-akashic-private="title"><MarqueeText>{group.label}</MarqueeText></span>
        {/* 仅对尚未迁到 scope.meta 的旧插件挂载 scope.badge；已提供 scope.meta 的同 owner 自动跳过。 */}
        <PluginUiSlot name="scope.badge" scope={{ dimension: groupRef.dimension, value: groupRef.id }} quiet />
      </button>
      {hoverCard ? <GroupHoverCard
        anchor={hoverCard.anchor}
        groupRef={groupRef}
        group={group}
        hasActions={Boolean(actions && actions.length > 0)}
        portalTarget={hoverCard.portalTarget}
        viewOwnerKey={viewOwnerKey}
        groupView={groupView}
      /> : null}
      {/* 桌面端悬停或聚焦项目行时浮现，触屏常驻：无需先展开文件夹即可一步在该项目新建对话。 */}
      <button type="button" className="navigation-section__icon navigation-group__new-chat" aria-label={`在 ${group.label} 中新建对话`}
        data-tip="新建对话" tabIndex={-1} onClick={onNewChat}>
        <Plus size={14} aria-hidden="true" />
      </button>
    </NavigationRowMenu>
    {open || closing ? <div ref={disclosureRef}
      className={`navigation-group__disclosure${open ? " open" : ""}`}
      aria-hidden={!open}
      inert={!open ? true : undefined}>
      <div className="navigation-group__disclosure-inner">
        <nav className="navigation-group__sessions" aria-label={`${group.label} 的对话`}>
          {searching && !items.some((item) => !item.hidden) ? <small className="navigation-group__hint">没有匹配的对话</small> : null}
          {visibleItems.map((session) => renderSession ? <Fragment key={session.id}>{renderSession(session)}</Fragment> : <button key={session.id} type="button"
            className={`group-session ${session.active ? "active" : ""}`}
            hidden={session.hidden || undefined}
            aria-current={session.active ? "true" : undefined}
            aria-busy={pendingSessionId === session.id || undefined}
            title={session.title}
            onClick={() => onSelectSession(session.id)}
            onPointerEnter={() => onPrefetchSession?.(session.id)}
            onFocus={() => onPrefetchSession?.(session.id)}>
            <span className="group-session__title" data-akashic-private="title"><MarqueeText>{session.title}</MarqueeText></span>
            <SessionStatusMark status={session.status} />
          </button>)}
          {/* 截断行跟在最后一条会话后面；展开后原地换成“收起”，位置不动。 */}
          {truncated ? <button type="button" className="group-session group-session--more" aria-expanded={allShown}
            onClick={() => setAllShown((value) => !value)}>
            <ChevronDown size={14} aria-hidden="true" />
            <span>{allShown ? "收起" : `展开更多（${items.length - GROUP_SESSION_LIMIT}）`}</span>
          </button> : null}
        </nav>
      </div>
    </div> : null}
  </div>;
}

type Submit = Parameters<NavigationFormControls["onSubmit"]>[0];

/** 分组对话框外框：标题、错误与按钮归宿主，表单内容由插件挂载；新建时其他插件经 scope.fields 附加设置。 */
export function GroupFormDialog({ request, groups, onClose, onCloseFocus }: {
  request: GroupFormRequest;
  groups: NavigationGroupsState;
  onClose: () => void;
  onCloseFocus?: () => void;
}) {
  const { source, form, group } = request;
  const dimension = source.provider.dimension;
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState("");
  const busyRef = useRef(false);
  const submitRef = useRef<Submit | null>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const fields = useMemo(() => createScopeFields(() => busyRef.current), []);
  // 所属插件换代或撤下后，旧表单不再挂载、不能提交，避免先写入其他插件的附加设置再失败。
  const { version } = usePluginUiCatalogVersion();
  const isLive = () => navigationGroupSources().some((item) => item.key === source.key);
  const live = useMemo(
    () => isLive(),
    [version, source.key], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const extra = useMemo((): { form: NavigationFormControls } => ({ form: {
    onSubmit(submit) {
      submitRef.current = submit;
      return () => { if (submitRef.current === submit) submitRef.current = null; };
    },
    setReady: (value) => setReady(Boolean(value)),
    busy: () => busyRef.current,
    close: () => { if (!busyRef.current) closeRef.current(); },
  } }), []);
  const settle = (value: boolean) => { busyRef.current = value; setBusy(value); };
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const handler = submitRef.current;
    if (!handler || !ready || busyRef.current) return;
    if (!isLive()) {
      setError("这个表单所属的插件已更新或撤下，请关闭后重新打开。");
      return;
    }
    settle(true);
    setError("");
    try {
      const created = await handler(() => fields.values());
      settle(false);
      onClose();
      // 新建表单返回新取值：宿主随即在其中开始新对话。
      if (!group && typeof created === "string" && created) groups.startChat({ dimension, id: created });
    } catch (reason: unknown) {
      settle(false);
      setError(reason instanceof Error ? reason.message : "提交失败");
    } finally {
      // 失败也可能已部分提交（例如插件记下的待确认请求），分组与提示都重读。
      groups.reload();
    }
  };
  return <Dialog open onOpenChange={(open) => { if (!open && !busyRef.current) onClose(); }}>
    <DialogContent className="group-dialog" overlayClassName="group-dialog-overlay" aria-describedby={undefined}
      onCloseAutoFocus={onCloseFocus ? (event) => { event.preventDefault(); onCloseFocus(); } : undefined}>
      <form onSubmit={(event) => void submit(event)}>
        <DialogHeader className="group-dialog__header"><DialogTitle>{form.title}</DialogTitle></DialogHeader>
        {live ? <NavigationGroupMount source={source} renderer={form} extra={extra}
          scope={{ dimension, ...(group ? { value: group.id } : {}) }} refreshToken={busy ? 1 : 0} />
          : <p role="status">这个表单所属的插件已更新或撤下，请关闭后重新打开。</p>}
        {error ? <p className="group-dialog__error" role="alert">{error}</p> : null}
        <DialogFooter className="group-dialog__footer">
          {/* 其他插件的附加设置（例如记忆范围）；没有插件时这里为空，按钮仍靠右。 */}
          {group || !live ? <span /> : <PluginUiSlot name="scope.fields" scope={{ dimension }} fields={fields}
            refreshToken={busy ? 1 : 0} quiet fallback={<span />} />}
          {form.submitLabel && live ? <button type="submit" className="group-dialog__button primary" disabled={!ready || busy}>
            {busy ? "正在提交…" : form.submitLabel}
          </button> : <button type="button" className="group-dialog__button" onClick={onClose}>关闭</button>}
        </DialogFooter>
      </form>
    </DialogContent>
  </Dialog>;
}
