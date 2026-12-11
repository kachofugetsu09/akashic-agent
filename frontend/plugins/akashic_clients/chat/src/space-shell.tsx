/**
 * 空间共享外壳与侧栏原语（@akashic/chat-app-v1）：
 * 让外部空间（如 Herdr）直接挂载在同一套 .akashic-chat 样式根、--chat-* / --ak-* 令牌、
 * 磁吸弹簧侧栏轨道、移动端抽屉过渡与 FLIP 项目树动效之上，确保设计语言单源同步。
 */
import { Menu, Search, X } from "lucide-react";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type RefObject,
} from "react";
import { observeChatLayout } from "./chat-layout";
import { followingInView, motionTiming, settle, slideClose, slideOpen } from "./motion";
import { ensureStylesheet } from "./mount";
import { NewChatIcon } from "./new-chat-icon";
import { useExitPresence } from "./presence";
import { SidebarEdgePull, SidebarExpandButton, SidebarRailResizer } from "./sidebar-rail-controls";
import {
  favouriteRailWidth,
  mapErgonomicRailPx,
  RAIL_ERGO,
  RAIL_SNAP_DEFAULTS,
  recordRailSample,
  useSidebarRail,
  type RailSample,
  type SidebarRailControl,
} from "./use-sidebar-rail";
import type { ShellSpaceItem, ShellSpaceRect } from "./shell-spaces";

const SHORT_COARSE_QUERY = "(max-height: 30rem) and (pointer: coarse)";

function toSpaceRect(node: Element | null | undefined): ShellSpaceRect | undefined {
  if (!node) return undefined;
  const rect = node.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0
    ? { left: rect.left, top: rect.top, width: rect.width, height: rect.height }
    : undefined;
}

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

export interface ChatSpaceShellRenderContext {
  rail: SidebarRailControl;
  compact: boolean;
  drawerOpen: boolean;
  openDrawer: () => void;
  closeDrawer: () => void;
  /** 宽屏收起时渲染 SidebarExpandButton，紧凑/移动端渲染 44px compact-navigation-trigger。 */
  navigationTrigger: ReactNode;
}

export interface ChatSpaceShellProps {
  className?: string;
  sidebarLabel?: string;
  renderSidebar: (ctx: { inDrawer: boolean; closeDrawer: () => void }) => ReactNode;
  children: (ctx: ChatSpaceShellRenderContext) => ReactNode;
}

/** 空间外壳：与 Akashic 主聊天共享同一套 .akashic-chat 样式根、磁吸弹簧侧栏轨道与 820px/横屏矮屏移动抽屉。 */
export function ChatSpaceShell({
  className,
  sidebarLabel = "导航",
  renderSidebar,
  children,
}: ChatSpaceShellProps) {
  ensureStylesheet();
  const rootRef = useRef<HTMLDivElement>(null);
  const bodyRef = useRef<HTMLDivElement>(null);
  const asideRef = useRef<HTMLElement>(null);
  const rail = useSidebarRail(bodyRef);
  const [compact, setCompact] = useState(() => (
    typeof window !== "undefined"
    && (window.innerWidth <= 820 || window.matchMedia(SHORT_COARSE_QUERY).matches)
  ));
  const [drawerOpen, setDrawerOpen] = useState(false);
  const drawer = useExitPresence(drawerOpen, 260);
  const swipeRef = useRef<{ id: number; x0: number; y0: number; locked: boolean } | null>(null);

  // 同步宿主断点属性到空间根，并在离开紧凑断点时自动收起抽屉（对齐 CompactNavigation）。
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const stopLayout = observeChatLayout(root, false);
    const shortCoarse = window.matchMedia(SHORT_COARSE_QUERY);
    const syncCompact = () => {
      const width = root.clientWidth;
      if (width <= 0) return;
      const next = width <= 820 || shortCoarse.matches;
      setCompact(next);
      if (!next) setDrawerOpen(false);
    };
    const ro = new ResizeObserver(syncCompact);
    ro.observe(root);
    shortCoarse.addEventListener("change", syncCompact);
    return () => {
      ro.disconnect();
      shortCoarse.removeEventListener("change", syncCompact);
      stopLayout();
    };
  }, []);

  // Esc 关闭移动端抽屉。
  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented) {
        event.preventDefault();
        setDrawerOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  const openDrawer = useCallback(() => setDrawerOpen(true), []);
  const closeDrawer = useCallback(() => setDrawerOpen(false), []);

  const navigationTrigger = useMemo<ReactNode>(
    () =>
      compact ? (
        <button
          type="button"
          className="compact-navigation-trigger"
          aria-label="打开导航"
          onClick={openDrawer}
        >
          <Menu size={20} aria-hidden="true" />
        </button>
      ) : (
        <SidebarExpandButton rail={rail} />
      ),
    [compact, openDrawer, rail],
  );

  const onDrawerPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!event.isPrimary || event.pointerType === "mouse") return;
    swipeRef.current = { id: event.pointerId, x0: event.clientX, y0: event.clientY, locked: false };
  };
  const onDrawerPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const swipe = swipeRef.current;
    if (!swipe || swipe.id !== event.pointerId) return;
    const dx = event.clientX - swipe.x0;
    const dy = event.clientY - swipe.y0;
    if (!swipe.locked) {
      if (Math.abs(dy) > Math.abs(dx) && Math.abs(dy) > 12) {
        swipeRef.current = null;
        return;
      }
      if (dx < -16) swipe.locked = true;
    }
    if (swipe.locked && dx <= -56) {
      swipeRef.current = null;
      setDrawerOpen(false);
    }
  };
  const onDrawerPointerEnd = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (swipeRef.current?.id === event.pointerId) swipeRef.current = null;
  };

  return (
    <div
      ref={rootRef}
      className="akashic-chat"
      data-akashic-own-selection=""
    >
      <div className={className ? `chat-shell ${className}` : "chat-shell"}>
        <SidebarEdgePull rail={rail} />
        <div
          ref={bodyRef}
          className="chat-shell-body"
          style={rail.style}
          data-rail-collapsed={rail.collapsed || undefined}
        >
          <aside
            ref={asideRef}
            className="chat-sidebar chat-sidebar--entry"
            data-space-region="sidebar"
            aria-label={sidebarLabel}
          >
            {renderSidebar({ inDrawer: false, closeDrawer })}
            <SidebarRailResizer rail={rail} sidebarRef={asideRef} />
          </aside>
          {children({ rail, compact, drawerOpen, openDrawer, closeDrawer, navigationTrigger })}
        </div>

        {compact && drawer.present ? (
          <>
            <div
              className="compact-navigation-overlay"
              data-chat-modal=""
              data-state={drawerOpen ? "open" : "closed"}
              aria-hidden="true"
              onClick={closeDrawer}
            />
            <div
              className="compact-navigation-dialog"
              role="dialog"
              aria-modal="true"
              aria-label={sidebarLabel}
              data-state={drawerOpen ? "open" : "closed"}
              inert={!drawerOpen ? true : undefined}
              onTransitionEnd={drawer.onTransitionEnd}
              onPointerDown={onDrawerPointerDown}
              onPointerMove={onDrawerPointerMove}
              onPointerUp={onDrawerPointerEnd}
              onPointerCancel={onDrawerPointerEnd}
            >
              <aside
                className="chat-sidebar chat-sidebar--entry"
                data-space-region="sidebar"
                aria-label={sidebarLabel}
              >
                {renderSidebar({ inDrawer: true, closeDrawer })}
              </aside>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}

/** 侧栏顶部工具区（与 Akashic DesktopSidebar 共享 --chat-rail-inline 轴线）。 */
export function SidebarToolbar({ children }: { children: ReactNode }) {
  return <div className="chat-sidebar__toolbar">{children}</div>;
}

/** 侧栏 54px 品牌顶卡（共享 .chat-sidebar__brand-row 与 .destination-row 几何与边框）。 */
export function SidebarBrandCard({
  heroRef,
  iconSvg,
  title,
  subtitle,
  trailing,
}: {
  heroRef?: RefObject<HTMLDivElement | null>;
  iconSvg: string;
  title: string;
  subtitle?: string;
  trailing?: ReactNode;
}) {
  return (
    <div ref={heroRef} className="chat-sidebar__brand-row chat-sidebar__brand-row--destination" data-space-hero="">
      <div className="navigation-menu-row destination-row">
        <div className="destination-row__open destination-row__open--static">
          <span
            className="destination-row__avatar"
            aria-hidden="true"
            dangerouslySetInnerHTML={{ __html: iconSvg }}
          />
          <span className="destination-row__copy">
            <span className="destination-row__name"><strong>{title}</strong></span>
            <span className="destination-row__preview" aria-hidden={!subtitle || undefined}>
              {subtitle || "\u00a0"}
            </span>
          </span>
          {trailing}
        </div>
      </div>
    </div>
  );
}

/** 侧栏空间切换格阵（复用 Akashic .chat-space-dock 样式与 3D 翻页几何测量）。 */
export function SidebarSpaceDock({
  activeId,
  items,
  heroRef,
  onActivate,
}: {
  activeId: string;
  items: readonly ShellSpaceItem[];
  heroRef?: RefObject<HTMLElement | null>;
  onActivate: (id: string, geometry: { heroRect?: ShellSpaceRect; tileRect?: ShellSpaceRect }) => void;
}) {
  const dormant = items.filter((item) => item.id !== activeId);
  if (!dormant.length) return null;
  return (
    <nav className="chat-space-dock" aria-label="切换工作空间">
      {dormant.map((item) => (
        <button
          key={item.id}
          type="button"
          className="chat-space-dock__tile"
          data-space-id={item.id}
          data-alert={item.alert || undefined}
          data-live={item.live || undefined}
          title={item.summary ? `${item.label} · ${item.summary}` : item.label}
          aria-label={item.alert ? `${item.label}，有待处理提醒` : `切换至 ${item.label}`}
          onClick={(event) => {
            onActivate(item.id, {
              heroRect: toSpaceRect(heroRef?.current),
              tileRect: toSpaceRect(event.currentTarget.querySelector(".chat-space-dock__icon")),
            });
          }}
        >
          <span
            className="chat-space-dock__icon"
            aria-hidden="true"
            dangerouslySetInnerHTML={{ __html: item.iconSvg }}
          />
          {(item.alert || item.live) && (
            <span
              className={`chat-space-dock__dot${item.alert ? " is-alert" : " is-live"}`}
              aria-hidden="true"
            />
          )}
        </button>
      ))}
    </nav>
  );
}

/** 新会话 + 原地搜索切换行（共享 .chat-sidebar__search-row / .chat-sidebar__search / superellipse 圆角与 44px 触屏热区）。 */
export function SidebarSearchBar({
  open,
  query,
  placeholder = "搜索会话",
  newLabel = "新会话",
  inputRef,
  triggerRef,
  onOpen,
  onClose,
  onChange,
  onNew,
  onSubmitFirst,
}: {
  open: boolean;
  query: string;
  placeholder?: string;
  newLabel?: string;
  inputRef?: RefObject<HTMLInputElement | null>;
  triggerRef?: RefObject<HTMLButtonElement | null>;
  onOpen: () => void;
  onClose: (restoreFocus?: boolean) => void;
  onChange: (value: string) => void;
  onNew: () => void;
  onSubmitFirst?: () => void;
}) {
  const showSearch = open || Boolean(query.trim());
  return (
    <div className="chat-sidebar__search-row">
      {showSearch ? (
        <label
          className="chat-sidebar__search"
          onBlur={(event) => {
            if (!query && !event.currentTarget.contains(event.relatedTarget as Node | null)) onClose(false);
          }}
        >
          <Search size={14} aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            placeholder={placeholder}
            aria-label={placeholder}
            autoFocus
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing) return;
              if (event.key === "Escape") {
                event.preventDefault();
                if (query) onChange("");
                else onClose(true);
              } else if (event.key === "Enter" && onSubmitFirst) {
                event.preventDefault();
                onSubmitFirst();
              }
            }}
          />
          <button
            type="button"
            className="chat-sidebar__search-clear"
            aria-label={query ? "清除搜索" : "收起搜索"}
            title={query ? "清除搜索" : "收起搜索"}
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => {
              if (query) {
                onChange("");
                inputRef?.current?.focus();
              } else {
                onClose(true);
              }
            }}
          >
            <X size={14} aria-hidden="true" />
          </button>
        </label>
      ) : (
        <>
          <button
            type="button"
            className="chat-sidebar__new chat-sidebar__new-row"
            aria-label={newLabel}
            title={newLabel}
            onClick={onNew}
          >
            <NewChatIcon size={16} strokeWidth={1.5} />
            <span>{newLabel}</span>
          </button>
          <button
            ref={triggerRef}
            type="button"
            className="chat-sidebar__search-trigger"
            aria-label={placeholder}
            title={`${placeholder} (⌘K)`}
            onClick={onOpen}
          >
            <Search size={15} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </>
      )}
    </div>
  );
}

/** 侧栏列表滚动面（共享 .chat-sidebar__navigation 与 24px 滚动驱动上下渐隐遮罩）。 */
export function SidebarScrollArea({
  searching,
  hasStickyGroup,
  children,
}: {
  searching?: boolean;
  hasStickyGroup?: boolean;
  children: ReactNode;
}) {
  return (
    <div
      className="chat-sidebar__navigation"
      data-searching={searching || undefined}
      data-has-sticky-group={hasStickyGroup || undefined}
    >
      {children}
    </div>
  );
}

/** 侧栏项目树 FLIP 合成线程展开/收起容器（与 Akashic GroupNavigationRow 使用完全相同的 motion.ts 动画与 .is-motion-cover 遮罩）。 */
export function SidebarDisclosure({
  open,
  instant = false,
  header,
  children,
  className,
}: {
  open: boolean;
  instant?: boolean;
  header: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const [wasOpen, setWasOpen] = useState(open);
  const [closing, setClosing] = useState(false);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (instant) {
      if (closing) setClosing(false);
    } else if (!open) {
      setClosing(true);
    } else if (closing) {
      setClosing(false);
    }
  }
  const hostRef = useRef<HTMLDivElement>(null);
  const disclosureRef = useRef<HTMLDivElement>(null);
  const motionRef = useRef<Animation[]>([]);
  const previousOpen = useRef(open);

  useLayoutEffect(() => {
    const before = previousOpen.current;
    previousOpen.current = open;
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
    if (!host || !disclosure || !(content instanceof HTMLElement)) {
      if (!open) setClosing(false);
      return;
    }
    const height = disclosure.getBoundingClientRect().height;
    const boundary = host.closest(".chat-sidebar__navigation") ?? document.body;
    const followers = followingInView(host, boundary, height);
    if (open) {
      motionRef.current = slideOpen(host, followers, content, height, motionTiming(host, "open"));
      return;
    }
    const clamped = boundary.scrollTop > Math.max(0, boundary.scrollHeight - height - boundary.clientHeight) + 1;
    const animations = clamped ? [] : slideClose(host, followers, content, height, motionTiming(host, "close"));
    motionRef.current = animations;
    if (!animations.length) setClosing(false);
    else void animations[0].finished.then(() => { if (motionRef.current === animations) setClosing(false); }, () => undefined);
  }, [open, instant]);

  useLayoutEffect(() => {
    if (open || closing) return;
    settle(motionRef.current);
    motionRef.current = [];
  }, [open, closing]);

  useEffect(() => () => settle(motionRef.current), []);

  const showChildren = open || closing;
  return (
    <div
      ref={hostRef}
      className={`navigation-group${open || closing ? " is-open" : ""}${className ? ` ${className}` : ""}`}
    >
      {header}
      {showChildren ? (
        <div
          ref={disclosureRef}
          className="navigation-group__disclosure"
          inert={closing ? true : undefined}
          aria-hidden={closing || undefined}
        >
          <div className="navigation-group__disclosure-inner">{children}</div>
        </div>
      ) : null}
    </div>
  );
}

/** 侧栏底部操作栏（共享 .chat-sidebar__footer 与 safe-area-inset-bottom）。 */
export function SidebarFooter({ children }: { children: ReactNode }) {
  return <footer className="chat-sidebar__footer">{children}</footer>;
}

const TOOLS_WIDTH_KEY = "akashic.conversation.tools.width";
const TOOLS_SAMPLES_KEY = "akashic.conversation.tools.samples";

function readToolsWidth(): number | null {
  try {
    const val = Number.parseInt(window.localStorage.getItem(TOOLS_WIDTH_KEY) ?? "", 10);
    return Number.isFinite(val) && val > 0 ? val : null;
  } catch {
    return null;
  }
}

function saveToolsWidth(val: number | null): void {
  try {
    if (val === null) window.localStorage.removeItem(TOOLS_WIDTH_KEY);
    else window.localStorage.setItem(TOOLS_WIDTH_KEY, String(Math.round(val)));
  } catch {
    /* 忽略受限存储 */
  }
}

function readToolsSamples(): RailSample[] {
  try {
    const raw = JSON.parse(window.localStorage.getItem(TOOLS_SAMPLES_KEY) ?? "[]") as unknown;
    if (!Array.isArray(raw)) return [];
    return raw
      .filter((item): item is RailSample => Boolean(item)
        && typeof item === "object"
        && typeof (item as RailSample).widthPx === "number"
        && Number.isFinite((item as RailSample).widthPx)
        && (item as RailSample).widthPx > 0
        && typeof (item as RailSample).at === "number"
        && Number.isFinite((item as RailSample).at))
      .slice(-RAIL_SNAP_DEFAULTS.keep);
  } catch {
    return [];
  }
}

function saveToolsSamples(samples: readonly RailSample[]): void {
  try {
    window.localStorage.setItem(TOOLS_SAMPLES_KEY, JSON.stringify(samples.slice(-RAIL_SNAP_DEFAULTS.keep)));
  } catch {
    /* 忽略受限存储 */
  }
}

export interface WorkbenchSplitterOptions {
  workspaceRef: RefObject<HTMLElement | null>;
  panelRef: RefObject<HTMLElement | null>;
  splitterRef: RefObject<HTMLElement | null>;
  cssVarName?: string;
  minPanelPx?: number;
  minChatPx?: number;
  defaultRatio?: number;
  disabled?: boolean;
  onCollapse?: () => void;
}

/**
 * 右侧工作台人体工学分隔条（与左侧栏共享 RAIL_ERGO 磁吸势阱、Apple 橡皮筋阻尼、甩手收起与临界阻尼弹簧）。
 * 同时共享 akashic.conversation.tools.width / samples 偏好，保证主聊天与 Herdr 右栏手感与宽度完全一致。
 */
export function useWorkbenchSplitter({
  workspaceRef,
  panelRef,
  splitterRef,
  cssVarName = "--conversation-tools-width",
  minPanelPx = 360,
  minChatPx = 420,
  defaultRatio = 0.42,
  disabled = false,
  onCollapse,
}: WorkbenchSplitterOptions) {
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const springRafRef = useRef(0);
  const onCollapseRef = useRef(onCollapse);
  useEffect(() => {
    onCollapseRef.current = onCollapse;
  }, [onCollapse]);

  const cancelSpring = useCallback(() => {
    if (springRafRef.current) {
      window.cancelAnimationFrame(springRafRef.current);
      springRafRef.current = 0;
    }
  }, []);

  useEffect(() => () => {
    dragCleanupRef.current?.();
    dragCleanupRef.current = null;
    cancelSpring();
  }, [cancelSpring]);

  const applyInitialWidth = useCallback(
    (host: HTMLElement) => {
      const hostW = host.getBoundingClientRect().width;
      if (!Number.isFinite(hostW) || hostW <= 0) return;
      const maxWidth = Math.max(minPanelPx, Math.floor(hostW - minChatPx - 1));
      const saved = readToolsWidth();
      const target = saved ?? Math.round(hostW * defaultRatio);
      const clamped = Math.max(minPanelPx, Math.min(maxWidth, target));
      host.style.setProperty(cssVarName, `${clamped}px`);
    },
    [cssVarName, defaultRatio, minChatPx, minPanelPx],
  );

  const springToPx = useCallback(
    (host: HTMLElement, panel: HTMLElement, fromPx: number, targetPx: number, initVelPxS: number, onDone: () => void) => {
      cancelSpring();
      const clearInline = () => {
        host.style.removeProperty("grid-template-columns");
        panel.style.opacity = "";
      };
      if (prefersReducedMotion() || Math.abs(fromPx - targetPx) < 1) {
        clearInline();
        onDone();
        return;
      }
      let pos = fromPx;
      let vel = initVelPxS;
      let lastT = performance.now();
      const step = (now: number) => {
        const dt = Math.min(0.032, Math.max(0.004, (now - lastT) / 1000));
        lastT = now;
        const force = -RAIL_ERGO.springStiffness * (pos - targetPx) - RAIL_ERGO.springDamping * vel;
        vel += force * dt;
        pos += vel * dt;
        if (Math.abs(pos - targetPx) < 0.8 && Math.abs(vel) < 12) {
          springRafRef.current = 0;
          clearInline();
          onDone();
          return;
        }
        const clamped = Math.max(0, pos);
        const opacity = targetPx === 0 ? Math.min(1, clamped / Math.max(24, fromPx)) : 1;
        host.style.gridTemplateColumns = `minmax(26rem, 1fr) 1px ${clamped.toFixed(1)}px`;
        panel.style.opacity = opacity >= 0.999 ? "" : opacity.toFixed(3);
        springRafRef.current = window.requestAnimationFrame(step);
      };
      springRafRef.current = window.requestAnimationFrame(step);
    },
    [cancelSpring],
  );

  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (!event.isPrimary || event.button !== 0 || disabled) return;
      const host = workspaceRef.current;
      const panel = panelRef.current;
      const splitter = splitterRef.current;
      if (!host || !panel || !splitter) return;
      event.preventDefault();
      dragCleanupRef.current?.();
      cancelSpring();
      try { splitter.setPointerCapture(event.pointerId); } catch { /* 合成事件兜底 */ }

      const pointerId = event.pointerId;
      const hostW = host.getBoundingClientRect().width;
      const maxWidth = Math.max(minPanelPx, hostW - minChatPx - 1);
      const defaultPx = Math.max(minPanelPx, Math.min(maxWidth, Math.round(hostW * defaultRatio)));
      const startX = event.clientX;
      const startWidth = panel.getBoundingClientRect().width;
      const storedSamples = readToolsSamples();
      const fav = favouriteRailWidth(storedSamples);
      const snapTarget = fav?.widthPx ?? defaultPx;

      let moved = false;
      let edgePx = startWidth;
      let lastUnclampedPx = startWidth;
      let lastZone: "normal" | "magnetic" | "rubber" | "collapse" = "normal";
      let holding = false;
      let freeFromPx: number | null = null;
      let stillPx = startWidth;
      let dwellTimer = 0;
      const moveSamples: { x: number; t: number }[] = [{ x: startX, t: performance.now() }];

      host.classList.add("is-resizing");

      const applyInline = (w: number, opacity = 1) => {
        edgePx = Math.max(0, w);
        host.style.gridTemplateColumns = `minmax(26rem, 1fr) 1px ${edgePx.toFixed(1)}px`;
        panel.style.opacity = opacity >= 0.999 ? "" : opacity.toFixed(3);
      };

      const onMove = (mEv: PointerEvent) => {
        if (mEv.pointerId !== pointerId) return;
        const dx = startX - mEv.clientX;
        if (!moved && Math.abs(dx) < 2) return;
        moved = true;
        const unclampedPx = startWidth + dx;
        lastUnclampedPx = unclampedPx;
        const now = performance.now();
        moveSamples.push({ x: mEv.clientX, t: now });
        while (moveSamples.length > 2 && now - moveSamples[0].t > 80) moveSamples.shift();

        if (freeFromPx !== null && unclampedPx >= minPanelPx) {
          const finePx = Math.min(maxWidth, Math.max(minPanelPx, snapTarget + (unclampedPx - freeFromPx)));
          lastZone = "normal";
          splitter.removeAttribute("data-collapsing");
          applyInline(finePx, 1);
          return;
        }

        const mapped = mapErgonomicRailPx(unclampedPx, minPanelPx, maxWidth, snapTarget);
        const wasHolding = holding;
        const inLock = mapped.zone === "magnetic" && Math.abs(unclampedPx - snapTarget) <= RAIL_ERGO.detentLockPx;
        holding = inLock;
        lastZone = mapped.zone;
        if (mapped.zone === "magnetic") splitter.setAttribute("data-snapped", "");
        else splitter.removeAttribute("data-snapped");
        if (mapped.zone === "collapse" && onCollapseRef.current) splitter.setAttribute("data-collapsing", "");
        else splitter.removeAttribute("data-collapsing");
        applyInline(mapped.widthPx, onCollapseRef.current ? mapped.opacity : 1);

        if (!inLock) {
          window.clearTimeout(dwellTimer);
          dwellTimer = 0;
          return;
        }
        if (!wasHolding || Math.abs(unclampedPx - stillPx) > 2) {
          stillPx = unclampedPx;
          window.clearTimeout(dwellTimer);
          dwellTimer = window.setTimeout(() => {
            if (!holding) return;
            freeFromPx = unclampedPx;
            holding = false;
            dwellTimer = 0;
            splitter.removeAttribute("data-snapped");
          }, RAIL_SNAP_DEFAULTS.dwellMs);
        }
      };

      let finished = false;
      const finish = (commit: boolean) => {
        if (finished) return;
        finished = true;
        window.clearTimeout(dwellTimer);
        splitter.removeAttribute("data-snapped");
        splitter.removeAttribute("data-collapsing");
        host.classList.remove("is-resizing");
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onCancel);
        splitter.removeEventListener("lostpointercapture", onCancel);
        if (splitter.hasPointerCapture(pointerId)) splitter.releasePointerCapture(pointerId);
        dragCleanupRef.current = null;

        if (!commit || !moved) {
          host.style.removeProperty("grid-template-columns");
          panel.style.opacity = "";
          return;
        }

        const now = performance.now();
        const first = moveSamples[0];
        const last = moveSamples[moveSamples.length - 1];
        // 向右甩手（vx > 0）表示缩小/收起右栏。
        const vx = now - last.t > 80 ? 0 : (last.x - first.x) / Math.max(12, last.t - first.t);
        const flickCollapse = vx > RAIL_ERGO.flickVelocityPxMs && lastUnclampedPx < minPanelPx + 24;

        if (onCollapseRef.current && (lastZone === "collapse" || flickCollapse)) {
          springToPx(host, panel, edgePx, 0, Math.min(-180, -vx * 550), () => {
            onCollapseRef.current?.();
          });
          return;
        }

        if (lastZone === "rubber") {
          springToPx(host, panel, edgePx, minPanelPx, 120, () => {
            host.style.setProperty(cssVarName, `${minPanelPx}px`);
            saveToolsWidth(minPanelPx);
            saveToolsSamples(recordRailSample(storedSamples, minPanelPx, Date.now()));
          });
          return;
        }

        host.style.removeProperty("grid-template-columns");
        panel.style.opacity = "";
        const committed = Math.max(minPanelPx, Math.min(maxWidth, Math.round(edgePx)));
        if (Math.abs(committed - startWidth) >= 2) {
          const hitDefault = !fav && Math.abs(committed - defaultPx) <= RAIL_ERGO.detentLockPx;
          if (hitDefault) {
            host.style.setProperty(cssVarName, `${defaultPx}px`);
            saveToolsWidth(null);
          } else {
            host.style.setProperty(cssVarName, `${committed}px`);
            saveToolsWidth(committed);
          }
          saveToolsSamples(recordRailSample(storedSamples, committed, Date.now()));
        }
      };
      const onUp = (ev: PointerEvent) => { if (ev.pointerId === pointerId) finish(true); };
      const onCancel = (ev?: Event) => {
        if (ev instanceof PointerEvent && ev.pointerId !== pointerId) return;
        finish(false);
      };
      dragCleanupRef.current = () => finish(false);

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onCancel);
      splitter.addEventListener("lostpointercapture", onCancel);
    },
    [cancelSpring, cssVarName, defaultRatio, disabled, minChatPx, minPanelPx, panelRef, splitterRef, springToPx, workspaceRef],
  );

  const onDoubleClick = useCallback(() => {
    const host = workspaceRef.current;
    if (!host) return;
    cancelSpring();
    saveToolsWidth(null);
    applyInitialWidth(host);
  }, [applyInitialWidth, cancelSpring, workspaceRef]);

  const onKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      const host = workspaceRef.current;
      const panel = panelRef.current;
      if (!host || !panel) return;
      event.preventDefault();
      const hostW = host.getBoundingClientRect().width;
      const maxWidth = Math.max(minPanelPx, hostW - minChatPx - 1);
      const cur = panel.getBoundingClientRect().width || Math.round(hostW * defaultRatio);
      const next = Math.max(minPanelPx, Math.min(maxWidth, Math.round(cur + (event.key === "ArrowLeft" ? 16 : -16))));
      host.style.setProperty(cssVarName, `${next}px`);
      saveToolsWidth(next);
    },
    [cssVarName, defaultRatio, minChatPx, minPanelPx, panelRef, workspaceRef],
  );

  return { applyInitialWidth, onPointerDown, onDoubleClick, onKeyDown };
}
