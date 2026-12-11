// 聊天的唯一入口：conversation_ui 把聊天挂进外壳页面（ADR 0126），经 link 收发宿主事件；React 与运行时都用外壳那一份。
import { Suspense } from "react";
import { createRoot } from "react-dom/client";
import { TooltipProvider } from "@/components/ui/tooltip";
import { setAssistantName } from "./assistant-name";
import { connectHost, setKeyScope, type ChatHandle, type ChatHostLink } from "./chat-host";
import { observeChatLayout } from "./chat-layout";
import { exposeChatRuntime } from "./chat-ui-runtime";
import { setHeaderActions } from "./header-actions";
import { DesktopChatApp } from "./desktop-chat-app";
import { warmMessageRenderer } from "./message-view";
import { notifyShown } from "./plugin-ui-runtime";
import { setShellRailActions } from "./shell-rail-actions";
import { setShellSpaces } from "./shell-spaces";
import { receiveWorkbenchQuote, setWorkbenchIntents } from "./shell-workbench";
import { setPageBuild } from "./use-desktop-chat-controller";
import { WebUiErrorBoundary } from "./webui-error-boundary";

export type { ChatHandle, ChatHostLink } from "./chat-host";
export { mountConversationSurface, type ConversationSurfaceState, type SurfaceTurnAnchor } from "./conversation-surface";
export type { SurfaceSuggestProvider } from "./composer-suggest";
export {
  ModelCapsulePicker,
  ModelPickerBody,
  EFFORT_LABELS,
  compatibleEffort,
  type ChatModelRuntime,
  type ModelCapsulePickerProps,
  type ModelPickerBodyProps,
} from "./model-capsule-picker";
export {
  useSidebarRail,
  RAIL_ERGO,
  RAIL_SNAP_DEFAULTS,
  mapErgonomicRailPx,
  favouriteRailWidth,
  recordRailSample,
  SIDEBAR_RAIL_MIN_REM,
  SIDEBAR_RAIL_MAX_REM,
  SIDEBAR_RAIL_STEP_REM,
  type SidebarRailControl,
  type RailSample,
  type RailSnapTuning,
  type RailDragZone,
} from "./use-sidebar-rail";
export {
  SidebarRailResizer,
  SidebarEdgePull,
  SidebarExpandButton,
} from "./sidebar-rail-controls";
export { observeChatLayout, type ChatLayout } from "./chat-layout";
export { useExitPresence, type ExitPresence } from "./presence";
export {
  followingInView,
  motionTiming,
  slideOpen,
  slideClose,
  settle,
  type MotionPhase,
} from "./motion";
export { NewChatIcon } from "./new-chat-icon";
export {
  SessionStatusMark,
  SessionStatusLabel,
  type SessionStatus,
} from "./session-status-mark";
export {
  NavigationRowMenu,
  type NavigationRowAction,
} from "./navigation-row-menu";
export { MarqueeText } from "./marquee-text";
export {
  ChatSpaceShell,
  SidebarToolbar,
  SidebarBrandCard,
  SidebarSpaceDock,
  SidebarSearchBar,
  SidebarScrollArea,
  SidebarDisclosure,
  SidebarFooter,
  SpaceHeaderActions,
  useWorkbenchSplitter,
  type ChatSpaceShellProps,
  type ChatSpaceShellRenderContext,
  type SpaceHeaderActionItem,
  type WorkbenchSplitterOptions,
} from "./space-shell";

export interface MountedChat extends ChatHandle {
  dispose(): void;
}

// 发布构建时替换为本次产物的版本（vite.config.ts 的 stampChatBuild），用来发现服务端已换了前端；夹具页面不替换，不做版本核对。
const MODULE_BUILD = "__AKASHIC_CHAT_BUILD__";

// 样式与本模块同目录发布；同一文档只插一次。开发服务器经模块注入样式，没有这份文件。
export function ensureStylesheet(): void {
  if (import.meta.env.DEV) return;
  const stylesheet = new URL(/* @vite-ignore */ "./chat-app.css", import.meta.url);
  stylesheet.search = new URL(import.meta.url).search;
  const href = stylesheet.href;
  if ([...document.querySelectorAll<HTMLLinkElement>("link[rel=stylesheet]")].some((link) => link.href === href)) return;
  const link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = href;
  document.head.append(link);
}

// 宿主到聊天的句柄：外壳与工具区的状态只经这里进入聊天。
function chatHandle(frame: HTMLElement): ChatHandle {
  return {
    setRailActions: setShellRailActions,
    setHeaderActions,
    setWorkbenchIntents,
    setSpaces: setShellSpaces,
    setAssistantName,
    quote(quote) {
      if (typeof quote === "object" && quote !== null) receiveWorkbenchQuote(quote as Record<string, unknown>);
    },
    shown: notifyShown,
    headerActionTarget: (id) => frame.querySelector<HTMLElement>(`button[data-header-action="${CSS.escape(id)}"]`)
      ?? frame.querySelector<HTMLElement>(".conversation-heading__more"),
  };
}

// 页面首字节晚于这个时长就按慢链路处理；浏览器对本机与局域网地址不估网速（navigator.connection 恒为 4g）。
const SLOW_LINK_TTFB_MS = 400;
const SLOW_LINK_WARM_DELAY_MS = 30_000;

function slowLink(): boolean {
  const navigation = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming | undefined;
  return !!navigation && navigation.responseStart - navigation.requestStart > SLOW_LINK_TTFB_MS;
}

export function mountChat(host: HTMLElement, link: ChatHostLink): MountedChat {
  // 1. 样式、版本与公开运行时先就位，聊天插件模块随后才会加载。
  ensureStylesheet();
  if (!MODULE_BUILD.startsWith("__")) setPageBuild(MODULE_BUILD);
  exposeChatRuntime();
  // 2. 聊天根节点承载布局、按键范围与弹层。
  const title = document.title;
  const frame = document.createElement("div");
  frame.className = "akashic-chat";
  // 聊天自己画选区（styles.css 的 scoped ::selection），外壳的通用选区规则跳过这棵子树。
  frame.dataset.akashicOwnSelection = "";
  host.replaceChildren(frame);
  const disconnect = connectHost(link);
  const stopLayout = observeChatLayout(frame);
  const stopKeys = setKeyScope(frame);
  // 3. 宿主投影（底栏动作、标题行动作与工作台意图）是模块级状态，上一次挂载可能留下：每次挂载从空开始，卸载时撤回。
  const handle = chatHandle(frame);
  const clearProjection = () => {
    handle.setRailActions([]);
    handle.setHeaderActions([]);
    handle.setWorkbenchIntents([]);
    handle.setSpaces?.(null);
  };
  clearProjection();
  // 4. 渲染应用。
  const root = createRoot(frame);
  root.render(
    <WebUiErrorBoundary>
      <TooltipProvider>
        <Suspense fallback={<div className="webui-entry-loading">正在载入界面…</div>}>
          <DesktopChatApp />
        </Suspense>
      </TooltipProvider>
    </WebUiErrorBoundary>,
  );
  // 5. 空闲预热富文本渲染分块(见 message-view.tsx 的 warmMessageRenderer),
  // 首个含代码/数学的会话不再在切换关键路径上等这份下载与求值。
  // rIC 加 timeout 兜底：挂载繁忙期一直抢不到空闲时，超时后仍强制预热，
  // 否则挂载完立刻切换会话的用户仍要在关键路径上付整笔加载。
  // 5s 取值压在慢网启动 ready（limited 档实测约 3.8s）之后：更早的强制预热会
  // 在启动关键路径上抢带宽与主线程（3s 档实测 limited warm ready +72ms）。
  // 不支持 rIC 的环境用同一时长的 setTimeout 兜底；调度与取消按同一套 API 配对，
  // 不拿 clearTimeout 去清 idle id（两套 id 命名空间，误清会伤到别的定时器）。
  // 慢链路（页面首字节晚于 SLOW_LINK_TTFB_MS）上挂载时插件模块与首屏读取还在排队，这份 300KB 分块会占掉连接与带宽，
  // 先等 SLOW_LINK_WARM_DELAY_MS 再进空闲预热；当前会话真要渲染富文本时照常按需加载。
  const WARMUP_TIMEOUT_MS = 5000;
  const useIdle = typeof window.requestIdleCallback === "function" && typeof window.cancelIdleCallback === "function";
  let idle = 0;
  const scheduleWarmup = () => {
    idle = useIdle
      ? window.requestIdleCallback(warmMessageRenderer, { timeout: WARMUP_TIMEOUT_MS })
      : window.setTimeout(warmMessageRenderer, WARMUP_TIMEOUT_MS);
  };
  let delay = 0;
  if (slowLink()) delay = window.setTimeout(scheduleWarmup, SLOW_LINK_WARM_DELAY_MS);
  else scheduleWarmup();
  const cancelWarmup = () => {
    window.clearTimeout(delay);
    if (useIdle) window.cancelIdleCallback(idle);
    else window.clearTimeout(idle);
  };
  return {
    ...handle,
    dispose() {
      cancelWarmup();
      clearProjection();
      root.unmount();
      stopKeys();
      stopLayout();
      disconnect();
      frame.remove();
      document.title = title;
    },
  };
}
