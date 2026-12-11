import { Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Conversation, ConversationContent } from "@/components/ai-elements/conversation";
import { ChatPortalContext, observeChatLayout } from "./chat-layout";
import { DesktopComposer, type ComposerApi, type ComposerFile } from "./desktop-composer";
import { DesktopTimelineMessages } from "./desktop-conversation";
import { useComposerClearance } from "./desktop-chat-view";
import {
  NarrowReadingChrome,
  ReadingReturnButton,
  SessionReadingMemory,
  SurfaceAutoScroll,
  ToggleKeepsPlace,
  TurnRail,
} from "./desktop-auto-scroll";
import { SelectionQuote } from "./selection-quote";
import { ReplyActivityView } from "./message-view";
import { PaperTooltipLayer } from "./paper-tooltip";
import { timelineReplyGroups, timelineToolResults, type ReplyActivity, type TimelineAttachment, type TimelineMessage } from "./message-timeline";
import type { SurfaceSuggestProvider } from "./composer-suggest";
import { ensureStylesheet } from "./mount";
import { WebUiErrorBoundary } from "./webui-error-boundary";

export interface SurfaceTurnAnchor {
  readonly id: string;
  readonly label: string;
}

export interface ConversationSurfaceState {
  /** Adapter-namespaced identity; never interpreted as a Core session ID. */
  readonly id: string;
  readonly messages: TimelineMessage[];
  readonly busy: boolean;
  readonly stopping?: boolean;
  readonly canSend: boolean;
  readonly sendProblem?: string;
  readonly waiting?: string;
  readonly error?: string;
  readonly title: string;
  readonly subtitle?: string;
  readonly navigation?: ReactNode;
  readonly headerActions?: ReactNode;
  readonly emptyState?: ReactNode;
  readonly tools?: ReactNode;
  readonly afterMessages?: ReactNode;
  /** 输入框上方统一状态/审批/队列托盘，由宿主 useComposerClearance 自动预留底部安全距。 */
  readonly aboveComposer?: ReactNode;
  /** 历史向上分页（参考 Alma hdcOlderMeasure）：由宿主在 pre-pend 后同步补偿滚动偏移，确保 0px 跳动。 */
  readonly hasOlder?: boolean;
  readonly loadingOlder?: boolean;
  readonly onLoadOlder?: () => Promise<void>;
  /** 右侧极简轮次标尺（Turn Ruler）。 */
  readonly turns?: readonly SurfaceTurnAnchor[];
  /** 对话内查找栏开关（⌘F）。 */
  readonly findOpen?: boolean;
  readonly onCloseFind?: () => void;
  /** 外部对话面的补全源（如 Codex `$skill`、`/` 命令、`@file`），复用宿主原生建议浮层。 */
  readonly suggestProviders?: readonly SurfaceSuggestProvider[];
  readonly attachmentAccept?: string;
  readonly renderAttachment?: (attachment: TimelineAttachment) => ReactNode;
  readonly send: (text: string, files: ComposerFile[]) => Promise<string | undefined>;
  readonly onSteer?: (text: string) => Promise<boolean>;
  readonly stop?: () => void;
}

const noAction = () => {};
const noTurnAction = async () => {};

/** Presentation-only. The caller owns the transcript, effects and navigation. */
export function mountConversationSurface(host: HTMLElement) {
  ensureStylesheet();
  const frame = document.createElement("div");
  frame.className = "akashic-chat";
  frame.dataset.akashicOwnSelection = "";
  host.replaceChildren(frame);
  // Set CSS breakpoints on this surface without moving the primary chat's portals or keyboard scope.
  const stopLayout = observeChatLayout(frame, false);
  const root = createRoot(frame);
  return {
    update(next: ConversationSurfaceState) {
      root.render(<WebUiErrorBoundary><ChatPortalContext.Provider value={frame}><TooltipProvider><Suspense fallback={null}>
        <ConversationSurface state={next} />
      </Suspense></TooltipProvider></ChatPortalContext.Provider></WebUiErrorBoundary>);
    },
    dispose() { root.unmount(); stopLayout(); frame.remove(); },
  };
}

function ConversationSurface({ state }: { state: ConversationSurfaceState }) {
  const {
    id, messages, busy, stopping = false, canSend, sendProblem = "", waiting, error,
    title, subtitle, navigation, headerActions, emptyState, tools, afterMessages,
    aboveComposer, hasOlder = false, loadingOlder = false, onLoadOlder,
    findOpen = false, onCloseFind, suggestProviders, send, onSteer, stop,
  } = state;
  const [copied, setCopied] = useState("");
  const [localError, setLocalError] = useState("");
  const [findQuery, setFindQuery] = useState("");
  const [findIndex, setFindIndex] = useState(0);
  const [sendNonce, setSendNonce] = useState(0);
  const editor = useRef<ComposerApi>(null);
  const composerWrap = useRef<HTMLDivElement>(null);
  const sectionRef = useRef<HTMLElement>(null);
  const messageElements = useRef(new Map<string, HTMLDivElement>());
  const olderAnchorRef = useRef<{ scrollHeight: number; scrollTop: number; firstId: string } | null>(null);
  useComposerClearance(composerWrap);

  const active = useMemo<ReplyActivity[]>(() => busy && messages.length ? [{
    session_id: id, source: messages.at(-1)!.source, handle: `surface:${id}`, active: true, preview: null,
  }] : [], [busy, id, messages]);
  const grouping = useMemo(() => timelineReplyGroups(messages, active), [messages, active]);
  const toolResults = useMemo(() => timelineToolResults(messages), [messages]);
  const committed = useMemo(() => new Set(messages.map((row) => row.id)), [messages]);
  const onError = (issue: unknown) => setLocalError(issue instanceof Error ? issue.message : String(issue));
  const fresh = id.startsWith("new:") && !busy && messages.length === 0;

  // 向上加载更早历史后，在绘制前同步补偿 scrollTop，确保当前阅读行 0px 跳动。
  const firstMessageId = messages[0]?.id ?? "";
  useLayoutEffect(() => {
    const anchor = olderAnchorRef.current;
    if (!anchor || firstMessageId === anchor.firstId) return;
    olderAnchorRef.current = null;
    const scroller = sectionRef.current?.querySelector<HTMLElement>(".conversation > div")
      ?? sectionRef.current?.querySelector<HTMLElement>(".conversation");
    if (!scroller) return;
    const delta = scroller.scrollHeight - anchor.scrollHeight;
    if (delta > 0) scroller.scrollTop = anchor.scrollTop + delta;
  }, [firstMessageId, messages.length]);

  const handleLoadOlder = async () => {
    if (!onLoadOlder || loadingOlder) return;
    const scroller = sectionRef.current?.querySelector<HTMLElement>(".conversation > div")
      ?? sectionRef.current?.querySelector<HTMLElement>(".conversation");
    if (scroller) {
      olderAnchorRef.current = {
        scrollHeight: scroller.scrollHeight,
        scrollTop: scroller.scrollTop,
        firstId: firstMessageId,
      };
    }
    await onLoadOlder();
  };

  // 会话内查找（⌘F）匹配逻辑
  const findMatches = useMemo(() => {
    const q = findQuery.trim().toLowerCase();
    if (!findOpen || !q) return [] as string[];
    const hits: string[] = [];
    for (const msg of messages) {
      const parts = "parts" in msg.body ? msg.body.parts : [];
      const text = parts.map((p) => ("value" in p && typeof p.value === "string" ? p.value : "text" in p && typeof p.text === "string" ? p.text : "")).join(" ");
      if (text.toLowerCase().includes(q)) hits.push(msg.id);
    }
    return hits;
  }, [findOpen, findQuery, messages]);

  useEffect(() => {
    if (!findOpen || !findMatches.length) return;
    const idx = ((findIndex % findMatches.length) + findMatches.length) % findMatches.length;
    const targetId = findMatches[idx];
    messageElements.current.get(targetId)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [findOpen, findMatches, findIndex]);

  return <main className="chat-shell" style={{ gridTemplateColumns: "minmax(0, 1fr)" }}>
    <section ref={sectionRef} className={`chat-main${fresh ? " is-empty" : ""}`}>
      <header className={`conversation-heading${fresh ? " is-blank" : ""}`}>{navigation}<div className="conversation-heading__stack">
        <h1 title={title}>{title}</h1>{subtitle ? <span className="conversation-heading__surface-subtitle" title={subtitle}>{subtitle}</span> : null}
      </div>{headerActions ? <div className="conversation-heading__actions">{headerActions}</div> : null}</header>
      {findOpen ? (
        <div className="surface-find-bar" role="search" aria-label="对话内查找">
          <input
            type="search"
            autoFocus
            value={findQuery}
            onChange={(e) => { setFindQuery(e.target.value); setFindIndex(0); }}
            onKeyDown={(e) => {
              if (e.key === "Escape") onCloseFind?.();
              else if (e.key === "Enter" && findMatches.length) {
                e.preventDefault();
                setFindIndex((n) => e.shiftKey ? n - 1 : n + 1);
              }
            }}
            placeholder="在当前对话中查找…"
          />
          <span className="surface-find-bar__count">
            {findQuery.trim() ? (findMatches.length ? `${((findIndex % findMatches.length) + findMatches.length) % findMatches.length + 1}/${findMatches.length}` : "0/0") : ""}
          </span>
          <button type="button" onClick={() => setFindIndex((n) => n - 1)} disabled={!findMatches.length} aria-label="上一处">↑</button>
          <button type="button" onClick={() => setFindIndex((n) => n + 1)} disabled={!findMatches.length} aria-label="下一处">↓</button>
          <button type="button" onClick={onCloseFind} aria-label="关闭查找">×</button>
        </div>
      ) : null}
      <Conversation key={id} className="conversation" resize="instant">
        <ConversationContent className={fresh ? "conversation-content empty" : "conversation-content"}>
          {hasOlder && onLoadOlder ? (
            <div className="surface-load-older">
              <button type="button" className="surface-load-older__btn" disabled={loadingOlder} onClick={() => void handleLoadOlder()}>
                {loadingOlder ? "正在读取更早对话…" : "加载更早对话"}
              </button>
            </div>
          ) : null}
          {messages.length ? <DesktopTimelineMessages standalone messages={messages} activities={active} replySynced
            actionsEnabled={false} copiedMessageId={copied} messageElementsRef={messageElements}
            renderAttachment={state.renderAttachment} onCopied={setCopied} onError={onError}
            onEditInput={(text) => editor.current?.insertDraft(text, { append: true })}
            onReply={noAction} onRetry={noTurnAction} onAbandon={noTurnAction} />
            : waiting ? <p className="history-switch-loading" role="status">{waiting}</p>
            : fresh && emptyState ? emptyState : null}
          {active.map((activity) => <ReplyActivityView standalone key={activity.handle} activity={activity}
            processMessages={grouping.active.get(activity.handle)} committed={committed} toolResults={toolResults} onError={onError} />)}
          {afterMessages}
        </ConversationContent>
        <SurfaceAutoScroll sessionId={id} messages={messages} busy={busy} sendNonce={sendNonce} />
        <NarrowReadingChrome />
        <ToggleKeepsPlace />
        <ReadingReturnButton generating={busy} />
        {messages.length ? <SelectionQuote onQuote={(text) => editor.current?.insertDraft(text, { append: true })} /> : null}
        <SessionReadingMemory
          sessionId={id}
          ready={!fresh && messages.length > 0 ? `${messages.length}:${messages[0]?.id ?? ""}` : ""}
        />
        <TurnRail revision={`${id}:${messages.length}:${messages[0]?.id ?? ""}`} />
      </Conversation>
      <div ref={composerWrap} className={`composer-wrap${fresh ? " home" : ""}`}>
        {aboveComposer}
        {sendProblem ? <p className="chat-send-notice" role="status">{sendProblem}</p> : null}
        <DesktopComposer ref={editor} standalone surfaceSuggest={suggestProviders} attachmentAccept={state.attachmentAccept} chatReady canSend={canSend}
          sendProblem={sendProblem} draftKey={id} fresh={fresh} status={busy ? "streaming" : "idle"} stopPending={stopping}
          replyTarget={null} onCancelReply={noAction} onSteer={onSteer} onSend={async (text, files) => {
            setLocalError("");
            setSendNonce((n) => n + 1);
            try { return await send(text, files); } catch (issue) { onError(issue); throw issue; }
          }} onStop={stop ?? noAction} scope={tools} />
        {error || localError ? <p className="error-line" role="alert">{error || localError}</p> : null}
      </div>
      <PaperTooltipLayer />
    </section>
  </main>;
}
