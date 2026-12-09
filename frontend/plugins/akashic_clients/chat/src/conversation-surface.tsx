import { Suspense, useMemo, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Conversation, ConversationContent } from "@/components/ai-elements/conversation";
import { observeChatLayout } from "./chat-layout";
import { DesktopComposer, type ComposerApi, type ComposerFile } from "./desktop-composer";
import { DesktopTimelineMessages } from "./desktop-conversation";
import { useComposerClearance } from "./desktop-chat-view";
import { ReadingReturnButton } from "./desktop-auto-scroll";
import { ReplyActivityView } from "./message-view";
import { PaperTooltipLayer } from "./paper-tooltip";
import { timelineReplyGroups, timelineToolResults, type ReplyActivity, type TimelineAttachment, type TimelineMessage } from "./message-timeline";
import { ensureStylesheet } from "./mount";
import { WebUiErrorBoundary } from "./webui-error-boundary";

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
  readonly attachmentAccept?: string;
  readonly renderAttachment?: (attachment: TimelineAttachment) => ReactNode;
  readonly send: (text: string, files: ComposerFile[]) => Promise<string | undefined>;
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
      root.render(<WebUiErrorBoundary><TooltipProvider><Suspense fallback={null}>
        <ConversationSurface state={next} />
      </Suspense></TooltipProvider></WebUiErrorBoundary>);
    },
    dispose() { root.unmount(); stopLayout(); frame.remove(); },
  };
}

function ConversationSurface({ state }: { state: ConversationSurfaceState }) {
  const { id, messages, busy, stopping = false, canSend, sendProblem = "", waiting, error, title, subtitle, navigation, headerActions, emptyState, tools, afterMessages, send, stop } = state;
  const [copied, setCopied] = useState("");
  const [localError, setLocalError] = useState("");
  const editor = useRef<ComposerApi>(null);
  const composerWrap = useRef<HTMLDivElement>(null);
  const messageElements = useRef(new Map<string, HTMLDivElement>());
  useComposerClearance(composerWrap);
  const active = useMemo<ReplyActivity[]>(() => busy && messages.length ? [{
    session_id: id, source: messages.at(-1)!.source, handle: `surface:${id}`, active: true, preview: null,
  }] : [], [busy, id, messages]);
  const grouping = useMemo(() => timelineReplyGroups(messages, active), [messages, active]);
  const toolResults = useMemo(() => timelineToolResults(messages), [messages]);
  const committed = useMemo(() => new Set(messages.map((row) => row.id)), [messages]);
  const onError = (issue: unknown) => setLocalError(issue instanceof Error ? issue.message : String(issue));
  const fresh = id.startsWith("new:") && !busy && messages.length === 0;
  return <main className="chat-shell" style={{ gridTemplateColumns: "minmax(0, 1fr)" }}>
    <section className={`chat-main${fresh ? " is-empty" : ""}`}>
      <header className={`conversation-heading${fresh ? " is-blank" : ""}`}>{navigation}<div className="conversation-heading__stack">
        <h1 title={title}>{title}</h1>{subtitle ? <span className="conversation-heading__surface-subtitle" title={subtitle}>{subtitle}</span> : null}
      </div>{headerActions ? <div className="conversation-heading__actions">{headerActions}</div> : null}</header>
      <Conversation key={id} className="conversation" resize="instant">
        <ConversationContent className={fresh ? "conversation-content empty" : "conversation-content"}>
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
        <ReadingReturnButton generating={busy} />
      </Conversation>
      <div ref={composerWrap} className={`composer-wrap${fresh ? " home" : ""}`}>
        {sendProblem ? <p className="chat-send-notice" role="status">{sendProblem}</p> : null}
        <DesktopComposer ref={editor} standalone attachmentAccept={state.attachmentAccept} chatReady canSend={canSend}
          sendProblem={sendProblem} draftKey={id} fresh={fresh} status={busy ? "streaming" : "idle"} stopPending={stopping}
          replyTarget={null} onCancelReply={noAction} onSend={async (text, files) => {
            setLocalError("");
            try { return await send(text, files); } catch (issue) { onError(issue); throw issue; }
          }} onStop={stop ?? noAction} scope={tools} />
        {error || localError ? <p className="error-line" role="alert">{error || localError}</p> : null}
      </div>
      <PaperTooltipLayer />
    </section>
  </main>;
}
