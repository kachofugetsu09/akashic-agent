import { ArrowDown } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { useStickToBottomContext } from "use-stick-to-bottom";

import type { ChatMessage } from "./chat-message";
import { MarqueeText } from "./marquee-text";
import type { StreamProjectionStore } from "./stream-projection";
import { isGeneratingChatStatus, type ChatStatus } from "./web-chat-status";
import { chatLayout, subscribeChatLayout } from "./chat-layout";
import type { ReplyActivity, TimelineMessage } from "./message-timeline";
import { useExitPresence } from "./presence";

// 每个滚动容器对应当前锚定回合的释放函数；点击「回到底部 / 还在生成」时解除锁定。
const turnAnchorReleasers = new WeakMap<HTMLElement, () => void>();

export function DesktopAutoScroll({
  sessionId,
  messages,
  status,
  streamStore,
  timelineMessages,
  replyActivities,
}: {
  sessionId: string;
  messages: ChatMessage[];
  status: ChatStatus;
  streamStore: StreamProjectionStore<ChatMessage>;
  timelineMessages: TimelineMessage[];
  replyActivities: ReplyActivity[];
}) {
  const { contentRef, escapedFromLock, isAtBottom, scrollRef, scrollToBottom, stopScroll } = useStickToBottomContext();
  const lastMessageCountRef = useRef(messages.length);
  const anchoredAnswerRef = useRef("");
  const turnAnchoredRef = useRef(false);
  const baselineLastMessage = messages.at(-1);
  const baselineLastMessageId = baselineLastMessage?.id;
  const subscribe = useCallback(
    (listener: () => void) => baselineLastMessageId
      ? streamStore.subscribe(baselineLastMessageId, listener)
      : () => {},
    [baselineLastMessageId, streamStore],
  );
  const getSnapshot = useCallback(
    () => baselineLastMessage
      ? streamStore.read(baselineLastMessage.id, baselineLastMessage)
      : undefined,
    [baselineLastMessage, streamStore],
  );
  const lastMessage = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
  const lastBlock = lastMessage?.blocks.at(-1);
  const scrollKey = [
    messages.length,
    lastMessage?.id ?? "",
    lastMessage?.content.length ?? 0,
    lastMessage?.blocks.length ?? 0,
    lastBlock && lastBlock.kind !== "tool" ? lastBlock.content.length : "",
    timelineMessages.at(-1)?.id ?? "",
    ...replyActivities.map((item) => `${item.handle}:${item.preview?.message_id}:${item.preview?.text.length}:${item.preview?.thinking.length}`),
  ].join(":");
  const lastMessageRole = lastMessage?.role;

  // 必要 effect：登记当前滚动容器的锚定释放函数（纯外部映射同步）
  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const release = () => {
      turnAnchoredRef.current = false;
      delete scroller.dataset.turnAnchored;
    };
    turnAnchorReleasers.set(scroller, release);
    return () => {
      if (turnAnchorReleasers.get(scroller) === release) turnAnchorReleasers.delete(scroller);
      delete scroller.dataset.turnAnchored;
    };
  }, [scrollRef]);

  // 必要 effect：新用户消息发出时把用户消息锚定在阅读区顶缘且后续不自动跟随；其余贴底状态下跟随到底部
  useEffect(() => {
    const hasNewUserMessage = messages.length > lastMessageCountRef.current && lastMessageRole === "user";
    lastMessageCountRef.current = messages.length;

    if (hasNewUserMessage) {
      const scroller = scrollRef.current;
      const content = contentRef.current;
      if (scroller && content) {
        scroller.closest(".chat-main")?.classList.remove("is-reading");
        holdTurnRoom(scroller, content);
        turnAnchoredRef.current = true;
        scroller.dataset.turnAnchored = "true";
        stopScroll();
        const start = latestTurnStart(scroller);
        if (start) {
          const key = start.dataset.messageId ?? "";
          if (key) anchoredAnswerRef.current = key;
          const targetTop = Math.max(0, scroller.scrollTop + offsetToReadingTop(scroller, start));
          if (Math.abs(targetTop - scroller.scrollTop) > 1) {
            const reduce = media("(prefers-reduced-motion: reduce)").matches;
            scroller.scrollTo({ top: targetTop, behavior: reduce ? "auto" : "smooth" });
          }
        }
      }
      return;
    }

    if (turnAnchoredRef.current || scrollRef.current?.dataset.turnAnchored === "true") return;

    if (isAtBottom && !escapedFromLock) {
      void scrollToBottom({ animation: "instant", ignoreEscapes: false });
    }
  }, [contentRef, escapedFromLock, isAtBottom, lastMessageRole, messages.length, scrollKey, scrollRef, status, scrollToBottom, stopScroll]);

  // 必要 effect：锚定回合期间阻止 use-stick-to-bottom 因平滑向下滚动重新锁回贴底跟随
  useLayoutEffect(() => {
    if ((turnAnchoredRef.current || scrollRef.current?.dataset.turnAnchored === "true") && (isAtBottom || !escapedFromLock)) stopScroll();
  }, [escapedFromLock, isAtBottom, scrollRef, stopScroll]);

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    let timer = 0;
    const onScroll = () => {
      if (!turnAnchoredRef.current) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        timer = 0;
        if (turnAnchoredRef.current) stopScroll();
      }, 1);
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.clearTimeout(timer);
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [scrollRef, stopScroll]);

  // 必要 effect：换会话或提问已全部移除时撤掉留白；首条消息获配 ID 不算换会话。
  const roomSessionRef = useRef(sessionId);
  useLayoutEffect(() => {
    const previous = roomSessionRef.current;
    roomSessionRef.current = sessionId;
    const content = contentRef.current;
    const scroller = scrollRef.current;
    if (previous && previous !== sessionId) {
      turnAnchoredRef.current = false;
      anchoredAnswerRef.current = "";
      if (scroller) delete scroller.dataset.turnAnchored;
    }
    if (content?.style.minHeight && ((previous && previous !== sessionId) || !latestTurnStart(content))) {
      content.style.minHeight = "";
    }
  }, [contentRef, scrollRef, sessionId, messages.length, timelineMessages.length, replyActivities.length]);

  // 必要 effect：视口尺寸、标题栏收放或上方折叠变化时实时校准留白，避免上方收起后底部留下大片无效空白
  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!scroller || !content) return;
    let frame = 0;
    const sync = () => {
      frame = 0;
      if (content.style.minHeight) holdTurnRoom(scroller, content);
    };
    const schedule = () => {
      if (content.style.minHeight && !frame) frame = window.requestAnimationFrame(sync);
    };
    const resizeObserver = new ResizeObserver(schedule);
    resizeObserver.observe(scroller);
    resizeObserver.observe(content);
    const contentMutation = new MutationObserver(schedule);
    contentMutation.observe(content, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["open", "aria-expanded", "data-state", "hidden", "class"],
    });
    const main = scroller.closest(".chat-main");
    const heading = main?.querySelector(".conversation-heading");
    const mainMutation = main ? new MutationObserver(schedule) : null;
    mainMutation?.observe(main!, { attributes: true, attributeFilter: ["class"] });
    content.addEventListener("transitionend", schedule);
    heading?.addEventListener("transitionend", schedule);
    return () => {
      window.cancelAnimationFrame(frame);
      resizeObserver.disconnect();
      contentMutation.disconnect();
      mainMutation?.disconnect();
      content.removeEventListener("transitionend", schedule);
      heading?.removeEventListener("transitionend", schedule);
    };
  }, [contentRef, scrollRef]);

  const generating = isGeneratingChatStatus(status);
  const followingRef = useRef(false);
  // 必要 effect：把贴底状态同步给滚动监听；用户已经读过回答开头后自己滚开，这条回答不再接管
  useEffect(() => {
    followingRef.current = isAtBottom && !escapedFromLock && !turnAnchoredRef.current;
    const scroller = scrollRef.current;
    const answer = scroller && generating && escapedFromLock ? currentAnswer(scroller) : undefined;
    if (scroller && answer && offsetToReadingTop(scroller, answer.element) <= 0) anchoredAnswerRef.current = answer.key;
  }, [escapedFromLock, generating, isAtBottom, scrollRef]);

  // 必要 effect：长回答在贴底跟随中把停靠点顶到阅读区顶缘时停下，读者从开头读起。
  // 正文由逐字动画长出、不经过 React 状态，只能在跟随产生的滚动里检查。
  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller || !generating) return;
    const onScroll = () => {
      if (turnAnchoredRef.current) return;
      const answer = anchorableAnswer(scroller, anchoredAnswerRef.current);
      if (!answer || !followingRef.current) return;
      anchoredAnswerRef.current = answer.key;
      stopScroll();
      scroller.scrollTop += answer.offset;
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => scroller.removeEventListener("scroll", onScroll);
  }, [generating, scrollRef, stopScroll]);

  return null;
}

/**
 * 供外部空间（如 Herdr）经 ConversationSurface 复用的同源回合锚定与自动滚动：
 * 与主聊天 DesktopAutoScroll 共用同一套 holdTurnRoom / offsetToReadingTop / turnAnchorReleasers，
 * 保证发出用户输入后立刻将本轮提问平滑锚定至阅读区顶缘、下方预留整屏留白供 AI 回复自然长出。
 */
export function SurfaceAutoScroll({
  sessionId,
  messages,
  busy,
  sendNonce = 0,
}: {
  sessionId: string;
  messages: TimelineMessage[];
  busy: boolean;
  sendNonce?: number;
}) {
  const { contentRef, escapedFromLock, isAtBottom, scrollRef, scrollToBottom, stopScroll } = useStickToBottomContext();
  const latestUserInputId = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i];
      if (m.body.kind === "input" && m.actor === "user") return m.id;
    }
    return "";
  })();
  const lastSessionRef = useRef(sessionId);
  const lastUserIdRef = useRef(latestUserInputId);
  const lastSendNonceRef = useRef(sendNonce);
  const pendingSendRef = useRef(false);
  const anchoredAnswerRef = useRef("");
  const turnAnchoredRef = useRef(false);

  const lastMessage = messages.at(-1);
  const lastPartsLen = lastMessage && "parts" in lastMessage.body ? lastMessage.body.parts.length : 0;
  const lastPart = lastMessage && "parts" in lastMessage.body ? lastMessage.body.parts.at(-1) : undefined;
  const lastTextLen = lastPart && "text" in lastPart && typeof lastPart.text === "string"
    ? lastPart.text.length
    : lastPart && "value" in lastPart && typeof lastPart.value === "string"
      ? lastPart.value.length
      : 0;
  const scrollKey = `${messages.length}:${lastMessage?.id ?? ""}:${lastPartsLen}:${lastTextLen}:${busy ? 1 : 0}`;

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const release = () => {
      turnAnchoredRef.current = false;
      delete scroller.dataset.turnAnchored;
    };
    turnAnchorReleasers.set(scroller, release);
    return () => {
      if (turnAnchorReleasers.get(scroller) === release) turnAnchorReleasers.delete(scroller);
      delete scroller.dataset.turnAnchored;
    };
  }, [scrollRef]);

  useEffect(() => {
    const sessionChanged = lastSessionRef.current !== sessionId;
    if (sessionChanged) {
      lastSessionRef.current = sessionId;
      lastUserIdRef.current = latestUserInputId;
      lastSendNonceRef.current = sendNonce;
      pendingSendRef.current = false;
      turnAnchoredRef.current = false;
      anchoredAnswerRef.current = "";
      const scroller = scrollRef.current;
      const content = contentRef.current;
      if (scroller) delete scroller.dataset.turnAnchored;
      if (content?.style.minHeight) content.style.minHeight = "";
      return;
    }

    if (sendNonce !== lastSendNonceRef.current) {
      lastSendNonceRef.current = sendNonce;
      pendingSendRef.current = true;
    }

    const userChanged = Boolean(latestUserInputId) && latestUserInputId !== lastUserIdRef.current;
    // 只有非初次空→有加载（已有历史或用户刚点击发送）才判定为新一轮发送；
    // 首屏刚从空载入历史记录时交给 SessionReadingMemory 恢复定位，不重复触发平滑滚动。
    const hadBaseline = Boolean(lastUserIdRef.current);
    const shouldAnchorNewTurn = (userChanged && (hadBaseline || pendingSendRef.current))
      || (pendingSendRef.current && Boolean(latestUserInputId));

    if (userChanged) lastUserIdRef.current = latestUserInputId;

    if (shouldAnchorNewTurn) {
      pendingSendRef.current = false;
      const scroller = scrollRef.current;
      const content = contentRef.current;
      if (scroller && content) {
        scroller.closest(".chat-main")?.classList.remove("is-reading");
        holdTurnRoom(scroller, content);
        turnAnchoredRef.current = true;
        scroller.dataset.turnAnchored = "true";
        stopScroll();
        const start = latestTurnStart(scroller);
        if (start) {
          const key = start.dataset.messageId ?? "";
          if (key) anchoredAnswerRef.current = key;
          const targetTop = Math.max(0, scroller.scrollTop + offsetToReadingTop(scroller, start));
          if (Math.abs(targetTop - scroller.scrollTop) > 1) {
            const reduce = media("(prefers-reduced-motion: reduce)").matches;
            scroller.scrollTo({ top: targetTop, behavior: reduce ? "auto" : "smooth" });
          }
        }
      }
      return;
    }

    if (turnAnchoredRef.current || scrollRef.current?.dataset.turnAnchored === "true") return;

    if (isAtBottom && !escapedFromLock) {
      void scrollToBottom({ animation: "instant", ignoreEscapes: false });
    }
  }, [contentRef, escapedFromLock, isAtBottom, latestUserInputId, scrollKey, scrollRef, sendNonce, sessionId, scrollToBottom, stopScroll]);

  useLayoutEffect(() => {
    if ((turnAnchoredRef.current || scrollRef.current?.dataset.turnAnchored === "true") && (isAtBottom || !escapedFromLock)) stopScroll();
  }, [escapedFromLock, isAtBottom, scrollRef, stopScroll]);

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    let timer = 0;
    const onScroll = () => {
      if (!turnAnchoredRef.current) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        timer = 0;
        if (turnAnchoredRef.current) stopScroll();
      }, 1);
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.clearTimeout(timer);
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [scrollRef, stopScroll]);

  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!scroller || !content) return;
    let frame = 0;
    const sync = () => {
      frame = 0;
      if (content.style.minHeight) holdTurnRoom(scroller, content);
    };
    const schedule = () => {
      if (content.style.minHeight && !frame) frame = window.requestAnimationFrame(sync);
    };
    const resizeObserver = new ResizeObserver(schedule);
    resizeObserver.observe(scroller);
    resizeObserver.observe(content);
    const contentMutation = new MutationObserver(schedule);
    contentMutation.observe(content, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["open", "aria-expanded", "data-state", "hidden", "class"],
    });
    const main = scroller.closest(".chat-main");
    const heading = main?.querySelector(".conversation-heading");
    const mainMutation = main ? new MutationObserver(schedule) : null;
    mainMutation?.observe(main!, { attributes: true, attributeFilter: ["class"] });
    content.addEventListener("transitionend", schedule);
    heading?.addEventListener("transitionend", schedule);
    return () => {
      window.cancelAnimationFrame(frame);
      resizeObserver.disconnect();
      contentMutation.disconnect();
      mainMutation?.disconnect();
      content.removeEventListener("transitionend", schedule);
      heading?.removeEventListener("transitionend", schedule);
    };
  }, [contentRef, scrollRef]);

  const followingRef = useRef(false);
  useEffect(() => {
    followingRef.current = isAtBottom && !escapedFromLock && !turnAnchoredRef.current;
    const scroller = scrollRef.current;
    const answer = scroller && busy && escapedFromLock ? currentAnswer(scroller) : undefined;
    if (scroller && answer && offsetToReadingTop(scroller, answer.element) <= 0) anchoredAnswerRef.current = answer.key;
  }, [busy, escapedFromLock, isAtBottom, scrollRef]);

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller || !busy) return;
    const onScroll = () => {
      if (turnAnchoredRef.current) return;
      const answer = anchorableAnswer(scroller, anchoredAnswerRef.current);
      if (!answer || !followingRef.current) return;
      anchoredAnswerRef.current = answer.key;
      stopScroll();
      scroller.scrollTop += answer.offset;
    };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => scroller.removeEventListener("scroll", onScroll);
  }, [busy, scrollRef, stopScroll]);

  return null;
}

// MediaQueryList 的 matches 是实时的；每个滚动帧重新 matchMedia 会重复解析查询，这里只建一次。
const mediaLists = new Map<string, MediaQueryList>();
function media(query: string): MediaQueryList {
  let list = mediaLists.get(query);
  if (!list) {
    list = window.matchMedia(query);
    mediaLists.set(query, list);
  }
  return list;
}

// 浮在滚动区上方的标题栏会遮住内容顶部；返回被遮挡的高度加 8px 呼吸。
// 窄屏收放标题栏有过渡动画，同步参考 CSS 的 --heading-cover 目标值，避免首帧读到过渡中高度。
function readingTopInset(scroller: HTMLElement): number {
  const main = scroller.closest(".chat-main");
  const heading = main?.querySelector<HTMLElement>(".conversation-heading");
  const geomCovered = heading ? heading.getBoundingClientRect().bottom - scroller.getBoundingClientRect().top : 0;
  const cssCovered = main ? parseFloat(getComputedStyle(main).getPropertyValue("--heading-cover")) || 0 : 0;
  return Math.max(0, geomCovered, cssCovered) + 8;
}

// 元素顶部需要滚动多少才能停在阅读区顶缘。
function offsetToReadingTop(scroller: HTMLElement, element: HTMLElement): number {
  return element.getBoundingClientRect().top - scroller.getBoundingClientRect().top - readingTopInset(scroller);
}

// 跟随停在哪里：统一停在本轮提问，问题与回答开头同屏；仅在会话没有提问行时退回回答起点。
function currentAnswer(scroller: HTMLElement) {
  const element = latestTurnStart(scroller)
    ?? Array.from(scroller.querySelectorAll<HTMLElement>(".reply-activity, .web-message-anchor.streaming")).at(-1);
  const key = element?.dataset.messageId ?? element?.dataset.replyHandle ?? "";
  return element && key ? { element, key } : undefined;
}

// 正在生成的回答一旦把停靠点顶到阅读区顶缘，就返回它的身份与回退距离。
function anchorableAnswer(scroller: HTMLElement, anchored: string) {
  const answer = currentAnswer(scroller);
  if (!answer || answer.key === anchored) return null;
  const offset = offsetToReadingTop(scroller, answer.element);
  // 留白把提问停在顶缘时偏移是 0 到 1px 的小数，也算到达；否则要等写满后多跟一行再退回来。
  return offset <= 1 ? { key: answer.key, offset: Math.min(0, offset) } : null;
}

// 每一轮提问的锚点；"最新一轮"按钮与提问目录共用。
const TURN_START = ".web-message-anchor.timeline-input, .web-message-anchor.user";

function latestTurnStart(scroller: HTMLElement): HTMLElement | undefined {
  return Array.from(scroller.querySelectorAll<HTMLElement>(TURN_START)).at(-1);
}

function lastVisibleContentElement(content: HTMLElement): HTMLElement | null {
  for (let node = content.lastElementChild; node; node = node.previousElementSibling) {
    if (node instanceof HTMLElement && !node.hidden && node.getBoundingClientRect().height > 0) {
      return node;
    }
  }
  return null;
}

function readingBottomEdge(scroller: HTMLElement): number {
  const box = scroller.getBoundingClientRect();
  const composer = scroller.closest(".chat-main")?.querySelector<HTMLElement>(".composer-wrap")?.getBoundingClientRect();
  if (composer && composer.height > 0 && composer.top > box.top && composer.top < box.bottom) {
    return composer.top;
  }
  return box.bottom;
}

function hasUnseenContentBelow(scroller: HTMLElement, content: HTMLElement | null): boolean {
  const target = content ?? scroller.querySelector<HTMLElement>(".conversation-content");
  if (!target) return false;
  const last = lastVisibleContentElement(target);
  if (!last) return false;
  return last.getBoundingClientRect().bottom > readingBottomEdge(scroller) + 12;
}

// 新一轮提问先给回答留出一屏（参考 Claude Desktop 的 turn room）：内容区的最小高度刚好让提问停在阅读区顶缘。
// 回答在留白里长出，滚动高度不变，贴底跟随无事可做，屏幕不再随每一行上跳；写满后内容照常增高。
// 留白保留到下一轮提问或换会话：回答落定时撤掉会让滚动区变矮、整屏往下掉。
function holdTurnRoom(scroller: HTMLElement, content: HTMLElement): void {
  const start = latestTurnStart(scroller);
  if (!start) {
    content.style.minHeight = "";
    return;
  }
  // use-stick-to-bottom 停在离真正底部 1px 的位置，多留 1px 让提问正好落在顶缘。
  const room = Math.ceil(
    start.getBoundingClientRect().top - content.getBoundingClientRect().top
    - readingTopInset(scroller) + scroller.clientHeight + 1,
  );
  const next = room > 0 ? `${room}px` : "";
  if (content.style.minHeight !== next) content.style.minHeight = next;
}

/** 离开底部后的返回入口：生成中提示还在写；翻回历史时先回到最新一轮开头，再到底部。 */
export function ReadingReturnButton({ generating }: { generating: boolean }) {
  const { contentRef, isAtBottom, scrollRef, scrollToBottom } = useStickToBottomContext();
  const [{ latestBelow, unseenBelow, anchored }, setScrollState] = useState({
    latestBelow: false,
    unseenBelow: false,
    anchored: false,
  });

  // 必要 effect：订阅滚动与内容几何，判断最新一轮与真实内容是否还在可视区下方
  useEffect(() => {
    const scroller = scrollRef.current;
    const content = contentRef.current;
    if (!scroller) return;
    let frame = 0;
    const measure = () => {
      frame = 0;
      const start = latestTurnStart(scroller);
      const nextLatestBelow = Boolean(start && start.getBoundingClientRect().top > scroller.getBoundingClientRect().bottom);
      const nextUnseenBelow = hasUnseenContentBelow(scroller, content);
      const nextAnchored = Boolean(scroller.dataset.turnAnchored);
      setScrollState((current) =>
        current.latestBelow === nextLatestBelow
        && current.unseenBelow === nextUnseenBelow
        && current.anchored === nextAnchored
          ? current
          : { latestBelow: nextLatestBelow, unseenBelow: nextUnseenBelow, anchored: nextAnchored },
      );
    };
    const schedule = () => { if (!frame) frame = window.requestAnimationFrame(measure); };
    schedule();
    scroller.addEventListener("scroll", schedule, { passive: true });
    const resizeObserver = new ResizeObserver(schedule);
    resizeObserver.observe(scroller);
    if (content) resizeObserver.observe(content);
    const mutationObserver = content ? new MutationObserver(schedule) : null;
    mutationObserver?.observe(content!, { childList: true, subtree: true, characterData: true });
    return () => {
      scroller.removeEventListener("scroll", schedule);
      resizeObserver.disconnect();
      mutationObserver?.disconnect();
      window.cancelAnimationFrame(frame);
    };
  }, [contentRef, generating, scrollRef]);

  const visible = !((isAtBottom && !anchored) || !unseenBelow);
  const presence = useExitPresence(visible, 180);
  const toTurnStart = latestBelow && !generating;
  const label = generating ? "还在生成" : toTurnStart ? "最新一轮" : "";
  const [lastSnap, setLastSnap] = useState({ generating, label });
  if (visible && (lastSnap.generating !== generating || lastSnap.label !== label)) {
    setLastSnap({ generating, label });
  }
  const shown = visible ? { generating, label } : lastSnap;
  if (!presence.present) return null;
  return <button type="button" className="desktop-scroll-return reading-return"
    data-state={visible ? "open" : "closed"}
    data-label={shown.label ? "true" : undefined}
    aria-hidden={!visible || undefined}
    tabIndex={visible ? undefined : -1}
    aria-label={shown.generating ? "还在生成，滚动到底部" : toTurnStart ? "回到最新一轮开头" : "滚动到底部"}
    onTransitionEnd={presence.onTransitionEnd}
    onClick={() => {
      if (!visible) return;
      const scroller = scrollRef.current;
      const start = scroller ? latestTurnStart(scroller) : undefined;
      if (toTurnStart && scroller && start) {
        scroller.scrollTo({ top: scroller.scrollTop + offsetToReadingTop(scroller, start), behavior: "smooth" });
      } else {
        if (scroller) turnAnchorReleasers.get(scroller)?.();
        void scrollToBottom();
      }
    }}>
    {shown.generating ? <i className="reading-return__live" aria-hidden="true" /> : null}
    {shown.label ? <span>{shown.label}</span> : null}
    <ArrowDown size={16} aria-hidden="true" />
  </button>;
}


// 点开或收起折叠行（工具、思考、长提问等）时离开贴底跟随：贴底时内容一变高就被拉回底部，
// 刚点的那一行从指尖下往上跑，展开的内容还会被吸顶行盖住。离开后由「回到底部」按钮接回。
export function ToggleKeepsPlace() {
  const { scrollRef, stopScroll } = useStickToBottomContext();

  // 必要 effect：折叠行散在各条消息与插件里，只能在 document 捕获阶段统一接点击，赶在展开改变高度之前。
  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      const scroller = scrollRef.current;
      // 只认真正的展开/收起控件：带 aria-haspopup 的是弹层入口（如回想按钮），
      // 点开只是往 body 挂一个浮层，消息区高度不变，不该让这一轮丢跟随。
      const target = event.target instanceof Element ? event.target.closest("[aria-expanded]:not([aria-haspopup]), summary") : null;
      if (scroller && target && scroller.contains(target)) stopScroll();
    };
    document.addEventListener("click", onClick, true);
    return () => document.removeEventListener("click", onClick, true);
  }, [scrollRef, stopScroll]);
  return null;
}

function isNarrowSurface(main: HTMLElement): boolean {
  const frame = main.closest<HTMLElement>("[data-chat-width]");
  if (frame?.dataset.chatWidth !== undefined) {
    return frame.dataset.chatWidth.split(/\s+/).includes("36rem");
  }
  return chatLayout().narrow;
}

/** 窄屏阅读态：向下读时收起浮动标题栏，向上翻或回到顶部时放回；并同步顶栏实测高度给吸顶工具条。 */
export function NarrowReadingChrome() {
  const { scrollRef } = useStickToBottomContext();

  // 必要 effect：订阅滚动方向并切换 chat-main 的阅读态 class（纯 DOM 副作用，不触发渲染）
  useEffect(() => {
    const scroller = scrollRef.current;
    const main = scroller?.closest<HTMLElement>(".chat-main");
    if (!scroller || !main) return;
    main.dataset.readingChrome = "core";

    const heading = main.querySelector<HTMLElement>(":scope > .conversation-heading");
    const syncHeadingHeight = () => {
      if (!heading) return;
      const h = Math.round(heading.getBoundingClientRect().height);
      if (h > 0) main.style.setProperty("--heading-measured-height", `${h}px`);
    };
    syncHeadingHeight();
    const ro = heading && typeof ResizeObserver === "function" ? new ResizeObserver(syncHeadingHeight) : null;
    if (heading) ro?.observe(heading);

    let last = scroller.scrollTop;
    let touchedAt = Number.NEGATIVE_INFINITY;
    // 只认用户手势带来的滚动（含松手后的惯性）；贴底跟随、加载定位等程序滚动不收起标题栏。
    const onInput = () => { touchedAt = performance.now(); };
    const onScroll = () => {
      const top = scroller.scrollTop;
      const delta = top - last;
      last = top;
      if (!isNarrowSurface(main) || top < 64) main.classList.remove("is-reading");
      else if (performance.now() - touchedAt > 1200) return;
      else if (delta > 8) main.classList.add("is-reading");
      else if (delta < -8) main.classList.remove("is-reading");
    };
    // 轻点没有 touchmove，不会把随后到来的程序滚动误认为用户在下滑。
    const inputs = ["touchmove", "wheel"] as const;
    inputs.forEach((type) => scroller.addEventListener(type, onInput, { passive: true }));
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      inputs.forEach((type) => scroller.removeEventListener(type, onInput));
      scroller.removeEventListener("scroll", onScroll);
      ro?.disconnect();
      main.classList.remove("is-reading");
      main.style.removeProperty("--heading-measured-height");
      delete main.dataset.readingChrome;
    };
  }, [scrollRef]);
  return null;
}

// 视口外的消息先按估算高度占位，靠近视口才换成完整内容；一次算好的目标会随之漂移。
// 瞬时跳到目标后逐帧复测并校正，连续两帧稳定或 12 帧后停止。
function settleAtReadingTop(scroller: HTMLElement, anchor: HTMLElement) {
  let frames = 0;
  let stable = 0;
  const step = () => {
    const offset = offsetToReadingTop(scroller, anchor);
    if (Math.abs(offset) > 1) {
      scroller.scrollTop += offset;
      stable = 0;
    } else stable += 1;
    frames += 1;
    if (stable < 2 && frames < 12 && anchor.isConnected) window.requestAnimationFrame(step);
  };
  step();
}

interface TurnSegment {
  id: string;
  preview: string;
  anchor: HTMLElement;
}

// 提问目录只在右侧留白放得下刻度的宽屏指针设备上出现，与样式表同一条件（指针设备 + 聊天宽度至少 1200px）。
const TURN_RAIL_POINTER = "(hover: hover) and (pointer: fine)";

function subscribeTurnRailMedia(onChange: () => void): () => void {
  const list = media(TURN_RAIL_POINTER);
  list.addEventListener("change", onChange);
  const stopLayout = subscribeChatLayout(onChange);
  return () => { list.removeEventListener("change", onChange); stopLayout(); };
}

// 当前已载入的每一轮提问，按文档顺序；预览取气泡文字的第一行。
function turnSegments(scroller: HTMLElement): TurnSegment[] {
  return Array.from(scroller.querySelectorAll<HTMLElement>(TURN_START))
    .map((anchor) => ({
      id: anchor.dataset.messageId ?? "",
      preview: (anchor.querySelector(".user-bubble")?.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 80),
      anchor,
    }))
    .filter((segment) => segment.id && segment.preview);
}

// 读到哪一轮：贴底时是最后一轮；否则是顶缘已越过阅读区上方三分之一的最后一轮提问。
// 锚点在收集时取好，每个滚动帧只读几何，不再查询 DOM。
function activeTurn(scroller: HTMLElement, segments: TurnSegment[]): string {
  if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 2) return segments.at(-1)?.id ?? "";
  const line = scroller.getBoundingClientRect().top + scroller.clientHeight / 3;
  // 锚点按文档顺序排列、顶缘单调递增：二分找最后一个越过阅读线的，每帧只读 log n 次几何。
  let low = 0;
  let high = segments.length - 1;
  let found = 0;
  while (low <= high) {
    const middle = (low + high) >> 1;
    if (segments[middle].anchor.getBoundingClientRect().top <= line) {
      found = middle;
      low = middle + 1;
    } else high = middle - 1;
  }
  return segments[found]?.id ?? "";
}

/** 宽屏右侧的提问目录：每轮一道刻度，悬停或聚焦展开为提问列表，点选停到那一轮开头。 */
export function TurnRail({ revision }: { revision: string }) {
  const { scrollRef, stopScroll } = useStickToBottomContext();
  const [segments, setSegments] = useState<TurnSegment[]>([]);
  const [active, setActive] = useState("");
  const [open, setOpen] = useState(false);
  const closeTimer = useRef(0);
  const wide = useSyncExternalStore(subscribeTurnRailMedia, () => media(TURN_RAIL_POINTER).matches && chatLayout().wide);

  // 必要 effect：消息变化后从 DOM 取提问列表，并随滚动同步当前所在的一轮；窄屏与触屏不挂监听
  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller || !wide) return;
    let frame = 0;
    let current: TurnSegment[] = [];
    const sync = () => {
      frame = 0;
      setActive(activeTurn(scroller, current));
    };
    const collect = window.requestAnimationFrame(() => {
      current = turnSegments(scroller);
      setSegments(current);
      sync();
    });
    const onScroll = () => { if (!frame) frame = window.requestAnimationFrame(sync); };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.cancelAnimationFrame(collect);
      window.cancelAnimationFrame(frame);
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [revision, scrollRef, wide]);
  useEffect(() => () => window.clearTimeout(closeTimer.current), []);
  const listRef = useRef<HTMLOListElement>(null);
  // 必要 effect：展开时把当前一轮滚进列表视野（长会话的列表超过 60vh）
  useEffect(() => {
    if (open) listRef.current?.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  }, [open]);

  if (!wide || segments.length < 3) return null;
  const show = () => { window.clearTimeout(closeTimer.current); setOpen(true); };
  const hide = () => { window.clearTimeout(closeTimer.current); closeTimer.current = window.setTimeout(() => setOpen(false), 150); };
  const jump = (segment: TurnSegment) => {
    const scroller = scrollRef.current;
    const anchor = segment.anchor.isConnected ? segment.anchor
      : scroller?.querySelector<HTMLElement>(`.web-message-anchor[data-message-id="${CSS.escape(segment.id)}"]`);
    if (!scroller || !anchor) return;
    // 离开贴底跟随，否则生成中的回答会把视图拉回底部。
    stopScroll();
    settleAtReadingTop(scroller, anchor);
    setActive(segment.id);
    setOpen(false);
  };
  return <nav className="turn-rail" aria-label="按提问跳转" data-open={open || undefined}
    onMouseEnter={show} onMouseLeave={hide} onFocus={show}
    onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) hide(); }}
    onKeyDown={(event) => {
      if (event.key !== "Escape") return;
      // 收起后列表不可见，焦点不能留在里面；交还给输入框，与"读回复时直接打字"同一落点。
      setOpen(false);
      const composer = document.querySelector<HTMLTextAreaElement>(".composer-wrap textarea");
      if (composer) composer.focus({ preventScroll: true });
      else (document.activeElement as HTMLElement | null)?.blur();
    }}>
    <div className="turn-rail__ticks" aria-hidden="true">
      {segments.map((segment) => <i key={segment.id} data-active={segment.id === active || undefined} />)}
    </div>
    <ol ref={listRef} className="turn-rail__list">
      {segments.map((segment) => <li key={segment.id}>
        <button type="button" aria-current={segment.id === active ? "true" : undefined}
          tabIndex={open ? 0 : segment.id === active ? 0 : -1} onClick={() => jump(segment)}><MarqueeText>{segment.preview}</MarqueeText></button>
      </li>)}
    </ol>
  </nav>;
}

interface ReadingPosition {
  id: string;
  offset: number;
}

// 本标签页内每个会话读到哪里；贴近底部时不记，回来照常贴底。按最近使用保留 50 个会话，删掉的会话自然淘汰。
const readingPositions = new Map<string, ReadingPosition>();
const READING_POSITIONS_LIMIT = 50;

function rememberReading(sessionId: string, position: ReadingPosition): void {
  readingPositions.delete(sessionId);
  readingPositions.set(sessionId, position);
  if (readingPositions.size > READING_POSITIONS_LIMIT) {
    const oldest = readingPositions.keys().next().value;
    if (oldest !== undefined) readingPositions.delete(oldest);
  }
}

// 阅读区顶缘下的第一条消息：用 elementFromPoint 取，不逐条扫描；落在消息间隙时往下多探两次。
// 横坐标取阅读列中线而不是滚动区中线：超宽屏阅读列偏左，滚动区中线会落在列外空白。
function readingPosition(scroller: HTMLElement): ReadingPosition | null {
  const box = scroller.getBoundingClientRect();
  const column = scroller.querySelector(".conversation-content")?.getBoundingClientRect() ?? box;
  const x = column.left + column.width / 2;
  const top = box.top + readingTopInset(scroller);
  for (const dy of [2, 24, 48]) {
    const hit = document.elementFromPoint(x, top + dy)?.closest<HTMLElement>(".web-message-anchor[data-message-id]");
    if (hit && scroller.contains(hit)) return { id: hit.dataset.messageId ?? "", offset: hit.getBoundingClientRect().top - box.top };
  }
  return null;
}

type RestoreTarget =
  | { kind: "saved"; position: ReadingPosition }
  | { kind: "last-turn" };

/** 切走再切回会话时：有明确上翻阅读位置则回到原位，否则与发完消息后一致，停留在用户最后一条消息顶部而非对话底部。 */
export function SessionReadingMemory({ sessionId, ready }: { sessionId: string; ready: string }) {
  const { contentRef, scrollRef, stopScroll } = useStickToBottomContext();
  const restoringRef = useRef<RestoreTarget | null>(null);
  // 逐帧恢复进行中：压回位置产生的滚动不是用户在读，不能记成阅读位置。
  const applyingRef = useRef(false);

  // 必要 effect：切换会话时取出该会话的阅读位置，无记录时默认锚定最后一条用户消息顶部
  useLayoutEffect(() => {
    if (!sessionId) {
      restoringRef.current = null;
      return;
    }
    const saved = readingPositions.get(sessionId);
    restoringRef.current = saved ? { kind: "saved", position: saved } : { kind: "last-turn" };
  }, [sessionId]);

  // 必要 effect：消息就绪后恢复定位；虚拟占位与流式布局会让首次定位漂移，逐帧校正到稳定
  useLayoutEffect(() => {
    const target = restoringRef.current;
    if (!target || !ready) return;
    applyingRef.current = true;
    // 1. 会话之间切换时滚动区是同一个节点；从首页（还没有对话区）切回时它才挂载，ref 与目标消息都可能晚一帧出现。
    //    每帧重新取滚动区与锚点，找不到就等下一帧，不立即放弃。
    const find = () => {
      const scroller = scrollRef.current;
      if (!scroller?.isConnected) return null;
      if (target.kind === "saved") {
        const anchor = scroller.querySelector<HTMLElement>(`.web-message-anchor[data-message-id="${CSS.escape(target.position.id)}"]`);
        return anchor ? { scroller, anchor } : null;
      }
      const userInputs = scroller.querySelectorAll<HTMLElement>(".web-message-anchor.timeline-input:not(.timeline-automatic)");
      const anchor = userInputs.length ? userInputs[userInputs.length - 1] : latestTurnStart(scroller) ?? null;
      return anchor ? { scroller, anchor } : null;
    };
    // 2. 同一次提交里贴底逻辑还拿着"正在贴底"的旧状态会再调一次 scrollToBottom；定位放到之后的帧里逐帧压回。
    let frames = 0;
    let touched = false;
    let cancelled = false;
    const onInput = () => {
      touched = true;
      if (restoringRef.current === target) restoringRef.current = null;
    };
    const inputs = ["wheel", "touchmove", "keydown", "pointerdown"] as const;
    inputs.forEach((type) => window.addEventListener(type, onInput, { passive: true, capture: true }));
    let located = false;
    let frame = 0;
    const finish = (done: boolean) => {
      applyingRef.current = false;
      if (done && restoringRef.current === target) restoringRef.current = null;
      inputs.forEach((type) => window.removeEventListener(type, onInput, { capture: true }));
    };
    const step = () => {
      frame = 0;
      // 3. 用户一有输入就把滚动交还给用户；最多尝试 20 帧。
      if (cancelled) return finish(false);
      if (touched || frames >= 20) return finish(true);
      frames += 1;
      const found = find();
      if (found) {
        if (target.kind === "last-turn") {
          const content = contentRef.current;
          if (content) holdTurnRoom(found.scroller, content);
          found.scroller.dataset.turnAnchored = "true";
        }
        // 4. 第一次找到锚点时离开贴底跟随，之后的内容增长不再把视图拉回底部。
        if (!located) stopScroll();
        located = true;
        const delta = target.kind === "saved"
          ? found.anchor.getBoundingClientRect().top - found.scroller.getBoundingClientRect().top - target.position.offset
          : offsetToReadingTop(found.scroller, found.anchor);
        if (Math.abs(delta) > 1) found.scroller.scrollTop = Math.max(0, found.scroller.scrollTop + delta);
      }
      frame = window.requestAnimationFrame(step);
    };
    frame = window.requestAnimationFrame(step);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(frame);
      finish(false);
    };
  }, [contentRef, ready, scrollRef, stopScroll]);

  // 必要 effect：随滚动记录阅读位置（合并到每帧一次）；等待恢复与逐帧恢复期间都不覆盖。
  // 切换期间旧消息被清空时会话 id 可能还没变；只在消息确实属于当前会话（ready）时记录，免得清空引起的滚动抹掉旧位置。
  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller || !sessionId || !ready) return;
    let frame = 0;
    const record = () => {
      frame = 0;
      if (restoringRef.current || applyingRef.current) return;
      const gap = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
      if (gap <= 80) {
        readingPositions.delete(sessionId);
        return;
      }
      // 停留在默认锚定的最后一轮用户消息顶部时不覆写手动阅读记录，免得后台来新一轮后仍锁在旧一轮。
      if (scroller.dataset.turnAnchored === "true") {
        const start = latestTurnStart(scroller);
        if (start && Math.abs(offsetToReadingTop(scroller, start)) <= 16) {
          readingPositions.delete(sessionId);
          return;
        }
      }
      const position = readingPosition(scroller);
      if (position?.id) rememberReading(sessionId, position);
    };
    const onScroll = () => { if (!frame) frame = window.requestAnimationFrame(record); };
    scroller.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.cancelAnimationFrame(frame);
      scroller.removeEventListener("scroll", onScroll);
    };
  }, [ready, scrollRef, sessionId]);

  return null;
}
