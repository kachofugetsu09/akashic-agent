import { PanelLeftOpen } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import {
  SIDEBAR_RAIL_MAX_REM,
  SIDEBAR_RAIL_MIN_REM,
  SIDEBAR_RAIL_STEP_REM,
  type SidebarRailControl,
} from "./use-sidebar-rail";

/** 侧栏右缘拖拽柄：只写 --chat-rail-width；磁吸势阱 + 橡皮筋阻尼 + 弹簧收起；双击复位，方向键以 0.5rem 步进。 */
export function SidebarRailResizer({ rail, sidebarRef }: {
  rail: SidebarRailControl;
  sidebarRef: RefObject<HTMLElement | null>;
}) {
  const [dragging, setDragging] = useState(false);
  // 一次拖拽只有一套 window 监听；抬起、取消、丢失 capture、卸载都走这一个收尾。
  const finishDrag = useRef<((cancelled?: boolean) => void) | null>(null);
  useEffect(() => () => finishDrag.current?.(true), []);
  const [nowRem, setNowRem] = useState(SIDEBAR_RAIL_MIN_REM);
  useLayoutEffect(() => {
    const aside = sidebarRef.current;
    if (!aside) return;
    const rootPx = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    setNowRem(aside.getBoundingClientRect().width / rootPx);
  }, [rail.widthRem, sidebarRef]);
  const widthPx = () => sidebarRef.current?.getBoundingClientRect().width ?? 0;
  const collapseByKey = () => {
    rail.setCollapsed(true);
    window.requestAnimationFrame(() => {
      document.querySelector<HTMLElement>(".conversation-heading__rail")?.focus({ preventScroll: true });
    });
  };
  return <div
    className="chat-sidebar__resizer"
    role="separator"
    aria-orientation="vertical"
    aria-label="侧栏宽度，方向键调整，回车收起"
    aria-valuemin={SIDEBAR_RAIL_MIN_REM}
    aria-valuemax={SIDEBAR_RAIL_MAX_REM}
    aria-valuenow={Math.round(nowRem * 2) / 2}
    tabIndex={0}
    data-dragging={dragging || undefined}
    onPointerDown={(event) => {
      if (!event.isPrimary || event.button !== 0) return;
      event.preventDefault();
      finishDrag.current?.(true);
      const target = event.currentTarget;
      const pointerId = event.pointerId;
      // capture 只为保持拖拽光标；移动与收尾由 window 监听负责，capture 设不上（合成事件）也照常工作。
      try { target.setPointerCapture(pointerId); } catch { /* 没有活动指针时 capture 不可用 */ }
      rail.dragStart(event.clientX, widthPx(), target, sidebarRef.current);
      setDragging(true);
      // 拖拽中宽度不经过 React state（见 use-sidebar-rail），aria-valuenow 直写保持同步。
      const move = (moveEvent: PointerEvent) => {
        if (moveEvent.pointerId !== pointerId) return;
        const next = rail.dragTo(moveEvent.clientX);
        if (next !== null) target.setAttribute("aria-valuenow", String(Math.round(next * 2) / 2));
      };
      const onUp = (endEvent: PointerEvent) => { if (endEvent.pointerId === pointerId) finish(false); };
      const onCancel = (endEvent: PointerEvent) => { if (endEvent.pointerId === pointerId) finish(true); };
      const finish = (cancelled = false) => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onCancel);
        finishDrag.current = null;
        if (target.hasPointerCapture(pointerId)) target.releasePointerCapture(pointerId);
        setDragging(false);
        rail.dragEnd(cancelled);
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onCancel);
      finishDrag.current = finish;
    }}
    // capture 丢失而 pointerup/pointercancel 没到时按取消复原，避免意外收起或提交。
    onLostPointerCapture={() => finishDrag.current?.(true)}
    onDoubleClick={(event) => {
      event.preventDefault();
      rail.reset();
    }}
    onKeyDown={(event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        collapseByKey();
        return;
      }
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const rootPx = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
      if (event.key === "ArrowLeft" && widthPx() / rootPx <= SIDEBAR_RAIL_MIN_REM + 0.05) {
        collapseByKey();
        return;
      }
      rail.stepBy(event.key === "ArrowRight" ? SIDEBAR_RAIL_STEP_REM : -SIDEBAR_RAIL_STEP_REM, widthPx());
    }}
  />;
}

/** 宽屏侧栏收起后的左缘拉开热区：不占文档流，悬停显一条轻竖条，向右拖出或点击展开。 */
export function SidebarEdgePull({ rail }: { rail: SidebarRailControl }) {
  const cleanupRef = useRef<(() => void) | null>(null);
  useEffect(() => () => cleanupRef.current?.(), []);
  if (!rail.collapsed) return null;
  return <div
    className="chat-sidebar__edge-pull"
    role="button"
    tabIndex={0}
    aria-label="向右拖动或点击展开侧栏"
    title="向右拖动或点击展开侧栏"
    onClick={() => rail.setCollapsed(false)}
    onKeyDown={(event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        rail.setCollapsed(false);
      }
    }}
    onPointerDown={(event) => {
      if (!event.isPrimary || event.button !== 0) return;
      cleanupRef.current?.();
      const startX = event.clientX;
      const pointerId = event.pointerId;
      const move = (moveEvent: PointerEvent) => {
        if (moveEvent.pointerId !== pointerId) return;
        if (moveEvent.clientX - startX >= 48) {
          cleanup();
          rail.setCollapsed(false);
        }
      };
      const end = (endEvent: PointerEvent) => {
        if (endEvent.pointerId === pointerId) cleanup();
      };
      const cleanup = () => {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", end);
        window.removeEventListener("pointercancel", end);
        window.removeEventListener("blur", cleanup);
        if (cleanupRef.current === cleanup) cleanupRef.current = null;
      };
      cleanupRef.current = cleanup;
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", end);
      window.addEventListener("pointercancel", end);
      window.addEventListener("blur", cleanup);
    }}
  />;
}

/** 宽屏侧栏收起后落在标题行最前的展开侧栏按钮。 */
export function SidebarExpandButton({ rail }: { rail: SidebarRailControl }) {
  if (!rail.collapsed) return null;
  return <button
    type="button"
    className="conversation-heading__rail"
    aria-label="展开侧栏"
    data-tip="展开侧栏"
    onClick={() => rail.setCollapsed(false)}
  >
    <PanelLeftOpen size={20} strokeWidth={1.75} aria-hidden="true" />
  </button>;
}
