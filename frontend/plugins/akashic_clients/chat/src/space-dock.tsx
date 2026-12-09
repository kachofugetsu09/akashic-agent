import type { RefObject } from "react";
import "./space-dock.css";
import { activateShellSpace, useShellSpaces, type ShellSpaceRect } from "./shell-spaces";

function toRect(node: Element | null | undefined): ShellSpaceRect | undefined {
  if (!node) return undefined;
  const rect = node.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return undefined;
  return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
}

/**
 * 侧栏主卡下方的紧凑空间入口，自动折行。
 * 未安装其他空间扩展时完全不渲染，保持原有侧栏零像素变化。
 */
export function SpaceDock({ sidebarRef, onBeforeActivate }: {
  sidebarRef: RefObject<HTMLElement | null>;
  /** 手机抽屉内点击时先关抽屉再切空间，避免模态遮罩残留。 */
  onBeforeActivate?: (run: () => void) => void;
}) {
  const { activeId, items } = useShellSpaces();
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
            const heroNode = sidebarRef.current?.querySelector(".chat-sidebar__brand-row");
            const geometry = {
              heroRect: toRect(heroNode),
              tileRect: toRect(event.currentTarget.querySelector(".chat-space-dock__icon")),
            };
            const run = () => activateShellSpace(item.id, geometry);
            if (onBeforeActivate) onBeforeActivate(run);
            else run();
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
