import { useEffect } from "react";

export interface MediaPopupItem {
  url: string;
  kind: "image" | "video";
  label: string;
}

// 页内看一张图或一段视频：原生 <dialog>，点任意处或 Esc 关闭。
// 不用新标签：安卓壳的 WebView 不开多窗口，window.open 会把聊天页本身换掉。
export function openMediaPopup(item: MediaPopupItem): void {
  // 1. 弹窗直接挂在 body 上，关掉即移除，不进 React 状态。
  const dialog = document.createElement("dialog");
  dialog.className = "media-popup";
  dialog.setAttribute("aria-label", item.label);
  // 2. 图片按视口等比缩放；视频带原生控件，点控件不关闭。
  const media = item.kind === "video" ? document.createElement("video") : document.createElement("img");
  media.className = "media-popup__media";
  media.src = item.url;
  if (media instanceof HTMLVideoElement) {
    media.controls = true;
    media.playsInline = true;
  } else {
    media.alt = item.label;
  }
  dialog.append(media);
  // 3. 点击关闭（视频控件除外）；关闭后移除节点，焦点由原生 dialog 还回触发处。
  dialog.addEventListener("click", (event) => {
    if (event.target instanceof HTMLVideoElement) return;
    dialog.close();
  });
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
  document.body.append(dialog);
  dialog.showModal();
}

const REPLY_IMAGE_SCOPE = ".agent-content, .process-markdown";

// 回复正文里的 Markdown 图片（普通 img，不在链接或按钮里）点开同一个弹窗：在文档上委托一次点击。
export function useReplyImagePopup(): void {
  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      const node = event.target;
      if (!(node instanceof HTMLImageElement) || !node.closest(REPLY_IMAGE_SCOPE) || node.closest("a, button, dialog")) return;
      event.preventDefault();
      openMediaPopup({ url: node.currentSrc || node.src, kind: "image", label: node.alt || "图片" });
    };
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, []);
}
