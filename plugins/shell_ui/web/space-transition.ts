import type { ShellSpaceItem, ShellSpaceTransitionGeometry } from "@akashic/shell-ui-v1";

const CUBE_DURATION_MS = 480;
const CUBE_EASING = "cubic-bezier(0.32, 0.72, 0, 1)";

export interface SpaceTransitionRequest {
  stack: HTMLElement;
  fromView: HTMLElement;
  toView: HTMLElement;
  fromSpace: ShellSpaceItem;
  toSpace: ShellSpaceItem;
  direction: 1 | -1;
  geometry?: ShellSpaceTransitionGeometry;
}

function reducedMotion(): boolean {
  return typeof window !== "undefined"
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function createIconNode(iconSvg: string, className: string): HTMLDivElement {
  const el = document.createElement("div");
  el.className = className;
  el.setAttribute("aria-hidden", "true");
  // iconSvg 已在 checkPages 校验为 <svg 开头，且来自受信任的已安装插件模块。
  el.innerHTML = iconSvg;
  return el;
}

/**
 * 120Hz 合成线程空间转场：整页绕共享竖轴做 90° 立方体棱面翻转，
 * 并在提供 heroRect/tileRect 时同步播前景 3×5 ⇄ 1×1 FLIP 共享元素形变。
 * 返回清理函数：连续切面或卸载时可随时取消，不留残留样式与临时节点。
 */
export function playSpaceCubeTransition(req: SpaceTransitionRequest): () => void {
  const { stack, fromView, toView, fromSpace, toSpace, direction, geometry } = req;
  if (reducedMotion()) return () => {};

  const stackRect = stack.getBoundingClientRect();
  if (stackRect.width <= 0 || stackRect.height <= 0) return () => {};

  const half = Math.round(stackRect.width / 2);
  const animations: Animation[] = [];
  let morphLayer: HTMLDivElement | null = null;
  let disposed = false;

  stack.classList.add("is-cube-turning");
  fromView.classList.add("is-cube-leaving");
  fromView.inert = true;
  toView.classList.add("is-cube-entering");

  const outAngle = direction === 1 ? -90 : 90;
  const inAngle = direction === 1 ? 90 : -90;

  animations.push(
    fromView.animate(
      [
        { transform: `translateZ(-${half}px) rotateY(0deg) translateZ(${half}px)`, opacity: 1 },
        { transform: `translateZ(-${half}px) rotateY(${outAngle}deg) translateZ(${half}px)`, opacity: 0.82 },
      ],
      { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
    ),
    toView.animate(
      [
        { transform: `translateZ(-${half}px) rotateY(${inAngle}deg) translateZ(${half}px)`, opacity: 0.82 },
        { transform: `translateZ(-${half}px) rotateY(0deg) translateZ(${half}px)`, opacity: 1 },
      ],
      { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
    ),
  );

  // 前景 3×5 ⇄ 1×1 共享元素 FLIP：外壳缩放 + 图标等比飞行，零文字拉伸。
  const hero = geometry?.heroRect;
  const tile = geometry?.tileRect;
  if (hero && tile && hero.width > 0 && hero.height > 0 && tile.width > 0 && tile.height > 0) {
    morphLayer = document.createElement("div");
    morphLayer.className = "shell-space-morph-layer";
    morphLayer.setAttribute("aria-hidden", "true");

    const hx = hero.left - stackRect.left;
    const hy = hero.top - stackRect.top;
    const tx = tile.left - stackRect.left;
    const ty = tile.top - stackRect.top;
    const sx = tile.width / hero.width;
    const sy = tile.height / hero.height;

    const shrinkShell = document.createElement("div");
    shrinkShell.className = "shell-space-morph-shell is-shrinking";
    shrinkShell.style.width = `${hero.width}px`;
    shrinkShell.style.height = `${hero.height}px`;

    const growShell = document.createElement("div");
    growShell.className = "shell-space-morph-shell is-growing";
    growShell.style.width = `${hero.width}px`;
    growShell.style.height = `${hero.height}px`;

    const outIcon = createIconNode(fromSpace.iconSvg, "shell-space-morph-icon");
    const inIcon = createIconNode(toSpace.iconSvg, "shell-space-morph-icon is-incoming");

    morphLayer.append(shrinkShell, growShell, outIcon, inIcon);
    stack.append(morphLayer);

    const heroIconX = hx + 11;
    const heroIconY = hy + 10;
    const tileIconX = tx + (tile.width - 32) / 2;
    const tileIconY = ty + (tile.height - 32) / 2;

    animations.push(
      shrinkShell.animate(
        [
          { transform: `translate3d(${hx}px, ${hy}px, 0) scale(1, 1)`, opacity: 0.94 },
          { transform: `translate3d(${tx}px, ${ty}px, 0) scale(${sx}, ${sy})`, opacity: 0.78 },
        ],
        { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
      ),
      growShell.animate(
        [
          { transform: `translate3d(${tx}px, ${ty}px, 0) scale(${sx}, ${sy})`, opacity: 0.88 },
          { transform: `translate3d(${hx}px, ${hy}px, 0) scale(1, 1)`, opacity: 1 },
        ],
        { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
      ),
      outIcon.animate(
        [
          { transform: `translate3d(${heroIconX}px, ${heroIconY}px, 0) scale(1)`, opacity: 1 },
          { transform: `translate3d(${tileIconX}px, ${tileIconY}px, 0) scale(0.84)`, opacity: 0.92 },
        ],
        { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
      ),
      inIcon.animate(
        [
          { transform: `translate3d(${tileIconX}px, ${tileIconY}px, 0) scale(0.84)`, opacity: 0.92 },
          { transform: `translate3d(${heroIconX}px, ${heroIconY}px, 0) scale(1)`, opacity: 1 },
        ],
        { duration: CUBE_DURATION_MS, easing: CUBE_EASING, fill: "both" },
      ),
    );
  }

  const cleanup = () => {
    if (disposed) return;
    disposed = true;
    for (const anim of animations) anim.cancel();
    stack.classList.remove("is-cube-turning");
    fromView.classList.remove("is-cube-leaving");
    fromView.inert = false;
    toView.classList.remove("is-cube-entering");
    morphLayer?.remove();
    morphLayer = null;
  };

  void Promise.allSettled(animations.map((anim) => anim.finished)).then(cleanup);
  return cleanup;
}
