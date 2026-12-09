import type { ShellSpaceItem, ShellSpaceTransitionGeometry } from "@akashic/shell-ui-v1";

const PRISM_DURATION_MS = 520;
const PRISM_EASING = "cubic-bezier(0.28, 0.78, 0.16, 1)";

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

function prismFrames(perspectivePx: number, halfPx: number, fromDeg: number, toDeg: number): Keyframe[] {
  const midDeg = (fromDeg + toDeg) / 2;
  return [
    {
      transform: `perspective(${perspectivePx}px) translateZ(-${halfPx}px) rotateY(${fromDeg}deg) translateZ(${halfPx}px)`,
      offset: 0,
    },
    {
      transform: `perspective(${perspectivePx}px) translateZ(-${halfPx}px) rotateY(${midDeg}deg) translateZ(${halfPx}px)`,
      offset: 0.5,
    },
    {
      transform: `perspective(${perspectivePx}px) translateZ(-${halfPx}px) rotateY(${toDeg}deg) translateZ(${halfPx}px)`,
      offset: 1,
    },
  ];
}

function createShadeLayer(): HTMLDivElement {
  const shade = document.createElement("div");
  shade.className = "shell-prism-shade";
  shade.setAttribute("aria-hidden", "true");
  return shade;
}

const CLONE_STYLE_PROPS: readonly string[] = [
  "display", "position", "box-sizing",
  "flex", "flex-direction", "flex-wrap", "align-items", "justify-content", "align-content", "place-items", "gap", "row-gap", "column-gap",
  "grid-template-columns", "grid-template-rows",
  "width", "height", "min-width", "min-height", "max-width", "max-height",
  "padding", "margin", "border", "border-radius",
  "background-color", "background-image", "background-size", "background-position", "background-repeat",
  "color", "opacity",
  "font-family", "font-size", "font-weight", "font-style", "line-height", "letter-spacing", "text-align",
  "white-space", "overflow", "text-overflow",
  "mask-image", "-webkit-mask-image", "mask-size", "-webkit-mask-size",
  "mask-repeat", "-webkit-mask-repeat", "mask-position", "-webkit-mask-position",
];

function inlineComputedSubtree(source: Element, clone: Element): void {
  if (source instanceof HTMLElement && clone instanceof HTMLElement) {
    const cs = getComputedStyle(source);
    for (const prop of CLONE_STYLE_PROPS) {
      const val = cs.getPropertyValue(prop);
      if (val) clone.style.setProperty(prop, val);
    }
    clone.style.pointerEvents = "none";
    if (
      clone.classList.contains("herdr-brand-refresh")
      || clone.classList.contains("navigation-menu-trigger")
    ) {
      clone.style.visibility = "hidden";
    }
  } else if (source instanceof SVGElement && clone instanceof SVGElement) {
    const cs = getComputedStyle(source);
    clone.style.width = cs.width;
    clone.style.height = cs.height;
    clone.style.color = cs.color;
    clone.style.flex = cs.flex;
  }
  const srcChildren = source.children;
  const dstChildren = clone.children;
  const count = Math.min(srcChildren.length, dstChildren.length);
  for (let i = 0; i < count; i += 1) {
    inlineComputedSubtree(srcChildren[i], dstChildren[i]);
  }
}

function cloneHeroNode(source: HTMLElement, width: number, height: number, extraClass = ""): HTMLDivElement {
  const wrapper = document.createElement("div");
  wrapper.className = `shell-space-morph-shell${extraClass ? ` ${extraClass}` : ""}`;
  wrapper.style.width = `${width}px`;
  wrapper.style.height = `${height}px`;
  // 保留源插件的 [data-akashic-style] 或 .akashic-chat 作用域，并递归固化计算样式，
  // 确保脱离原侧栏祖先（如 :where(.akashic-chat)）后头像/遮罩/双行排版仍 100% 像素一致、零跳变！
  const styleHost = source.closest<HTMLElement>("[data-akashic-style]");
  const styleScope = styleHost?.getAttribute("data-akashic-style");
  if (styleScope) wrapper.setAttribute("data-akashic-style", styleScope);
  if (source.closest(".akashic-chat")) wrapper.classList.add("akashic-chat");
  const clone = source.cloneNode(true);
  if (clone instanceof HTMLElement) {
    clone.classList.remove("is-space-morph-hidden");
    clone.removeAttribute("id");
    for (const el of clone.querySelectorAll("[id]")) el.removeAttribute("id");
    inlineComputedSubtree(source, clone);
    clone.style.width = "100%";
    clone.style.height = "100%";
    clone.style.margin = "0";
    wrapper.append(clone);
  }
  return wrapper;
}

function createMorphTile(iconSvg: string, width: number, height: number): HTMLDivElement {
  const tile = createIconNode(iconSvg, "shell-space-morph-tile");
  tile.style.width = `${width}px`;
  tile.style.height = `${height}px`;
  return tile;
}

/**
 * 120Hz 合成线程双反旋 3D 棱柱转场：
 * - 宽屏双列模式：侧边栏棱柱向左旋（0°→-90° / +90°→0°），主对话棱柱向右旋（0°→+90° / -90°→0°）；
 * - 3×5 ⇄ 1×1 空间卡互换贴合在正在旋转的侧边栏棱柱平面上，随棱面一起转向新平面，绝不浮在 2D 屏幕前；
 * - 窄屏或侧栏收起时自动降级为单棱柱翻转，减少动态偏好下直接切换。
 */
export function playSpaceCubeTransition(req: SpaceTransitionRequest): () => void {
  const { stack, fromView, toView, fromSpace, toSpace, direction, geometry } = req;
  if (reducedMotion()) return () => {};

  const stackRect = stack.getBoundingClientRect();
  if (stackRect.width <= 0 || stackRect.height <= 0) return () => {};

  const animations: Animation[] = [];
  const hiddenNodes: HTMLElement[] = [];
  const tempNodes: HTMLElement[] = [];
  const markedFaces: HTMLElement[] = [];
  let disposed = false;

  const hideEl = (el: Element | null) => {
    if (el instanceof HTMLElement) {
      el.classList.add("is-space-morph-hidden");
      hiddenNodes.push(el);
    }
  };

  stack.classList.add("is-cube-turning");
  fromView.classList.add("is-cube-leaving");
  fromView.inert = true;
  toView.classList.add("is-cube-entering");

  const fromSidebar = fromView.querySelector<HTMLElement>('[data-space-region="sidebar"]'); // boundary-ok: 空间双棱柱公共协议属性
  const toSidebar = toView.querySelector<HTMLElement>('[data-space-region="sidebar"]'); // boundary-ok: 空间双棱柱公共协议属性
  const fromMain = fromView.querySelector<HTMLElement>('[data-space-region="main"]'); // boundary-ok: 空间双棱柱公共协议属性
  const toMain = toView.querySelector<HTMLElement>('[data-space-region="main"]'); // boundary-ok: 空间双棱柱公共协议属性

  const fromSbRect = fromSidebar?.getBoundingClientRect();
  const toSbRect = toSidebar?.getBoundingClientRect();
  const fromMainRect = fromMain?.getBoundingClientRect();
  const toMainRect = toMain?.getBoundingClientRect();

  const canDualPrism = Boolean(
    stackRect.width > 760
    && fromSidebar && toSidebar && fromMain && toMain
    && fromSbRect && toSbRect && fromMainRect && toMainRect
    && fromSbRect.width >= 140 && toSbRect.width >= 140
    && fromMainRect.width >= 280 && toMainRect.width >= 280,
  );

  const timing: KeyframeAnimationOptions = {
    duration: PRISM_DURATION_MS,
    easing: PRISM_EASING,
    fill: "both",
  };

  if (canDualPrism && fromSidebar && toSidebar && fromMain && toMain && fromSbRect && fromMainRect) {
    stack.classList.add("is-dual-prism-turning");
    const sbW = Math.round(fromSbRect.width);
    const mainW = Math.round(fromMainRect.width);
    const halfS = Math.max(80, Math.round(sbW / 2));
    const halfM = Math.min(420, Math.max(160, Math.round(mainW / 2)));
    const perspS = Math.max(1200, Math.round(sbW * 4.8));
    const perspM = Math.max(1900, Math.round(mainW * 1.9));

    // 正向（如 Akashic → Herdr）：侧栏向左转 (-90°)，主对话区向右转 (+90°)；返回时优雅回旋归位。
    const sbOutDeg = direction === 1 ? -90 : 90;
    const sbInDeg = -sbOutDeg;
    const mainOutDeg = -sbOutDeg;
    const mainInDeg = -mainOutDeg;

    // 必须在启动 3D 旋转动画之前量取两面侧边栏顶卡与 1×1 格位内框（42×28）的真实屏幕坐标，
    // 否则入场侧栏已处于 ±90° 侧身状态，getBoundingClientRect() 会塌成 0 宽；同时两侧统一量取内框，避免 48×44 ↔ 42×28 图标跳变。
    const fromHeroEl = fromSidebar.querySelector<HTMLElement>("[data-space-hero]"); // boundary-ok: 空间双棱柱公共协议属性
    const toHeroEl = toSidebar.querySelector<HTMLElement>("[data-space-hero]"); // boundary-ok: 空间双棱柱公共协议属性
    const fromTileEl = fromSidebar.querySelector<HTMLElement>(`[data-space-id="${CSS.escape(toSpace.id)}"]`) // boundary-ok: 空间双棱柱公共协议属性
      ?? fromSidebar.querySelector<HTMLElement>(".chat-space-dock__tile, .herdr-space-tile"); // boundary-ok: 兼容历史空间格位节点
    const toTileEl = toSidebar.querySelector<HTMLElement>(`[data-space-id="${CSS.escape(fromSpace.id)}"]`) // boundary-ok: 空间双棱柱公共协议属性
      ?? toSidebar.querySelector<HTMLElement>(".chat-space-dock__tile, .herdr-space-tile"); // boundary-ok: 兼容历史空间格位节点
    const fromTileBox = fromTileEl?.querySelector<HTMLElement>(".chat-space-dock__icon, .herdr-space-tile-icon") ?? fromTileEl; // boundary-ok: 统一量取 1x1 格位内框防跳变
    const toTileBox = toTileEl?.querySelector<HTMLElement>(".chat-space-dock__icon, .herdr-space-tile-icon") ?? toTileEl; // boundary-ok: 统一量取 1x1 格位内框防跳变

    const heroRect = geometry?.heroRect ?? fromHeroEl?.getBoundingClientRect();
    const tileRect = geometry?.tileRect ?? fromTileBox?.getBoundingClientRect();
    const dstHeroRect = toHeroEl?.getBoundingClientRect() ?? heroRect;
    const dstTileRect = toTileBox?.getBoundingClientRect() ?? tileRect;

    for (const face of [fromSidebar, toSidebar, fromMain, toMain]) {
      face.classList.add("is-prism-face");
      markedFaces.push(face);
    }
    fromSidebar.classList.add("is-prism-sidebar");
    toSidebar.classList.add("is-prism-sidebar");
    fromMain.classList.add("is-prism-main");
    toMain.classList.add("is-prism-main");

    animations.push(
      fromSidebar.animate(prismFrames(perspS, halfS, 0, sbOutDeg), timing),
      toSidebar.animate(prismFrames(perspS, halfS, sbInDeg, 0), timing),
      fromMain.animate(prismFrames(perspM, halfM, 0, mainOutDeg), timing),
      toMain.animate(prismFrames(perspM, halfM, mainInDeg, 0), timing),
    );

    // 立体光影层（贴合在左右棱柱旋转平面上，纯 opacity + transform 合成线程，零重绘）：
    const fxLayer = document.createElement("div");
    fxLayer.className = "shell-prism-fx-layer";
    fxLayer.setAttribute("aria-hidden", "true");

    const sbOutCarrier = document.createElement("div");
    sbOutCarrier.className = "shell-prism-carrier is-sidebar-carrier";
    sbOutCarrier.dataset.prismRole = "sb-out";
    sbOutCarrier.style.width = `${sbW}px`;
    const sbOutShade = createShadeLayer();
    sbOutCarrier.append(sbOutShade);

    const sbInCarrier = document.createElement("div");
    sbInCarrier.className = "shell-prism-carrier is-sidebar-carrier";
    sbInCarrier.dataset.prismRole = "sb-in";
    sbInCarrier.style.width = `${sbW}px`;
    const sbInShade = createShadeLayer();
    sbInCarrier.append(sbInShade);

    const mainOutCarrier = document.createElement("div");
    mainOutCarrier.className = "shell-prism-carrier is-main-carrier";
    mainOutCarrier.dataset.prismRole = "main-out";
    mainOutCarrier.style.left = `${sbW}px`;
    mainOutCarrier.style.width = `${mainW}px`;
    const mainOutShade = createShadeLayer();
    mainOutCarrier.append(mainOutShade);

    const mainInCarrier = document.createElement("div");
    mainInCarrier.className = "shell-prism-carrier is-main-carrier";
    mainInCarrier.dataset.prismRole = "main-in";
    mainInCarrier.style.left = `${sbW}px`;
    mainInCarrier.style.width = `${mainW}px`;
    const mainInShade = createShadeLayer();
    mainInCarrier.append(mainInShade);

    fxLayer.append(mainOutCarrier, mainInCarrier, sbOutCarrier, sbInCarrier);
    stack.append(fxLayer);
    tempNodes.push(fxLayer);

    animations.push(
      sbOutCarrier.animate(prismFrames(perspS, halfS, 0, sbOutDeg), timing),
      sbInCarrier.animate(prismFrames(perspS, halfS, sbInDeg, 0), timing),
      mainOutCarrier.animate(prismFrames(perspM, halfM, 0, mainOutDeg), timing),
      mainInCarrier.animate(prismFrames(perspM, halfM, mainInDeg, 0), timing),
      sbOutShade.animate([{ opacity: 0 }, { opacity: 0.14 }], timing),
      sbInShade.animate([{ opacity: 0.14 }, { opacity: 0 }], timing),
      mainOutShade.animate([{ opacity: 0 }, { opacity: 0.12 }], timing),
      mainInShade.animate([{ opacity: 0.12 }, { opacity: 0 }], timing),
    );

    // 3×5 ⇄ 1×1 空间互换：直接贴合在旋转的侧边栏棱柱平面（sbOutCarrier / sbInCarrier）上完成位移与缩放。
    if (
      heroRect && tileRect && dstHeroRect && dstTileRect
      && heroRect.width > 0 && heroRect.height > 0
      && tileRect.width > 0 && tileRect.height > 0
      && dstHeroRect.width > 0 && dstHeroRect.height > 0
      && dstTileRect.width > 0 && dstTileRect.height > 0
    ) {
      // 必须在 hideEl() 隐藏原节点之前克隆，避免 getComputedStyle 读到 visibility:hidden！
      const outShrinkCard = fromHeroEl
        ? cloneHeroNode(fromHeroEl, heroRect.width, heroRect.height, "is-shrinking")
        : createMorphTile(fromSpace.iconSvg, heroRect.width, heroRect.height);
      const outLiftTile = createMorphTile(toSpace.iconSvg, tileRect.width, tileRect.height);
      sbOutCarrier.append(outShrinkCard, outLiftTile);

      const inGrowCard = toHeroEl
        ? cloneHeroNode(toHeroEl, dstHeroRect.width, dstHeroRect.height, "is-growing")
        : createMorphTile(toSpace.iconSvg, dstHeroRect.width, dstHeroRect.height);
      const inSettleTile = createMorphTile(fromSpace.iconSvg, dstTileRect.width, dstTileRect.height);
      sbInCarrier.append(inGrowCard, inSettleTile);

      hideEl(fromHeroEl);
      hideEl(toHeroEl);
      hideEl(fromTileEl);
      hideEl(toTileEl);

      const hx = heroRect.left - fromSbRect.left;
      const hy = heroRect.top - fromSbRect.top;
      const tx = tileRect.left - fromSbRect.left;
      const ty = tileRect.top - fromSbRect.top;

      const dstBaseX = toSbRect?.left ?? fromSbRect.left;
      const dstBaseY = toSbRect?.top ?? fromSbRect.top;
      const dhx = dstHeroRect.left - dstBaseX;
      const dhy = dstHeroRect.top - dstBaseY;
      const dtx = dstTileRect.left - dstBaseX;
      const dty = dstTileRect.top - dstBaseY;

      const sxOut = tileRect.width / heroRect.width;
      const syOut = tileRect.height / heroRect.height;
      const sxIn = dstTileRect.width / dstHeroRect.width;
      const syIn = dstTileRect.height / dstHeroRect.height;

      animations.push(
        outShrinkCard.animate(
          [
            { transform: `translate3d(${hx}px, ${hy}px, 1px) scale(1, 1)`, opacity: 1 },
            { transform: `translate3d(${tx}px, ${ty}px, 1px) scale(${sxOut}, ${syOut})`, opacity: 0.65 },
          ],
          timing,
        ),
        outLiftTile.animate(
          [
            { transform: `translate3d(${tx}px, ${ty}px, 2px) scale(1)`, opacity: 1 },
            { transform: `translate3d(${hx}px, ${hy}px, 2px) scale(1.18)`, opacity: 0.72 },
          ],
          timing,
        ),
        inGrowCard.animate(
          [
            { transform: `translate3d(${dtx}px, ${dty}px, 1px) scale(${sxIn}, ${syIn})`, opacity: 0.72 },
            { transform: `translate3d(${dhx}px, ${dhy}px, 1px) scale(1, 1)`, opacity: 1 },
          ],
          timing,
        ),
        inSettleTile.animate(
          [
            { transform: `translate3d(${dhx}px, ${dhy}px, 2px) scale(1.18)`, opacity: 0.72 },
            { transform: `translate3d(${dtx}px, ${dty}px, 2px) scale(1)`, opacity: 1 },
          ],
          timing,
        ),
      );
    }
  } else {
    // 窄屏或侧栏收起：整页单棱柱旋转。
    const half = Math.min(420, Math.round(stackRect.width / 2));
    const persp = Math.max(1600, Math.round(stackRect.width * 2.1));
    const outAngle = direction === 1 ? -90 : 90;
    const inAngle = -outAngle;
    animations.push(
      fromView.animate(prismFrames(persp, half, 0, outAngle), timing),
      toView.animate(prismFrames(persp, half, inAngle, 0), timing),
    );
  }

  const cleanup = () => {
    if (disposed) return;
    disposed = true;
    for (const anim of animations) anim.cancel();
    for (const el of hiddenNodes) el.classList.remove("is-space-morph-hidden");
    for (const face of markedFaces) {
      face.classList.remove("is-prism-face", "is-prism-sidebar", "is-prism-main");
    }
    for (const node of tempNodes) node.remove();
    stack.classList.remove("is-cube-turning", "is-dual-prism-turning");
    fromView.classList.remove("is-cube-leaving");
    fromView.inert = false;
    toView.classList.remove("is-cube-entering");
  };

  void Promise.allSettled(animations.map((anim) => anim.finished)).then(cleanup);
  return cleanup;
}
