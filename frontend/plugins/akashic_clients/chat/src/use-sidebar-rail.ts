import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type RefObject } from "react";

export const SIDEBAR_RAIL_MIN_REM = 15;
export const SIDEBAR_RAIL_MAX_REM = 26;
export const SIDEBAR_RAIL_STEP_REM = 0.5;
const RAIL_WIDTH_KEY = "akashic.chat.rail-width";
const RAIL_SAMPLES_KEY = "akashic.chat.rail-samples";
const RAIL_COLLAPSED_KEY = "akashic.chat.rail-collapsed";

/** 人体工学拖拽映射常数：平滑磁吸势阱、橡皮筋阻尼与甩手收起阈值。 */
export const RAIL_ERGO = {
  detentLockPx: 6,
  detentRadiusPx: 28,
  detentPower: 1.85,
  rubberC: 0.28,
  rubberMaxPx: 48,
  collapseRatio: 0.54,
  flickVelocityPxMs: 0.55,
  springStiffness: 340,
  springDamping: 30,
} as const;

export type RailDragZone = "normal" | "magnetic" | "rubber" | "collapse";

/**
 * 指针目标宽度 -> 人体工学映射宽度：
 * - 吸附点 ±detentRadiusPx 内：C1 平滑势阱（±detentLockPx 锁定，外围幂次缓入，脱离零跳变）
 * - 低于 minPx：Apple 橡皮筋阻尼 + 降透明度预警，低于 minPx * collapseRatio 标记为即将收起
 */
export function mapErgonomicRailPx(
  unclampedPx: number,
  minPx: number,
  maxPx: number,
  snapTargetPx: number | null,
): { widthPx: number; zone: RailDragZone; opacity: number } {
  if (unclampedPx > maxPx) {
    return { widthPx: maxPx, zone: "normal", opacity: 1 };
  }
  if (snapTargetPx !== null && snapTargetPx >= minPx && snapTargetPx <= maxPx) {
    const delta = unclampedPx - snapTargetPx;
    const absDelta = Math.abs(delta);
    if (absDelta <= RAIL_ERGO.detentRadiusPx) {
      if (absDelta <= RAIL_ERGO.detentLockPx) {
        return { widthPx: snapTargetPx, zone: "magnetic", opacity: 1 };
      }
      const t = (absDelta - RAIL_ERGO.detentLockPx) / (RAIL_ERGO.detentRadiusPx - RAIL_ERGO.detentLockPx);
      const curved = Math.pow(t, RAIL_ERGO.detentPower) * RAIL_ERGO.detentRadiusPx;
      const mapped = Math.min(maxPx, Math.max(minPx, snapTargetPx + Math.sign(delta) * curved));
      return { widthPx: mapped, zone: t < 0.45 ? "magnetic" : "normal", opacity: 1 };
    }
  }
  if (unclampedPx >= minPx) {
    return { widthPx: unclampedPx, zone: "normal", opacity: 1 };
  }
  const under = minPx - unclampedPx;
  const rubber = (RAIL_ERGO.rubberC * under * RAIL_ERGO.rubberMaxPx)
    / (RAIL_ERGO.rubberMaxPx + RAIL_ERGO.rubberC * under);
  const widthPx = Math.max(0, minPx - rubber);
  const willCollapse = unclampedPx <= minPx * RAIL_ERGO.collapseRatio;
  const opacity = willCollapse ? 0.52 : Math.max(0.68, 1 - under / 320);
  return { widthPx, zone: willCollapse ? "collapse" : "rubber", opacity };
}

/** 与 styles.css 中 --chat-rail-width: clamp(16.5rem, 22vw, 19.5rem) 对齐的默认宽度（px）。 */
function defaultRailPx(fontPx: number): number {
  const vw = typeof window !== "undefined" ? window.innerWidth * 0.22 : 16.5 * fontPx;
  return Math.min(19.5 * fontPx, Math.max(16.5 * fontPx, vw));
}

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

export interface RailSample {
  widthPx: number;
  at: number;
}

export interface RailSnapTuning {
  /** 高斯核带宽（px）：落在 2*spread 内的样本互相叠高。 */
  spread: number;
  /** 半衰期（按松手次数计，不按天数）：每过 halfLife 次拖拽旧样本权重减半。 */
  halfLife: number;
  /** 形成磁吸点的最小累积权重（约 3 次近期一致拖拽）。 */
  minWeight: number;
  /** 吸附半径（px）：指针进入 [point - snap, point + snap] 时吸附到偏好宽度。 */
  snap: number;
  /** 这么快之内的再次松手视为同一次微调，覆盖上一条样本。 */
  correctionMs: number;
  /** 最多保留的历史样本条数。 */
  keep: number;
  /** 在吸附区内停顿超过此时长（ms）自动解锁磁吸，进入 1:1 精细微调。 */
  dwellMs: number;
}

export const RAIL_SNAP_DEFAULTS: RailSnapTuning = {
  spread: 8,
  halfLife: 5,
  minWeight: 2.5,
  snap: 10,
  correctionMs: 2000,
  keep: 40,
  dwellMs: 320,
};

export function sampleWeights(samples: readonly RailSample[], halfLife: number): number[] {
  const n = samples.length;
  return samples.map((_, index) => 0.5 ** ((n - 1 - index) / halfLife));
}

export function sampleDensity(
  samples: readonly RailSample[],
  weights: readonly number[],
  widthPx: number,
  spread: number,
): number {
  let sum = 0;
  for (let index = 0; index < samples.length; index += 1) {
    const delta = widthPx - samples[index].widthPx;
    sum += weights[index] * Math.exp(-(delta * delta) / (2 * spread * spread));
  }
  return sum;
}

function sampleSupport(
  samples: readonly RailSample[],
  weights: readonly number[],
  widthPx: number,
  spread: number,
): number {
  return samples.reduce(
    (sum, sample, index) => (Math.abs(sample.widthPx - widthPx) <= 2 * spread ? sum + weights[index] : sum),
    0,
  );
}

function tallestPeak(samples: readonly RailSample[], tuning: RailSnapTuning): { widthPx: number; support: number } {
  const weights = sampleWeights(samples, tuning.halfLife);
  const from = Math.floor(Math.min(...samples.map((sample) => sample.widthPx)));
  const to = Math.ceil(Math.max(...samples.map((sample) => sample.widthPx)));
  let best = from;
  let top = -1;
  for (let x = from; x <= to; x += 1) {
    const d = sampleDensity(samples, weights, x, tuning.spread);
    if (d > top) {
      top = d;
      best = x;
    }
  }
  return { widthPx: best, support: sampleSupport(samples, weights, best, tuning.spread) };
}

/**
 * 计算用户习惯的磁吸点（px）：
 * 只有当最高峰 support >= minWeight 时才形成磁吸点；一旦形成，只要后续最高峰仍在当前吸附区内，
 * 磁吸点像素就保持不动（避免每次拖拽偏移 1px）。
 */
export function favouriteRailWidth(
  samples: readonly RailSample[],
  tuning: RailSnapTuning = RAIL_SNAP_DEFAULTS,
): { widthPx: number; support: number } | null {
  let current: { widthPx: number; support: number } | null = null;
  for (let n = 1; n <= samples.length; n += 1) {
    const seen = samples.slice(0, n);
    const peak = tallestPeak(seen, tuning);
    if (peak.support < tuning.minWeight) {
      current = null;
    } else if (current && Math.abs(peak.widthPx - current.widthPx) <= tuning.snap) {
      current = {
        widthPx: current.widthPx,
        support: sampleSupport(seen, sampleWeights(seen, tuning.halfLife), current.widthPx, tuning.spread),
      };
    } else {
      current = peak;
    }
  }
  return current;
}

export function recordRailSample(
  samples: readonly RailSample[],
  widthPx: number,
  at: number,
  tuning: RailSnapTuning = RAIL_SNAP_DEFAULTS,
): RailSample[] {
  const last = samples[samples.length - 1];
  const corrected = Boolean(last && at - last.at < tuning.correctionMs);
  const next = corrected
    ? [...samples.slice(0, -1), { widthPx, at }]
    : [...samples, { widthPx, at }];
  return next.slice(-tuning.keep);
}

function clampRail(rem: number): number {
  return Math.min(SIDEBAR_RAIL_MAX_REM, Math.max(SIDEBAR_RAIL_MIN_REM, rem));
}

/** 存储值按 0.25rem 取整，避免指针拖拽写入亚像素级噪声。 */
function snapRail(rem: number): number {
  return clampRail(Math.round(rem * 4) / 4);
}

function readRailWidth(): number | null {
  try {
    const value = Number(localStorage.getItem(RAIL_WIDTH_KEY));
    return Number.isFinite(value) && value > 0 ? clampRail(value) : null;
  } catch {
    return null;
  }
}

function readRailSamples(): RailSample[] {
  try {
    const raw = JSON.parse(localStorage.getItem(RAIL_SAMPLES_KEY) ?? "[]") as unknown;
    if (!Array.isArray(raw)) return [];
    return raw.filter((item): item is RailSample => Boolean(item)
      && typeof item === "object"
      && typeof (item as RailSample).widthPx === "number"
      && Number.isFinite((item as RailSample).widthPx)
      && (item as RailSample).widthPx > 0
      && typeof (item as RailSample).at === "number"
      && Number.isFinite((item as RailSample).at)).slice(-RAIL_SNAP_DEFAULTS.keep);
  } catch {
    return [];
  }
}

function readRailCollapsed(): boolean {
  try {
    return localStorage.getItem(RAIL_COLLAPSED_KEY) === "1";
  } catch {
    return false;
  }
}

function rootFontPx(): number {
  return parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
}

const railSyncListeners = new Set<() => void>();
function notifyRailSync(): void {
  for (const listener of railSyncListeners) listener();
}

export interface SidebarRailControl {
  /** 用户覆盖值（rem）；null 表示回到 CSS 的 clamp 默认。 */
  widthRem: number | null;
  /** 已学习的习惯磁吸宽度（px），未达到共识门槛时为 null。 */
  snapPointPx: number | null;
  /** 静置写入点：grid 容器上的 --chat-rail-width。 */
  style: CSSProperties | undefined;
  /** 指针拖拽锚点：按下时记录列宽与指针 x，移动中走人体工学映射（磁吸势阱 + 橡皮筋阻尼）。 */
  dragStart: (clientX: number, widthPx: number, resizerEl?: HTMLElement | null, sidebarEl?: HTMLElement | null) => void;
  /** 拖拽中直写容器列宽并返回当前值（供 aria-valuenow 等展示），不经过 React state。 */
  dragTo: (clientX: number) => number | null;
  /** 拖拽结束：cancelled=true 时仅复原不提交也不触发收起；否则按位置与甩手速度走弹簧收起或落档。 */
  dragEnd: (cancelled?: boolean) => void;
  /** 键盘步进：以当前实际列宽为基准增减 0.5rem（不触发磁吸）。 */
  stepBy: (deltaRem: number, widthPx: number) => void;
  /** 双击复位：移除 inline 覆盖与存储偏好。 */
  reset: () => void;
  /** 宽屏侧栏整列收起；紧凑外壳本来就没有常驻侧栏，不受影响。 */
  collapsed: boolean;
  setCollapsed: (collapsed: boolean) => void;
}

/** 侧栏宽度偏好：静置时只写 --chat-rail-width 一个值；首次渲染前同步读取，挂载无回跳。 */
export function useSidebarRail(shellRef: RefObject<HTMLElement | null>): SidebarRailControl {
  const [widthRem, setWidthRem] = useState<number | null>(readRailWidth);
  const [samples, setSamples] = useState<RailSample[]>(readRailSamples);
  const [collapsed, setCollapsedState] = useState<boolean>(readRailCollapsed);

  // 同页面多空间（Akashic / Herdr 等）与跨标签页共享侧栏宽度、习惯样本与收起状态。
  useEffect(() => {
    const syncFromStorage = () => {
      setWidthRem(readRailWidth());
      setSamples(readRailSamples());
      setCollapsedState(readRailCollapsed());
    };
    const onStorage = (event: StorageEvent) => {
      if (
        event.key === null
        || event.key === RAIL_WIDTH_KEY
        || event.key === RAIL_SAMPLES_KEY
        || event.key === RAIL_COLLAPSED_KEY
      ) {
        syncFromStorage();
      }
    };
    railSyncListeners.add(syncFromStorage);
    window.addEventListener("storage", onStorage);
    return () => {
      railSyncListeners.delete(syncFromStorage);
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  const setCollapsed = useCallback((next: boolean) => {
    setCollapsedState(next);
    try {
      if (next) localStorage.setItem(RAIL_COLLAPSED_KEY, "1");
      else localStorage.removeItem(RAIL_COLLAPSED_KEY);
    } catch {
      /* 存储禁用时只影响本次浏览。 */
    }
    notifyRailSync();
  }, []);
  const favourite = useMemo(() => favouriteRailWidth(samples), [samples]);
  const drag = useRef<{
    x: number;
    widthPx: number;
    defaultPx: number;
    initial: number;
    next: number | null;
    edgePx: number;
    lastUnclampedPx: number;
    lastZone: RailDragZone;
    holding: boolean;
    freeFromPx: number | null;
    stillPx: number;
    dwellTimer: number;
    resizerEl: HTMLElement | null;
    sidebarEl: HTMLElement | null;
    samples: { x: number; t: number }[];
  } | null>(null);
  const springRaf = useRef(0);

  const cancelSpring = useCallback(() => {
    if (springRaf.current) {
      window.cancelAnimationFrame(springRaf.current);
      springRaf.current = 0;
    }
  }, []);

  useEffect(() => () => {
    if (drag.current?.dwellTimer) window.clearTimeout(drag.current.dwellTimer);
    cancelSpring();
  }, [cancelSpring]);

  const commit = useCallback((next: number | null) => {
    setWidthRem(next);
    try {
      if (next === null) localStorage.removeItem(RAIL_WIDTH_KEY);
      else localStorage.setItem(RAIL_WIDTH_KEY, String(next));
    } catch {
      /* 存储禁用时仍允许本次浏览的调整。 */
    }
    notifyRailSync();
  }, []);

  const commitSample = useCallback((edgePx: number) => {
    setSamples((current) => {
      const next = recordRailSample(current, Math.round(edgePx), Date.now());
      try {
        localStorage.setItem(RAIL_SAMPLES_KEY, JSON.stringify(next));
      } catch {
        /* 忽略存储配额限制 */
      }
      return next;
    });
    notifyRailSync();
  }, []);

  // 清拖拽期直写的列宽与透明度：dragEnd、reset、弹簧收尾共用，pointer capture 丢失时也走这里兜底。
  const clearDirect = useCallback((sidebarEl?: HTMLElement | null) => {
    const shell = shellRef.current;
    if (shell) shell.style.gridTemplateColumns = "";
    const aside = sidebarEl ?? shell?.querySelector<HTMLElement>(":scope > .chat-sidebar, :scope > aside");
    if (aside) aside.style.opacity = "";
  }, [shellRef]);

  const applyDirectPx = useCallback((px: number, sidebarEl?: HTMLElement | null, opacity = 1) => {
    // 拖拽中不经过 React state，也不在容器上写自定义属性：自定义属性可被后代继承，
    // 每帧改写会让 24k 后代的样式全量重解析（实测拖拽一帧一次 42k 元素的重算）。
    // 列宽只被容器自己的 grid-template-columns 消费，直写只重算容器一个元素。
    const shell = shellRef.current;
    if (shell) shell.style.gridTemplateColumns = `${Math.max(0, px).toFixed(1)}px minmax(0, 1fr)`;
    const aside = sidebarEl ?? shell?.querySelector<HTMLElement>(":scope > .chat-sidebar, :scope > aside");
    if (aside) aside.style.opacity = opacity >= 0.999 ? "" : opacity.toFixed(3);
  }, [shellRef]);

  const setDirectFlag = useCallback((el: HTMLElement | null, attr: string, value: boolean) => {
    if (!el) return;
    if (value) el.setAttribute(attr, "true");
    else el.removeAttribute(attr);
  }, []);

  /** 临界阻尼弹簧过渡：用于松手后收起、橡皮筋回弹与归位。 */
  const springToPx = useCallback((
    fromPx: number,
    targetPx: number,
    initVelPxS: number,
    sidebarEl: HTMLElement | null,
    onDone: () => void,
  ) => {
    cancelSpring();
    if (prefersReducedMotion() || Math.abs(fromPx - targetPx) < 1) {
      clearDirect(sidebarEl);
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
        springRaf.current = 0;
        clearDirect(sidebarEl);
        onDone();
        return;
      }
      const clamped = Math.max(0, pos);
      const opacity = targetPx === 0 ? Math.min(1, clamped / Math.max(24, fromPx)) : 1;
      applyDirectPx(clamped, sidebarEl, opacity);
      springRaf.current = window.requestAnimationFrame(step);
    };
    springRaf.current = window.requestAnimationFrame(step);
  }, [applyDirectPx, cancelSpring, clearDirect]);

  const dragStart = useCallback((
    clientX: number,
    widthPx: number,
    resizerEl: HTMLElement | null = null,
    sidebarEl: HTMLElement | null = null,
  ) => {
    const fontPx = rootFontPx();
    cancelSpring();
    if (drag.current?.dwellTimer) window.clearTimeout(drag.current.dwellTimer);
    setDirectFlag(resizerEl, "data-snapped", false);
    setDirectFlag(resizerEl, "data-collapsing", false);
    const now = performance.now();
    drag.current = {
      x: clientX,
      widthPx,
      defaultPx: defaultRailPx(fontPx),
      initial: snapRail(widthPx / fontPx),
      next: null,
      edgePx: widthPx,
      lastUnclampedPx: widthPx,
      lastZone: "normal",
      holding: false,
      freeFromPx: null,
      stillPx: widthPx,
      dwellTimer: 0,
      resizerEl,
      sidebarEl,
      samples: [{ x: clientX, t: now }],
    };
  }, [cancelSpring, setDirectFlag]);

  const dragTo = useCallback((clientX: number): number | null => {
    const start = drag.current;
    if (!start) return null;
    const fontPx = rootFontPx();
    const minPx = SIDEBAR_RAIL_MIN_REM * fontPx;
    const maxPx = SIDEBAR_RAIL_MAX_REM * fontPx;
    const unclampedPx = start.widthPx + clientX - start.x;
    start.lastUnclampedPx = unclampedPx;

    // 记录最近 80ms 滑动窗口样本，用于松手瞬时甩手速度计算。
    const now = performance.now();
    start.samples.push({ x: clientX, t: now });
    while (start.samples.length > 2 && now - start.samples[0].t > 80) start.samples.shift();

    // 优先使用学习到的习惯宽度；尚未形成习惯时默认吸附到 CSS clamp 默认宽。
    const snapTarget = favourite?.widthPx ?? start.defaultPx;

    // 悬停解锁后的精细微调：绕过磁吸势阱按 1:1 跟随（低于 minPx 时仍走橡皮筋阻尼）。
    if (start.freeFromPx !== null && unclampedPx >= minPx) {
      const finePx = Math.min(maxPx, Math.max(minPx, snapTarget + (unclampedPx - start.freeFromPx)));
      const next = snapRail(finePx / fontPx);
      start.next = next;
      start.edgePx = finePx;
      start.lastZone = "normal";
      setDirectFlag(start.resizerEl, "data-collapsing", false);
      applyDirectPx(finePx, start.sidebarEl, 1);
      return next;
    }

    const mapped = mapErgonomicRailPx(unclampedPx, minPx, maxPx, snapTarget);
    const wasHolding = start.holding;
    const inLock = mapped.zone === "magnetic" && Math.abs(unclampedPx - snapTarget) <= RAIL_ERGO.detentLockPx;
    start.holding = inLock;
    start.lastZone = mapped.zone;
    start.edgePx = mapped.widthPx;
    start.next = snapRail(mapped.widthPx / fontPx);

    setDirectFlag(start.resizerEl, "data-snapped", mapped.zone === "magnetic");
    setDirectFlag(start.resizerEl, "data-collapsing", mapped.zone === "collapse");
    applyDirectPx(mapped.widthPx, start.sidebarEl, mapped.opacity);

    if (!inLock) {
      if (start.dwellTimer) {
        window.clearTimeout(start.dwellTimer);
        start.dwellTimer = 0;
      }
      return start.next;
    }

    // 停留在精准锁定区内超过 dwellMs 自动解锁，方便精细微调。
    if (!wasHolding || Math.abs(unclampedPx - start.stillPx) > 2) {
      start.stillPx = unclampedPx;
      if (start.dwellTimer) window.clearTimeout(start.dwellTimer);
      start.dwellTimer = window.setTimeout(() => {
        const active = drag.current;
        if (!active || !active.holding) return;
        active.freeFromPx = unclampedPx;
        active.holding = false;
        active.dwellTimer = 0;
        setDirectFlag(active.resizerEl, "data-snapped", false);
      }, RAIL_SNAP_DEFAULTS.dwellMs);
    }
    return start.next;
  }, [applyDirectPx, favourite, setDirectFlag]);

  const dragEnd = useCallback((cancelled = false) => {
    const start = drag.current;
    if (!start) return;
    if (start.dwellTimer) window.clearTimeout(start.dwellTimer);
    setDirectFlag(start.resizerEl, "data-snapped", false);
    setDirectFlag(start.resizerEl, "data-collapsing", false);
    drag.current = null;

    if (cancelled) {
      cancelSpring();
      clearDirect(start.sidebarEl);
      return;
    }

    const fontPx = rootFontPx();
    const minPx = SIDEBAR_RAIL_MIN_REM * fontPx;
    const now = performance.now();
    const first = start.samples[0];
    const last = start.samples[start.samples.length - 1];
    // 停住超过 80ms 再松手视为静止释放，不沿用旧速度误判甩手。
    const vx = now - last.t > 80 ? 0 : (last.x - first.x) / Math.max(12, last.t - first.t); // px/ms

    // 过临界点或快速向左甩手 -> 弹簧动画收起侧栏，不覆盖上次展开宽度。
    const flickCollapse = vx < -RAIL_ERGO.flickVelocityPxMs && start.lastUnclampedPx < minPx + 24;
    if (start.lastZone === "collapse" || flickCollapse) {
      springToPx(start.edgePx, 0, Math.min(-180, vx * 550), start.sidebarEl, () => {
        setCollapsed(true);
      });
      return;
    }

    // 停在橡皮筋阻尼区未触发收起 -> 弹簧回弹到最小可用宽。
    if (start.lastZone === "rubber") {
      springToPx(start.edgePx, minPx, 120, start.sidebarEl, () => {
        if (SIDEBAR_RAIL_MIN_REM !== start.initial) {
          commit(SIDEBAR_RAIL_MIN_REM);
          commitSample(minPx);
        }
      });
      return;
    }

    clearDirect(start.sidebarEl);
    // 只在真的拖到了新值才提交：8px 热区上单击（或亚档抖动）不得把当前 clamp 档冻成持久偏好。
    if (start.next !== null && start.next !== start.initial) {
      // 如果落回默认磁吸点且没有自定义习惯，直接清除覆盖回到 CSS 默认 clamp。
      const hitDefault = !favourite && Math.abs(start.edgePx - start.defaultPx) <= RAIL_ERGO.detentLockPx;
      commit(hitDefault ? null : start.next);
      commitSample(start.edgePx);
    }
  }, [cancelSpring, clearDirect, commit, commitSample, favourite, setCollapsed, setDirectFlag, springToPx]);

  const stepBy = useCallback((deltaRem: number, widthPx: number) => {
    commit(snapRail(widthPx / rootFontPx() + deltaRem));
  }, [commit]);

  const reset = useCallback(() => {
    cancelSpring();
    if (drag.current?.dwellTimer) window.clearTimeout(drag.current.dwellTimer);
    drag.current = null;
    clearDirect();
    commit(null);
  }, [cancelSpring, clearDirect, commit]);

  useEffect(() => {
    const root = document.documentElement;
    if (widthRem === null) root.style.removeProperty("--ak-space-rail-width");
    else root.style.setProperty("--ak-space-rail-width", `${widthRem}rem`);
  }, [widthRem]);

  const style = useMemo<CSSProperties | undefined>(() => widthRem === null
    ? undefined
    : { "--chat-rail-width": `${widthRem}rem` } as CSSProperties, [widthRem]);

  return { widthRem, snapPointPx: favourite?.widthPx ?? null, style, dragStart, dragTo, dragEnd, stepBy, reset, collapsed, setCollapsed };
}
