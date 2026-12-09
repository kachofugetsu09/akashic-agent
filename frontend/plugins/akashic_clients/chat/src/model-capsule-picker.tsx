/** 共享模型与思考强度胶囊选择器：供全装 Akashic Chat（models 插件）与 Herdr 共用同一实现与样式。 */
import { Check, Eye, LayoutGrid, Search, Sparkles, Star } from "lucide-react";
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode, type RefObject } from "react";
import "./model-capsule-picker.css";

export interface ChatModelRuntime {
  id: string;
  provider: string;
  model: string;
  sourceId: string;
  sourceName: string;
  icon: string;
  reasoningEffort: string;
  supportedReasoningEfforts: string[];
  roles: string[];
  contextWindow: number;
  inputModalities: string[];
}

export const EFFORT_LABELS: Record<string, string> = {
  none: "关闭",
  minimal: "极低",
  low: "低",
  medium: "中",
  high: "高",
  xhigh: "极高",
  max: "最大",
  ultra: "极限",
};

export function compatibleEffort(runtime: ChatModelRuntime | undefined, current: string): string {
  if (!runtime) return "";
  const supported = runtime.supportedReasoningEfforts;
  if (current && supported.includes(current)) return current;
  if (runtime.reasoningEffort && supported.includes(runtime.reasoningEffort)) return runtime.reasoningEffort;
  if (supported.includes("medium")) return "medium";
  return supported[0] || "";
}

const PANEL_GAP = 8;
const PANEL_MARGIN = 12;
const PANEL_MAX_HEIGHT = 380;
const FAVORITES_KEY = "akashic.chat.model-favorites";

export interface ModelCapsulePickerProps {
  defaultRuntime: string;
  runtimes: ChatModelRuntime[];
  selectedRuntimeId: string;
  selectedEffort: string;
  disabled: boolean;
  onChange: (runtimeId: string, effort: string) => void;
  /** 省略时保持 Akashic 默认「跟随默认模型」首行；传 null 则隐藏跟随行。 */
  follow?: { label: string; detail: string } | null;
  /** 可选触发按钮前置图标（例如 Herdr 的运行器标识）。 */
  triggerPrefix?: ReactNode;
  /** 可选面板底部动作（例如 Compact context）。 */
  footerAction?: { label: string; hint?: string; onClick: () => void; disabled?: boolean };
  /** 面板中状态提示（例如正在排队切换模型）。 */
  statusHint?: string;
}

function CapabilityMarks({ runtime }: { runtime: ChatModelRuntime }) {
  const vision = runtime.inputModalities.some((modality) => modality === "image" || modality === "video");
  const reasoning = runtime.supportedReasoningEfforts.length > 0;
  const ctx = runtime.contextWindow >= 1e6
    ? `${Math.round(runtime.contextWindow / 1e6)}M`
    : runtime.contextWindow >= 1e3 ? `${Math.round(runtime.contextWindow / 1e3)}K` : "";
  if (!vision && !reasoning && !ctx) return null;
  return (
    <>
      {vision ? <Eye size={11} aria-label="多模态输入" /> : null}
      {reasoning ? <Sparkles size={11} aria-label="支持思考强度" /> : null}
      {ctx ? <i title={`${runtime.contextWindow.toLocaleString()} tokens`}>{ctx}</i> : null}
    </>
  );
}

function resolveVisibleRuntime(
  runtimes: ChatModelRuntime[],
  selectedRuntimeId: string,
  defaultRuntime: string,
): { visibleModel: ChatModelRuntime | undefined; defaultModel: ChatModelRuntime | undefined; explicitModel: ChatModelRuntime | undefined } {
  const actualDefault = runtimes.find((runtime) => runtime.id === defaultRuntime);
  const defaultModel = actualDefault || runtimes[0];
  const explicitModel = runtimes.find((runtime) => runtime.id === selectedRuntimeId);
  return { visibleModel: explicitModel || defaultModel, defaultModel, explicitModel };
}

function readFavorites(): string[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(FAVORITES_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === "string") : [];
  } catch {
    return [];
  }
}

type PanelStyle = CSSProperties & Record<"--chat-model-pop-origin", string>;

function useFixedPanelStyle(open: boolean, triggerRef: RefObject<HTMLElement | null>, width: number) {
  const [style, setStyle] = useState<PanelStyle | undefined>();
  useLayoutEffect(() => {
    if (!open) {
      setStyle(undefined);
      return;
    }
    function place() {
      const trigger = triggerRef.current;
      if (!trigger) return;
      const rect = trigger.getBoundingClientRect();
      const spaceAbove = Math.max(0, rect.top - PANEL_GAP - PANEL_MARGIN);
      const spaceBelow = Math.max(0, window.innerHeight - rect.bottom - PANEL_GAP - PANEL_MARGIN);
      const openUp = spaceAbove >= Math.min(PANEL_MAX_HEIGHT, 280) || spaceAbove >= spaceBelow;
      const maxHeight = Math.min(PANEL_MAX_HEIGHT, Math.max(spaceAbove, spaceBelow));
      // 静底栏右侧锚定时优先右对齐面板，防止弹出层越过右侧阅读边线。
      const preferRight = rect.left + rect.width / 2 > window.innerWidth / 2;
      const desiredLeft = preferRight ? rect.right - width : rect.left;
      const left = Math.max(PANEL_MARGIN, Math.min(desiredLeft, window.innerWidth - width - PANEL_MARGIN));
      const originX = Math.max(8, Math.min(rect.left + rect.width / 2 - left, width - 8));
      setStyle(
        openUp
          ? { left, width, maxHeight, bottom: window.innerHeight - rect.top + PANEL_GAP, top: "auto", "--chat-model-pop-origin": `${originX}px bottom` }
          : { left, width, maxHeight, top: rect.bottom + PANEL_GAP, bottom: "auto", "--chat-model-pop-origin": `${originX}px top` },
      );
    }
    place();
    window.addEventListener("resize", place);
    const chat = triggerRef.current?.closest("[data-chat-width]");
    const observer = chat ? new ResizeObserver(place) : null;
    if (chat) observer?.observe(chat);
    window.addEventListener("scroll", place);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place);
      observer?.disconnect();
    };
  }, [open, triggerRef, width]);
  return style;
}

function PickerSheetScrim({ onClose }: { onClose: () => void }) {
  return <div className="picker-sheet-scrim" aria-hidden="true"
    onPointerDown={(event) => event.preventDefault()} onClick={onClose} />;
}

function useDismissLayer(open: boolean, rootRef: RefObject<HTMLElement | null>, onClose: (restoreFocus: boolean) => void) {
  useEffect(() => {
    if (!open) return;
    function closeOnPointer(event: PointerEvent) {
      if (!rootRef.current?.contains(event.target as Node)) onClose(false);
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      const active = document.activeElement;
      onClose(active === document.body || !!rootRef.current?.contains(active));
    }
    document.addEventListener("pointerdown", closeOnPointer);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnPointer);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open, rootRef, onClose]);
}

function Highlight({ text, needle }: { text: string; needle: string }) {
  const at = needle ? text.toLowerCase().indexOf(needle) : -1;
  if (at < 0) return <>{text}</>;
  return <>{text.slice(0, at)}<mark>{text.slice(at, at + needle.length)}</mark>{text.slice(at + needle.length)}</>;
}

interface ModelRowProps {
  id: string;
  runtime: ChatModelRuntime;
  needle: string;
  selected: boolean;
  active: boolean;
  favorite: boolean;
  showSource: boolean;
  onActive: () => void;
  onChoose: () => void;
  onToggleFavorite: () => void;
}

function ModelRow({ id, runtime, needle, selected, active, favorite, showSource, onActive, onChoose, onToggleFavorite }: ModelRowProps) {
  return (
    <div id={id} role="option" aria-selected={selected} data-active={active || undefined}
      aria-description={favorite ? "已收藏" : undefined}
      className={`model-picker__row model-picker__option ${selected ? "is-selected" : ""}`}
      onPointerMove={active ? undefined : onActive} onClick={onChoose}>
      <span className="model-picker__copy">
        <strong><Highlight text={runtime.model} needle={needle} /></strong>
        <span className="model-picker__meta">
          <CapabilityMarks runtime={runtime} />
          {showSource ? <em>{runtime.sourceName}</em> : null}
        </span>
      </span>
      <span
        className={`model-picker__star ${favorite ? "is-favorite" : ""}`}
        title={`${favorite ? "取消收藏" : "收藏"}（Ctrl+D）`}
        aria-hidden="true"
        onClick={(event) => {
          event.stopPropagation();
          onToggleFavorite();
        }}
      >
        <Star size={13} />
      </span>
      <Check size={14} className="model-picker__check" aria-hidden="true" />
    </div>
  );
}

type PickerScope = { kind: "all" } | { kind: "favorites" } | { kind: "source"; id: string };

interface PickerSource {
  id: string;
  name: string;
  icon: string;
  models: ChatModelRuntime[];
}

export interface ModelPickerBodyProps {
  runtimes: ChatModelRuntime[];
  selectedId: string;
  follow: { label: string; detail: string } | null;
  onChoose: (runtimeId: string) => void;
}

function pickerSources(runtimes: ChatModelRuntime[], selectedId: string): PickerSource[] {
  const sources = new Map<string, PickerSource>();
  for (const runtime of runtimes) {
    const id = runtime.sourceId || runtime.sourceName;
    const source = sources.get(id) ?? { id, name: runtime.sourceName || runtime.provider, icon: runtime.icon, models: [] };
    source.models.push(runtime);
    sources.set(id, source);
  }
  const pinned = (models: ChatModelRuntime[]) => models.some((runtime) => runtime.id === selectedId);
  return [...sources.values()]
    .map((source) => ({ ...source, models: [...source.models].sort((a, b) => Number(b.id === selectedId) - Number(a.id === selectedId)) }))
    .sort((a, b) => Number(pinned(b.models)) - Number(pinned(a.models)));
}

function useFavorites(): [Set<string>, (runtimeId: string) => void] {
  const [favorites, setFavorites] = useState<string[]>(readFavorites);
  const toggle = (runtimeId: string) => {
    setFavorites((current) => {
      const next = current.includes(runtimeId) ? current.filter((id) => id !== runtimeId) : [...current, runtimeId];
      try {
        localStorage.setItem(FAVORITES_KEY, JSON.stringify(next));
      } catch (error) {
        if (!(error instanceof DOMException)) throw error;
      }
      return next;
    });
  };
  return [useMemo(() => new Set(favorites), [favorites]), toggle];
}

function PickerRail({ sources, scope, onScope }: { sources: PickerSource[]; scope: PickerScope; onScope: (scope: PickerScope) => void }) {
  const item = (key: string, label: string, active: boolean, next: PickerScope, mark: ReactNode) => (
    <button key={key} type="button" className="model-picker__rail-item" title={label} aria-label={label} aria-pressed={active}
      onClick={() => onScope(next)}>{mark}</button>
  );
  return (
    <nav className="model-picker__rail" aria-label="按来源筛选">
      {item("all", "全部来源", scope.kind === "all", { kind: "all" }, <LayoutGrid size={15} aria-hidden="true" />)}
      {item("fav", "收藏", scope.kind === "favorites", { kind: "favorites" }, <Star size={15} aria-hidden="true" />)}
      <span className="model-picker__rail-rule" aria-hidden="true" />
      {sources.map((source) => item(`s:${source.id}`, source.name, scope.kind === "source" && scope.id === source.id,
        { kind: "source", id: source.id },
        source.icon ? <img src={source.icon} alt="" aria-hidden="true" /> : <span aria-hidden="true">{source.name.slice(0, 1).toUpperCase()}</span>))}
    </nav>
  );
}

interface PickerOption {
  key: string;
  runtimeId: string;
}

interface PickerView {
  needle: string;
  sources: PickerSource[];
  groups: PickerSource[];
  favorites: ChatModelRuntime[];
  showFollow: boolean;
  options: PickerOption[];
}

function searchRank(runtime: ChatModelRuntime, needle: string): number {
  const name = runtime.model.toLowerCase();
  return name.startsWith(needle) || name.includes(`/${needle}`) ? 0 : 1;
}

function pickerView(runtimes: ChatModelRuntime[], selectedId: string, query: string, scope: PickerScope,
  favoriteSet: Set<string>, hasFollow: boolean): PickerView {
  const needle = query.trim().toLowerCase();
  const sources = pickerSources(runtimes, selectedId);
  const matches = (runtime: ChatModelRuntime) => !needle || `${runtime.model} ${runtime.sourceName}`.toLowerCase().includes(needle);
  const ranked = (models: ChatModelRuntime[]) => needle
    ? models.filter(matches).sort((a, b) => searchRank(a, needle) - searchRank(b, needle)) : models;
  const groups = scope.kind === "favorites" ? [] : sources
    .filter((source) => scope.kind === "all" || source.id === scope.id)
    .map((source) => ({ ...source, models: ranked(source.models) }))
    .filter((source) => source.models.length);
  const favorites = scope.kind === "source" ? [] : ranked(sources.flatMap((source) => source.models).filter((runtime) => favoriteSet.has(runtime.id)));
  const showFollow = hasFollow && scope.kind === "all" && !needle;
  const options: PickerOption[] = [
    ...(showFollow ? [{ key: "follow", runtimeId: "" }] : []),
    ...favorites.map((runtime) => ({ key: `fav:${runtime.id}`, runtimeId: runtime.id })),
    ...groups.flatMap((source) => source.models.map((runtime) => ({ key: `m:${runtime.id}`, runtimeId: runtime.id }))),
  ];
  return { needle, sources, groups, favorites, showFollow, options };
}

function nextActiveKey(options: PickerOption[], current: string, key: string, empty: boolean): string | null {
  const index = options.findIndex((option) => option.key === current);
  if (key === "ArrowDown") return options[(index + 1) % options.length]?.key ?? null;
  if (key === "ArrowUp") return options[(index - 1 + options.length) % options.length]?.key ?? null;
  if (empty && key === "Home") return options[0]?.key ?? null;
  if (empty && key === "End") return options.at(-1)?.key ?? null;
  return null;
}

export function ModelPickerBody({ runtimes, selectedId, follow, onChoose }: ModelPickerBodyProps) {
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState<PickerScope>({ kind: "all" });
  const [favoriteSet, toggleFavorite] = useFavorites();
  const baseId = useId();
  const searchRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const view = useMemo(() => pickerView(runtimes, selectedId, query, scope, favoriteSet, Boolean(follow)),
    [runtimes, selectedId, query, scope, favoriteSet, follow]);
  const [activeKey, setActiveKey] = useState(() => view.options.find((option) => option.runtimeId === selectedId)?.key ?? "");
  const active = view.options.some((option) => option.key === activeKey) ? activeKey : view.options[0]?.key ?? "";
  const optionId = (key: string) => `${baseId}-${key}`;

  useEffect(() => {
    const coarse = window.matchMedia("(pointer: coarse)").matches;
    (coarse ? listRef.current : searchRef.current)?.focus({ preventScroll: true });
  }, []);
  useLayoutEffect(() => {
    if (active) document.getElementById(`${baseId}-${active}`)?.scrollIntoView({ block: "nearest" });
  }, [active, baseId]);

  function onNavKey(event: React.KeyboardEvent<HTMLElement>) {
    const fromSearch = event.target === searchRef.current;
    if (!fromSearch && event.target !== listRef.current) return;
    if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return;
    const current = view.options.find((option) => option.key === active);
    const next = view.options.length ? nextActiveKey(view.options, active, event.key, !fromSearch || !query) : null;
    if (next !== null) {
      event.preventDefault();
      setActiveKey(next);
    } else if (event.key === "Enter" && current) {
      event.preventDefault();
      onChoose(current.runtimeId);
    } else if (event.key.toLowerCase() === "d" && (event.ctrlKey || event.metaKey) && current?.runtimeId) {
      event.preventDefault();
      toggleFavorite(current.runtimeId);
    } else if (event.key === "Escape" && query) {
      event.preventDefault();
      event.stopPropagation();
      setQuery("");
    }
  }

  return (
    <div className={`model-picker__body ${view.sources.length > 1 ? "has-rail" : ""}`} onKeyDown={onNavKey}>
      <div className="model-picker__search">
        <Search size={14} aria-hidden="true" />
        <input ref={searchRef} value={query} role="combobox" aria-expanded="true" aria-autocomplete="list"
          aria-controls={`${baseId}-list`} aria-activedescendant={active ? optionId(active) : undefined}
          onChange={(event) => { setQuery(event.target.value); setActiveKey(""); }}
          placeholder={view.sources.length > 1 ? "搜索模型或来源" : "搜索模型"} aria-label="搜索模型" />
      </div>
      {view.sources.length > 1 ? <PickerRail sources={view.sources} scope={scope} onScope={(next) => { setScope(next); setActiveKey(""); }} /> : null}
      <PickerList listRef={listRef} view={view} baseId={baseId} active={active} selectedId={selectedId} follow={follow} scope={scope}
        favoriteSet={favoriteSet} onActive={setActiveKey} onChoose={onChoose} onToggleFavorite={toggleFavorite} />
    </div>
  );
}

interface PickerListProps {
  listRef: RefObject<HTMLDivElement | null>;
  view: PickerView;
  baseId: string;
  active: string;
  selectedId: string;
  follow: ModelPickerBodyProps["follow"];
  scope: PickerScope;
  favoriteSet: Set<string>;
  onActive: (key: string) => void;
  onChoose: (runtimeId: string) => void;
  onToggleFavorite: (runtimeId: string) => void;
}

function PickerList({ listRef, view, baseId, active, selectedId, follow, scope, favoriteSet, onActive, onChoose, onToggleFavorite }: PickerListProps) {
  const row = (key: string, runtime: ChatModelRuntime, showSource: boolean) => (
    <ModelRow key={key} id={`${baseId}-${key}`} runtime={runtime} needle={view.needle} selected={runtime.id === selectedId}
      active={active === key} favorite={favoriteSet.has(runtime.id)} showSource={showSource} onActive={() => onActive(key)}
      onChoose={() => onChoose(runtime.id)} onToggleFavorite={() => onToggleFavorite(runtime.id)} />
  );
  return (
    <div ref={listRef} className="model-picker__list" id={`${baseId}-list`} role="listbox" aria-label="可选模型" tabIndex={0}
      aria-activedescendant={active ? `${baseId}-${active}` : undefined}>
      {view.showFollow && follow ? (
        <div id={`${baseId}-follow`} role="option" aria-selected={!selectedId} data-active={active === "follow" || undefined}
          className={`model-picker__option model-picker__follow ${!selectedId ? "is-selected" : ""}`}
          onPointerMove={() => onActive("follow")} onClick={() => onChoose("")}>
          <span className="model-picker__copy">
            <strong>{follow.label}</strong>
            <span className="model-picker__meta"><em>{follow.detail}</em></span>
          </span>
          <Check size={14} className="model-picker__check" aria-hidden="true" />
        </div>
      ) : null}
      {view.favorites.length ? (
        <div className="model-picker__group" role="group" aria-labelledby={`${baseId}-fav`}>
          <div className="model-picker__group-title" role="presentation" id={`${baseId}-fav`}><Star size={12} aria-hidden="true" />收藏</div>
          {view.favorites.map((runtime) => row(`fav:${runtime.id}`, runtime, true))}
        </div>
      ) : null}
      {view.groups.map((source, index) => (
        <div className="model-picker__group" role="group" aria-labelledby={`${baseId}-g${index}`} key={source.id}>
          <div className="model-picker__group-title" role="presentation" id={`${baseId}-g${index}`}>
            {source.icon ? <img className="model-picker__group-icon" src={source.icon} alt="" aria-hidden="true" /> : null}
            {source.name}
          </div>
          {source.models.map((runtime) => row(`m:${runtime.id}`, runtime, false))}
        </div>
      ))}
      {!view.options.length ? (
        <p className="model-picker__empty">{scope.kind === "favorites" && !view.needle ? "还没有收藏；点模型行右侧的星标，或按 Ctrl+D 收藏高亮行" : "没有匹配的模型"}</p>
      ) : null}
    </div>
  );
}

function EffortTag({ effort }: { effort: string }) {
  return <span className="model-picker__effort-tag" aria-hidden="true">· {EFFORT_LABELS[effort] || effort}</span>;
}

function EffortRow({ runtime, effort, explicit, onChange }: { runtime: ChatModelRuntime; effort: string; explicit: boolean;
  onChange: (runtimeId: string, effort: string) => void }) {
  const name = useId();
  return (
    <div className="model-picker__effort">
      <div className="model-picker__effort-row" role="radiogroup" aria-label={`${runtime.model} 的思考强度`}>
        <span className="model-picker__effort-label" aria-hidden="true">思考</span>
        {runtime.supportedReasoningEfforts.map((level) => (
          <label key={level} className="model-picker__effort-option">
            <input type="radio" name={name} value={level} checked={level === effort} onChange={() => onChange(runtime.id, level)} />
            {EFFORT_LABELS[level] || level}
          </label>
        ))}
      </div>
      {!explicit ? <p className="model-picker__effort-hint">选择强度会把 {runtime.model} 固定到当前会话</p> : null}
    </div>
  );
}

const MODEL_BRAND_TOKENS: Record<string, string> = {
  gpt: "GPT",
  glm: "GLM",
  deepseek: "DeepSeek",
  kimi: "Kimi",
  grok: "Grok",
  claude: "Claude",
  gemini: "Gemini",
  qwen: "Qwen",
  llama: "Llama",
  mistral: "Mistral",
  longcat: "LongCat",
  minimax: "MiniMax",
  doubao: "Doubao",
  step: "Step",
  yi: "Yi",
  vl: "VL",
  omni: "Omni",
  ai: "AI",
  o1: "o1",
  o3: "o3",
  o4: "o4",
};

const HYPHEN_VERSION_BRANDS = new Set(["GPT", "GLM", "o1", "o3", "o4"]);

/**
 * 面向多源海量线上模型的安全短名格式化：
 * - 已有自然大小写/空格的名称（如 GPT-6 Luna、Claude Opus 4.6）仅精简冗余 Claude 前缀；
 * - 原始 kebab slug（deepseek-v4-flash、kimi-k2.7-code、glm-5.3-flash、agy-tui/gemini-4-hydrogen 等）
 *   保留完整家族辨识度、剔除 provider/ 与日期后缀，转为自然词组，避免同名冲突。
 */
export function formatModelDisplayName(rawModel: string): string {
  const trimmed = rawModel.trim();
  if (!trimmed) return "";
  const stripped = trimmed.slice(trimmed.lastIndexOf("/") + 1) || trimmed;

  // 若上游已提供含空格的自然展示名，保留原意（Claude 系列对照 Claude Desktop 去掉冗余 "Claude " 前缀）
  if (/\s/.test(stripped) && /[A-Z]/.test(stripped)) {
    return stripped.replace(/^Claude\s+(?=(?:Opus|Sonnet|Haiku)\b)/i, "").trim();
  }

  // 去掉尾部日期戳 (-20250929) 与 -latest
  const withoutDate = stripped.replace(/-\d{8}(?=$|\s|\[)/, "").replace(/-latest$/i, "");

  // Claude 系列专门规整：claude-opus-4-6[1m] -> Opus 4.6 (1M)
  const claudeMatch = withoutDate.match(/^claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?:\[([^\]]+)\])?$/i);
  if (claudeMatch) {
    const [, family, major, minor, ctx] = claudeMatch;
    const fam = family[0].toUpperCase() + family.slice(1).toLowerCase();
    const ver = minor ? `${major}.${minor}` : major;
    return ctx ? `${fam} ${ver} (${ctx.toUpperCase()})` : `${fam} ${ver}`;
  }

  // 通用 kebab slug 词元美化
  const rawTokens = withoutDate.split("-").filter(Boolean);
  if (!rawTokens.length) return stripped;

  const formatted = rawTokens.map((tok) => {
    const lower = tok.toLowerCase();
    if (MODEL_BRAND_TOKENS[lower]) return MODEL_BRAND_TOKENS[lower];
    // 版本/代号词元：v4 / k2.7 / hy4 / r1 / v3.2 -> 大写字母前缀
    if (/^[a-z]{1,2}\d+(?:\.\d+)*$/i.test(tok)) return tok.toUpperCase();
    // 纯数字或小数版本原样保留
    if (/^\d+(?:\.\d+)*$/.test(tok)) return tok;
    return lower[0].toUpperCase() + lower.slice(1);
  });

  // 保留 GPT-6 / GLM-5.3 / o3-mini 等惯用连字符，其余用空格分隔
  let result = formatted[0];
  for (let i = 1; i < formatted.length; i += 1) {
    const prev = formatted[i - 1];
    const curr = formatted[i];
    if (i === 1 && HYPHEN_VERSION_BRANDS.has(prev) && /^\d/.test(curr)) {
      result += `-${curr}`;
    } else {
      result += ` ${curr}`;
    }
  }
  return result || stripped;
}

function triggerLabel(model: string, hasSelection: boolean, pinned: boolean): string {
  if (!hasSelection) return pinned ? "所选模型不可用" : "选择对话模型";
  return formatModelDisplayName(model);
}

export function ModelCapsulePicker({
  defaultRuntime,
  runtimes,
  selectedRuntimeId,
  selectedEffort,
  disabled,
  onChange,
  follow,
  triggerPrefix,
  footerAction,
  statusHint,
}: ModelCapsulePickerProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const { visibleModel, defaultModel, explicitModel } = resolveVisibleRuntime(runtimes, selectedRuntimeId, defaultRuntime);
  const multiSource = new Set(runtimes.map((runtime) => runtime.sourceId)).size > 1;
  const panelStyle = useFixedPanelStyle(open, triggerRef, multiSource ? 380 : 320);

  const closePicker = (restoreFocus: boolean) => {
    setOpen(false);
    if (restoreFocus) triggerRef.current?.focus({ preventScroll: true });
  };
  useDismissLayer(open, rootRef, closePicker);

  if (!visibleModel || !defaultModel) return null;

  function choose(runtimeId: string) {
    const runtime = runtimes.find((item) => item.id === runtimeId);
    onChange(runtimeId, runtime ? compatibleEffort(runtime, selectedEffort) : "");
    closePicker(true);
  }

  const hasSelection = Boolean(selectedRuntimeId ? explicitModel : runtimes.find((runtime) => runtime.id === defaultRuntime));
  const fullModelName = `${visibleModel.model}`;
  const selectionLabel = triggerLabel(fullModelName, hasSelection, Boolean(selectedRuntimeId || defaultRuntime));
  const effort = hasSelection ? compatibleEffort(visibleModel, selectedEffort) : "";
  const effortText = effort ? `，思考强度 ${EFFORT_LABELS[effort] || effort}` : "";
  const resolvedFollow = follow === undefined
    ? { label: "跟随默认模型", detail: `${defaultModel.model} · ${defaultModel.sourceName}` }
    : follow;

  return (
    <div ref={rootRef} className={`model-picker ${open ? "is-open" : ""} ${explicitModel ? "is-pinned" : ""}`} data-chat-raise-composer={open ? "" : undefined}>
      <button
        ref={triggerRef}
        type="button"
        className="model-picker__trigger"
        aria-expanded={open}
        title={hasSelection ? `${fullModelName} · ${visibleModel.sourceName}${effortText}` : undefined}
        aria-label={hasSelection ? `选择模型，当前 ${selectionLabel}${effortText}` : selectionLabel}
        disabled={disabled}
        onClick={() => {
          if (open) closePicker(false);
          else setOpen(true);
        }}
      >
        {triggerPrefix}
        {multiSource && visibleModel.icon ? <img className="model-picker__group-icon" src={visibleModel.icon} alt="" aria-hidden="true" /> : null}
        <span className="model-picker__name"><bdi>{selectionLabel}</bdi></span>
        {effort && visibleModel.supportedReasoningEfforts.length > 0 ? <EffortTag effort={effort} /> : null}
      </button>
      {open && panelStyle ? (
        <div className="model-picker__panel" role="dialog" aria-label="选择模型" style={panelStyle}>
          <ModelPickerBody runtimes={runtimes} selectedId={selectedRuntimeId} onChoose={choose} follow={resolvedFollow} />
          {effort ? <EffortRow runtime={visibleModel} effort={effort} explicit={Boolean(explicitModel)} onChange={onChange} /> : null}
          {statusHint ? <p className="model-picker__effort-hint" style={{ padding: "0 10px 6px" }}>{statusHint}</p> : null}
          {footerAction ? (
            <div className="model-picker__footer-action">
              <button
                type="button"
                className="model-picker__footer-btn"
                disabled={footerAction.disabled}
                onClick={() => {
                  closePicker(false);
                  footerAction.onClick();
                }}
              >
                <span>{footerAction.label}</span>
                {footerAction.hint ? <span style={{ color: "var(--ak-ink-muted)" }}>{footerAction.hint}</span> : null}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}
      {open ? <PickerSheetScrim onClose={() => closePicker(false)} /> : null}
    </div>
  );
}
