import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { createRoot } from "react-dom/client";
import { createPortal } from "react-dom";
import type { WebHostContextV1, WebResource, WebUiDisposer } from "@akashic/web-ui-v1";
import type { RenderSettingsRoute, ShellSettingsRenderProps } from "@akashic/shell-ui-v1";
import { Confirm, request, type EmbedProps, type Status } from "@akashic/plugin-kit/configuration";
import { akashicBrandIcon } from "@akashic/plugin-kit/brand";
import "./style.css";

/** 初始配置是引导清单：勾选列表图标，不复用通用设置齿轮。 */
const onboardingIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/></svg>';
/** 看过引导（完成或“稍后再说”）后不再自动弹出；设置里的“新手引导”仍可随时打开。 */
const SEEN_KEY = "akashic.onboarding.seen";
const brandMask = { WebkitMaskImage: `url(${akashicBrandIcon})`, maskImage: `url(${akashicBrandIcon})` };

interface Step { id: string; title: string; group: string; group_title: string; route: string; }
interface PreviewLine { speaker: string; text: string; }
interface Group { key: string; title: string; required: boolean; installs: boolean; pitch: string; benefit: string; default_on?: boolean; caution?: string; preview: PreviewLine[]; }
interface Catalog { steps: Step[]; groups: Group[]; }
interface StepStatus extends Partial<Status> { fault?: string; running?: boolean; }
type Statuses = Record<string, StepStatus>;
type Snapshot = {catalog: Catalog; statuses: Statuses};
type Navigation = WebHostContextV1["navigation"];
type Phase = { kind: "welcome" } | { kind: "group"; key: string } | { kind: "abilities" } | { kind: "done" };
/** 界面换代会重建整个外框：换代前记下走到哪一步，新外框里接着走（只认一分钟内的记录）。 */
const RESUME_KEY = "akashic.onboarding.resume";
interface Resume { phase: string; planned: string[] | null; installs: string[]; at: number; }

function ready(status?: StepStatus): boolean {
  return !!status && !status.fault && status.enabled === true && status.ready === true;
}
function settled(status?: StepStatus): boolean {
  return !!status && !status.fault && (status.ready === true || status.enabled === false || status.blocked === true);
}
// 能力卡只列可选能力；“会安装插件”的分组（选择功能）是单独一步。
function isAbility(group: Group): boolean {
  return !group.required && !group.installs;
}
function phaseId(phase: Phase): string {
  return phase.kind === "group" ? `group:${phase.key}` : phase.kind;
}
function saveResume(resume: Omit<Resume, "at">): void {
  try { window.sessionStorage.setItem(RESUME_KEY, JSON.stringify({...resume, at: Date.now()})); } catch { /* 存不了就从头开始 */ }
}
function takeResume(): Resume | null {
  try {
    const raw = window.sessionStorage.getItem(RESUME_KEY);
    window.sessionStorage.removeItem(RESUME_KEY);
    const resume = raw ? JSON.parse(raw) as Resume : null;
    return resume && Date.now() - resume.at < 60_000 ? resume : null;
  } catch { return null; }
}
function hasResume(): boolean {
  try {
    const raw = window.sessionStorage.getItem(RESUME_KEY);
    return !!raw && Date.now() - (JSON.parse(raw) as Resume).at < 60_000;
  } catch { return false; }
}
function readSeen(): boolean {
  try { return window.localStorage.getItem(SEEN_KEY) === "1"; } catch { return false; }
}
function markSeen(): void {
  try { window.localStorage.setItem(SEEN_KEY, "1"); } catch { /* 存储不可用时下次仍会弹出，不影响使用 */ }
}

async function readCatalog(ctx: WebHostContextV1, signal: AbortSignal): Promise<Snapshot> {
  const catalog = await request<Catalog>(ctx, "/api/dashboard/onboarding/catalog", {signal});
  const entries = await Promise.all(catalog.steps.map(async step => {
    // The entry proxy rejects encoded slashes; keep path separators literal.
    const keyPath = step.id.split("/").map(encodeURIComponent).join("/");
    try { return [step.id, await request<StepStatus>(ctx, `/api/dashboard/onboarding/status/${keyPath}`, {signal})] as const; }
    catch (reason) { return [step.id, {fault: reason instanceof Error ? reason.message : String(reason)}] as const; }
  }));
  return {catalog, statuses: Object.fromEntries(entries)};
}

/** 首跑自动打开时置位：本分节下一次渲染直接进入整屏流程，结束后连同设置一起关闭。 */
const firstRun = { pending: false };

// 首次打开且必需能力未就绪时，经 hash 深链接让 Shell 打开本分节；不抢已有的深链接。
// 界面换代前引导正在进行时，换代后直接续上（hash 由宿主保留）。
async function openOnFirstRun(data: WebResource<Snapshot>): Promise<void> {
  if (hasResume()) { firstRun.pending = true; if (!window.location.hash) window.location.hash = "onboarding"; return; }
  if (readSeen() || window.location.hash) return;
  const {catalog, statuses} = await data.refresh();
  const required = new Set(catalog.groups.filter(group => group.required).map(group => group.key));
  const installs = new Set(catalog.groups.filter(group => group.installs).map(group => group.key));
  const missing = catalog.steps.some(step => (required.has(step.group) || installs.has(step.group)) && !ready(statuses[step.id]) && !statuses[step.id]?.fault);
  if (missing && !window.location.hash) { firstRun.pending = true; window.location.hash = "onboarding"; }
}

export function activate(ctx: WebHostContextV1): WebUiDisposer {
  // 目录与各步状态随模块保留（ADR 0127）：再次打开新手引导先画上次的状态，后台再核对。
  const data = ctx.data.resource<Snapshot>("catalog", signal => readCatalog(ctx, signal));
  void openOnFirstRun(data).catch(() => { /* 首跑探测失败只是不自动弹出，入口仍在设置里 */ });
  return ctx.ui.inject("shell.settings.v1", mount => mount.register({
    id: "onboarding", label: "新手引导", route: "onboarding", iconSvg: onboardingIcon, order: 90,
    render(host, _view, props) {
      const { pages, renderRoute, close } = (props ?? {}) as ShellSettingsRenderProps;
      // 引导是整屏图层，放进独立容器；容器复用本 entry 的样式归属。
      const surfaceHost = document.createElement("div");
      const releaseStyle = pages.style("onboarding", surfaceHost);
      document.body.appendChild(surfaceHost);
      const root = createRoot(host);
      // 换代时新模块先激活、旧引导后写续接记录，所以续接要在真正渲染时再看一次。
      const auto = firstRun.pending || hasResume();
      firstRun.pending = false;
      root.render(<OnboardingSection data={data} navigation={ctx.navigation} branding={ctx.branding} renderRoute={renderRoute} close={close} surfaceHost={surfaceHost} auto={auto} />);
      return () => { root.unmount(); releaseStyle(); surfaceHost.remove(); };
    },
  }));
}

// 由目录推导流程：欢迎 → 必需分组 → 选择功能（安装插件）→ 能力挑选 → 待设置的分组 → 完成。
// planned 在离开能力页时定格，保存成功后不会因分组变为就绪而跳步；installs 在打开时定格，装完也不消失。
function phasesOf(catalog: Catalog, statuses: Statuses, chosen: ReadonlySet<string>, planned: ReadonlySet<string> | null,
  installs: ReadonlySet<string>): Phase[] {
  const optional = catalog.groups.filter(isAbility);
  const pending = optional.filter(group => planned ? planned.has(group.key) : chosen.has(group.key) && !groupReady(catalog, statuses, group.key));
  return [
    {kind: "welcome"},
    ...catalog.groups.filter(group => group.required).map(group => ({kind: "group", key: group.key}) as const),
    ...catalog.groups.filter(group => installs.has(group.key)).map(group => ({kind: "group", key: group.key}) as const),
    ...(optional.length ? [{kind: "abilities"} as const] : []),
    ...pending.map(group => ({kind: "group", key: group.key}) as const),
    {kind: "done"},
  ];
}

// 默认选中：插件声明默认打开、且未被明确关闭的可选能力；已经设好的照常选中，已关闭的保持关闭。
function initialChoice(catalog: Catalog, statuses: Statuses): Set<string> {
  return new Set(catalog.groups.filter(group => isAbility(group)
    && (group.default_on !== false || groupReady(catalog, statuses, group.key))
    && !catalog.steps.filter(step => step.group === group.key).some(step => statuses[step.id]?.enabled === false))
    .map(group => group.key));
}

// 读取目录与各步状态；打开、保存后与窗口回到前台时重读，不轮询。
function useCatalog(data: WebResource<Snapshot>) {
  const snapshot = useSyncExternalStore(data.subscribe, () => data.current);
  const failure = useSyncExternalStore(data.subscribe, () => data.error);
  const [chosen, setChosenState] = useState<Set<string> | null>(() => snapshot ? initialChoice(snapshot.catalog, snapshot.statuses) : null);
  // 用户动过勾选之前，默认勾选跟着最新核对结果走：缓存里的旧状态不能定死默认值。
  const touched = useRef(false);
  const setChosen = useCallback((update: (current: Set<string> | null) => Set<string>) => { touched.current = true; setChosenState(update); }, []);
  // 保存后要看到写入后的状态：开新读取，不并入写入前就在途的那次。
  const refresh = useCallback(async () => { await data.refresh({fresh: true}).catch(() => undefined); }, [data]);
  useEffect(() => {
    const load = () => { void data.refresh().catch(() => undefined); };
    load();
    window.addEventListener("focus", load);
    return () => window.removeEventListener("focus", load);
  }, [data]);
  useEffect(() => { if (snapshot && !touched.current) setChosenState(initialChoice(snapshot.catalog, snapshot.statuses)); }, [snapshot]);
  // 有上次的内容也照常报核对失败：界面上的状态可能已经过时。
  const error = failure ? `读取引导失败：${failure.message}` : "";
  return {catalog: snapshot?.catalog ?? null, statuses: snapshot?.statuses ?? {}, chosen, setChosen, error, refresh};
}

// 设置里的“新手引导”分节：平时是能力概览，可从这里重走整屏流程；首跑自动进入流程。
function OnboardingSection({data, navigation, branding, renderRoute, close, surfaceHost, auto}: {
  data: WebResource<Snapshot>; navigation: Navigation; branding?: WebHostContextV1["branding"]; renderRoute?: RenderSettingsRoute; close?: () => void; surfaceHost: HTMLElement; auto: boolean;
}) {
  const [running, setRunning] = useState(auto);
  const {catalog, statuses, error, refresh} = useCatalog(data);
  const failedSteps = catalog?.steps.filter(step => statuses[step.id]?.fault) ?? [];
  const installing = runningInstallPhaseOf(catalog, statuses) !== null;
  // 1. 首跑流程结束连同设置一起关闭，回到对话；2. 从设置里重走的流程结束后回到概览。
  // 结束时丢掉换代续接记录：之后的换代不该把引导重新打开。
  const exit = useCallback(() => { markSeen(); void takeResume(); if (auto) close?.(); else { setRunning(false); void refresh(); } }, [auto, close, refresh]);
  return <>
    <div className="onboarding-overview">
      <p className="onboarding-overview-intro">首次使用时的引导。这里能看到每项能力的状态，也可以重新走一遍。</p>
      <button type="button" className="onboarding-primary" onClick={() => setRunning(true)}>
        {installing ? "查看安装进度" : "重新走一遍引导"}
      </button>
      {(error || failedSteps.length > 0) && <div className="config-error" role="alert">
        {error ? <p>{error}</p> : failedSteps.map(step => <p key={step.id}>{step.title}：{statuses[step.id]?.fault}</p>)}
        <button type="button" className="onboarding-text-button" onClick={() => void refresh()}>重试</button>
      </div>}
      {!catalog && !error && <p role="status">正在检查已安装的功能…</p>}
      {catalog && <ul className="onboarding-overview-list">
        {catalog.groups.filter(group => !group.installs).map(group => {
          const on = groupReady(catalog, statuses, group.key);
          const step = catalog.steps.find(item => item.group === group.key);
          const failed = failedSteps.some(item => item.group === group.key);
          return <li key={group.key}>
            <a href={step ? `#${step.route}` : undefined}>
              <span><strong>{group.pitch || group.title}</strong><small>{group.title}</small></span>
              <em className={failed ? "is-missing" : on ? "is-on" : group.required ? "is-missing" : ""}>{failed ? "读取失败" : on ? "已开启" : group.required ? "未连接" : "未开启"}</em>
            </a>
          </li>;
        })}
      </ul>}
    </div>
    {running && <Onboarding data={data} navigation={navigation} branding={branding} renderRoute={renderRoute} exit={exit} surfaceHost={surfaceHost} />}
  </>;
}

function Onboarding({data, navigation, branding, renderRoute, exit, surfaceHost}: {
  data: WebResource<Snapshot>; navigation: Navigation; branding?: WebHostContextV1["branding"]; renderRoute?: RenderSettingsRoute; exit: () => void; surfaceHost: HTMLElement;
}) {
  const subscribeBranding = useCallback(
    (listener: () => void) => branding?.subscribe ? branding.subscribe(listener) : () => undefined,
    [branding],
  );
  const assistantName = useSyncExternalStore(subscribeBranding, () => branding?.assistantName ?? "Akashic");
  const {catalog, statuses, chosen, setChosen, error, refresh} = useCatalog(data);
  const [resume] = useState(takeResume);
  const [planned, setPlanned] = useState<Set<string> | null>(() => resume?.planned ? new Set(resume.planned) : null);
  const [index, setIndex] = useState(0);
  const [dirty, setDirty] = useState<Record<string, boolean>>({});
  const [leave, setLeave] = useState<(() => void) | null>(null);
  const userActed = useRef(false);
  const installs = useFrozenInstalls(catalog, statuses, resume);
  const phases = useMemo(() => catalog && chosen && installs ? phasesOf(catalog, statuses, chosen, planned, installs) : [{kind: "welcome"} as Phase],
    [catalog, statuses, chosen, planned, installs]);
  const at = Math.min(index, phases.length - 1);
  const phase = phases[at];
  const runningInstallPhase = useMemo(() => runningInstallPhaseOf(catalog, statuses), [catalog, statuses]);
  const editing = Object.values(dirty).some(Boolean);
  if (editing) userActed.current = true;
  useResume(navigation, resume, runningInstallPhase, userActed, phases, setIndex, () => ({phase: phaseId(phase), planned: planned && [...planned], installs: [...(installs ?? [])]}));
  const guard = (go: () => void) => { if (editing) setLeave(() => go); else go(); };
  const move = (delta: number) => guard(() => {
    userActed.current = true;
    setDirty({});
    // 1. 离开能力页时定格待设置分组；2. 回到能力页时解除定格，允许重新挑选。
    if (phase.kind === "abilities" && delta > 0 && catalog && chosen) {
      const plan = new Set([...chosen].filter(key => !groupReady(catalog, statuses, key)));
      setPlanned(plan);
      setIndex(Math.min(phasesOf(catalog, statuses, chosen, plan, installs ?? new Set()).length - 1, at + 1));
      return;
    }
    const target = Math.max(0, Math.min(phases.length - 1, at + delta));
    if (phases[target]?.kind === "abilities") setPlanned(null);
    setIndex(target);
  });
  const finish = () => guard(exit);
  const markDirty = useCallback((route: string, value: boolean) => setDirty(current => current[route] === value ? current : {...current, [route]: value}), []);
  const toggle = (key: string) => setChosen(current => {
    const next = new Set(current); if (next.has(key)) next.delete(key); else next.add(key); return next;
  });
  return createPortal(<Surface assistantName={assistantName} onCancel={finish}>
      <TopBar assistantName={assistantName} phases={phases} at={at} onLater={phase.kind === "welcome" || phase.kind === "done" ? undefined : finish} />
      <div className="onboarding-scroll">
        <div className="onboarding-column" ref={enterStep} key={`${phase.kind}:${phase.kind === "group" ? phase.key : ""}`}>
          {error && <div className="config-error" role="alert"><p>{error}</p><button type="button" onClick={() => void refresh()}>重试</button></div>}
          {!catalog ? !error && <p role="status">正在检查已安装的功能…</p> : <PhaseView assistantName={assistantName} phase={phase} catalog={catalog} statuses={statuses}
            chosen={chosen ?? new Set()} toggle={toggle} renderRoute={renderRoute} changed={refresh} markDirty={markDirty}
            start={() => move(1)} skipAll={finish} />}
        </div>
      </div>
      {catalog && phase.kind !== "welcome" && <Footer phase={phase} at={at} catalog={catalog} statuses={statuses} chosen={chosen ?? new Set()}
        editing={editing} back={() => move(-1)} next={() => phase.kind === "done" ? finish() : move(1)} />}
      {leave && <Confirm title="未保存的修改将会丢失，确定离开吗？" accept={() => { const go = leave; setLeave(null); setDirty({}); go(); }}
        cancel={() => setLeave(null)}>当前页包含未保存的内容，离开后修改将不会生效。</Confirm>}
    </Surface>, surfaceHost);
}

// 会安装插件的分组（选择功能）在打开引导时定格：当时还没完成的才进流程，装完留在原处显示结果。
function useFrozenInstalls(catalog: Catalog | null, statuses: Statuses, resume: Resume | null): ReadonlySet<string> | null {
  const [frozen, setFrozen] = useState<Set<string> | null>(() => resume ? new Set(resume.installs) : null);
  useEffect(() => {
    if (!catalog || frozen) return;
    setFrozen(new Set(catalog.groups.filter(group => group.installs && !groupReady(catalog, statuses, group.key)).map(group => group.key)));
  }, [catalog, statuses, frozen]);
  return frozen;
}

function runningInstallPhaseOf(catalog: Catalog | null, statuses: Statuses): string | null {
  if (!catalog) return null;
  const requiredReady = catalog.groups.filter(group => group.required).every(group => groupReady(catalog, statuses, group.key));
  if (!requiredReady) return null;
  const group = catalog.groups.find(item => item.installs
    && catalog.steps.some(step => step.group === item.key && statuses[step.id]?.running));
  return group ? `group:${group.key}` : null;
}

// 界面换代会重建外框：换代前记下当前一步与定格的计划，新外框打开引导后跳回那一步。
// 刷新或从聊天切回引导时若后台首装仍在运行，同样直接落到正在安装的进度页；用户一旦手动导航或开始编辑即停止自动跳转。
function useResume(
  navigation: Navigation,
  resume: Resume | null,
  runningInstallPhase: string | null,
  userActed: {current: boolean},
  phases: Phase[],
  setIndex: (index: number) => void,
  snapshot: () => Omit<Resume, "at">,
): void {
  const latest = useRef(snapshot);
  latest.current = snapshot;
  const target = useRef(resume?.phase ?? null);
  const settledInitial = useRef(false);
  useEffect(() => {
    if (phases.length < 2) return;
    if (target.current) {
      const found = phases.findIndex(item => phaseId(item) === target.current);
      target.current = null;
      settledInitial.current = true;
      if (found >= 0) { setIndex(found); return; }
      if (!userActed.current && runningInstallPhase) {
        const fallback = phases.findIndex(item => phaseId(item) === runningInstallPhase);
        if (fallback >= 0) setIndex(fallback);
      }
      return;
    }
    if (!settledInitial.current) {
      settledInitial.current = true;
      if (!userActed.current && runningInstallPhase) {
        const found = phases.findIndex(item => phaseId(item) === runningInstallPhase);
        if (found >= 0) setIndex(found);
      }
    }
  }, [phases, runningInstallPhase, userActed, setIndex]);
  // 被别处（如安装中的暂缓）拦下的换代不记：那次不会真的重建外框。
  useEffect(() => navigation.onLeave(reason => { if (reason === "catalog") saveResume(latest.current()); }), [navigation]);
}

// 换步沿用展开时长；样式表不能声明 @keyframes，短位移动效走 Web Animations。
function enterStep(element: HTMLDivElement | null): void {
  if (!element || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const time = getComputedStyle(element).getPropertyValue("--ak-sys-duration-expand").trim();
  // CSS 构建会把 200ms 压成 .2s；Web Animations 的数字时长只接受毫秒。
  const duration = Number.parseFloat(time) * (time.endsWith("ms") ? 1 : 1000);
  element.animate([{opacity: 0.001, transform: "translateY(8px)"}, {opacity: 1, transform: "none"}],
    {duration, easing: "cubic-bezier(0.05, 0.7, 0.1, 1)"});
}

// 整屏图层：原生模态对话框，压在设置工作区之上；Esc 等同“稍后再说”。
function Surface({assistantName, children, onCancel}: {assistantName: string; children: React.ReactNode; onCancel: () => void}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { const dialog = ref.current!; dialog.showModal(); return () => dialog.close(); }, []);
  return <dialog ref={ref} className="onboarding-surface" aria-label={`${assistantName} 新手引导`}
    onCancel={event => { event.preventDefault(); onCancel(); }}>{children}</dialog>;
}

function TopBar({assistantName, phases, at, onLater}: {assistantName: string; phases: Phase[]; at: number; onLater?: () => void}) {
  const middle = phases.length - 2;
  const showProgress = at > 0 && at < phases.length - 1;
  return <header className="onboarding-top">
    <span className="onboarding-brand"><i className="onboarding-mark" style={brandMask} aria-hidden="true" /><span>{assistantName}</span></span>
    {showProgress ? <div className="onboarding-progress" role="progressbar" aria-label="引导进度" aria-valuemin={1} aria-valuemax={middle} aria-valuenow={at}>
      {Array.from({length: middle}, (_, i) => <i key={i} className={i + 1 < at ? "is-done" : i + 1 === at ? "is-now" : ""} />)}
    </div> : <span />}
    {onLater ? <button type="button" className="onboarding-text-button" onClick={onLater}>稍后再说</button> : <span />}
  </header>;
}

interface PhaseProps {
  assistantName: string; phase: Phase; catalog: Catalog; statuses: Statuses; chosen: ReadonlySet<string>; toggle: (key: string) => void;
  renderRoute?: RenderSettingsRoute; changed: () => void; markDirty: (route: string, value: boolean) => void;
  start: () => void; skipAll: () => void;
}

function PhaseView(props: PhaseProps) {
  const {phase, catalog} = props;
  if (phase.kind === "welcome") return <Welcome assistantName={props.assistantName} catalog={catalog} statuses={props.statuses} start={props.start} skip={props.skipAll} />;
  if (phase.kind === "abilities") return <Abilities {...props} />;
  if (phase.kind === "done") return <Done catalog={catalog} statuses={props.statuses} chosen={props.chosen} />;
  const group = catalog.groups.find(item => item.key === phase.key);
  if (!group) return <p className="config-hint">这一项已被移除，可以直接继续。</p>;
  return <GroupStep group={group} steps={catalog.steps.filter(step => step.group === group.key)} statuses={props.statuses}
    renderRoute={props.renderRoute} changed={props.changed} markDirty={props.markDirty} />;
}

function Welcome({assistantName, catalog, statuses, start, skip}: {assistantName: string; catalog: Catalog; statuses: Statuses; start: () => void; skip: () => void}) {
  const optional = catalog.groups.filter(isAbility).length;
  const required = catalog.groups.filter(group => group.required);
  const installs = catalog.groups.filter(group => group.installs && !groupReady(catalog, statuses, group.key));
  return <div className="onboarding-welcome">
    <i className="onboarding-mark is-large" style={brandMask} aria-hidden="true" />
    <h2 tabIndex={-1}>你好，我是 {assistantName}</h2>
    <p className="onboarding-lead">先花两三分钟让我能说话，其余能力随时可以再开。</p>
    <ol className="onboarding-promise">
      {required.map(group => <li key={group.key}><span>{group.pitch || group.title}</span><em>必需</em></li>)}
      {installs.map(group => <li key={group.key}><span>{group.pitch || group.title}</span><em>默认全部</em></li>)}
      {optional > 0 && <li><span>挑选你想要的能力</span><em>{optional} 项可选</em></li>}
      <li><span>开始第一段对话</span><em>马上</em></li>
    </ol>
    <button type="button" className="onboarding-primary" autoFocus onClick={start}>开始</button>
    <button type="button" className="onboarding-quiet" onClick={skip}>我已经配好了，直接聊天</button>
  </div>;
}

function Heading({eyebrow, title, lead}: {eyebrow?: string; title: string; lead: string}) {
  const ref = useRef<HTMLHeadingElement>(null);
  // 换步后焦点落在新标题，读屏从这一步开始读。
  useEffect(() => { ref.current?.focus({preventScroll: true}); }, []);
  return <header className="onboarding-heading">
    {eyebrow && <span className="onboarding-eyebrow">{eyebrow}</span>}
    <h2 ref={ref} tabIndex={-1}>{title}</h2>
    {lead && <p className="onboarding-lead">{lead}</p>}
  </header>;
}

function Abilities({assistantName, catalog, statuses, chosen, toggle}: PhaseProps) {
  const optional = catalog.groups.filter(isAbility);
  const pending = optional.filter(group => chosen.has(group.key) && !groupReady(catalog, statuses, group.key)).length;
  return <>
    <Heading eyebrow="可选 · 随时可改" title="还想让它做什么？" lead="每一项都来自一个已安装的插件。打开的项接下来做简单设置，没打开的不会打扰你。" />
    <div className="onboarding-abilities">
      {optional.map(group => <AbilityCard key={group.key} group={group} assistantName={assistantName} on={chosen.has(group.key)}
        done={groupReady(catalog, statuses, group.key)} blocked={blockedReason(catalog, statuses, group.key)} toggle={() => toggle(group.key)} />)}
    </div>
    <p className="onboarding-note">{pending ? `接下来还有 ${pending} 个小设置。` : "不需要再设置什么了。"}安装新插件后，这里会自动多出对应的一项。</p>
  </>;
}

function groupReady(catalog: Catalog, statuses: Statuses, key: string): boolean {
  const steps = catalog.steps.filter(step => step.group === key);
  return steps.length > 0 && steps.every(step => ready(statuses[step.id]));
}
function blockedReason(catalog: Catalog, statuses: Statuses, key: string): string {
  const step = catalog.steps.find(item => item.group === key && statuses[item.id]?.blocked);
  return step ? statuses[step.id]?.reason ?? "" : "";
}

function AbilityCard({group, assistantName, on, done, blocked, toggle}: {group: Group; assistantName: string; on: boolean; done: boolean; blocked: string; toggle: () => void}) {
  const id = `onboarding-ability-${group.key}`;
  return <article className={`onboarding-ability${on || done ? " is-on" : ""}`}>
    <h3 id={id}>{group.pitch || group.title}</h3>
    {done ? <span className="onboarding-chip">已开启</span>
      : <button type="button" role="switch" className="onboarding-switch" aria-checked={on} aria-labelledby={id} onClick={toggle} />}
    {group.benefit && <p>{group.benefit}</p>}
    {group.caution && !done && <p className="onboarding-caution">{group.caution}</p>}
    {blocked && <p className="onboarding-blocked">{blocked}</p>}
    {(on || done) && group.preview.length > 0 && <div className="onboarding-preview" aria-label="示例">
      {group.preview.map((line, i) => <div key={i}><span>{line.speaker === "助手" ? assistantName : line.speaker}</span><p>{line.text}</p></div>)}
    </div>}
  </article>;
}

function GroupStep({group, steps, statuses, renderRoute, changed, markDirty}: {
  group: Group; steps: Step[]; statuses: Statuses; renderRoute?: RenderSettingsRoute;
  changed: () => void; markDirty: (route: string, value: boolean) => void;
}) {
  const fault = steps.map(step => statuses[step.id]?.fault).find(Boolean);
  return <>
    <Heading eyebrow={group.required ? "必需" : group.title} title={group.pitch || group.title} lead={group.benefit} />
    {fault && <div className="config-error" role="alert"><p>{fault}</p></div>}
    {steps.map(step => <section key={step.id} className="onboarding-form">
      {steps.length > 1 && <h3>{step.title}</h3>}
      {/* 嵌入表单在前置未满足时不渲染内容，阻塞原因由引导说明。 */}
      {statuses[step.id]?.blocked && <p className="onboarding-blocked" role="status">
        <strong>暂时还不能开启</strong><span>{statuses[step.id]?.reason || "它依赖的能力还没准备好"}</span><span>可以先继续，之后在功能设置里再开。</span>
      </p>}
      <StepForm route={step.route} intent={group.required ? undefined : "enable"} renderRoute={renderRoute} changed={changed} markDirty={markDirty} />
    </section>)}
  </>;
}

// 步骤表单按 route 内嵌对应设置分节；子插件拥有独立 React root，销毁延后到父提交结束。
function StepForm({route, intent, renderRoute, changed, markDirty}: {
  route: string; intent?: "enable"; renderRoute?: RenderSettingsRoute; changed: () => void; markDirty: (route: string, value: boolean) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const element = host.current!;
    const props: EmbedProps = {embedded: true, intent, changed, dirty: value => markDirty(route, value)};
    const dispose = renderRoute?.(route, element, props);
    if (!dispose) { element.textContent = "这项设置的页面暂时不可用，可以先跳过，稍后在功能设置里完成。"; return; }
    return () => { markDirty(route, false); queueMicrotask(dispose); };
  }, [route, intent, renderRoute, changed, markDirty]);
  return <div ref={host} />;
}

function Done({catalog, statuses, chosen}: {catalog: Catalog; statuses: Statuses; chosen: ReadonlySet<string>}) {
  const missing = catalog.groups.some(group => group.required && !groupReady(catalog, statuses, group.key));
  return <>
    <Heading title={missing ? "还差一步才能对话" : "说第一句话吧"}
      lead={missing ? "还没有可用的对话模型。可以随时在功能设置里连接。" : "这些设置都可以在功能设置里随时修改，也可以直接跟它说，比如「帮我装一个看网页的插件」。"} />
    <ul className="onboarding-summary">
      {catalog.groups.filter(group => !group.installs).map(group => {
        const on = groupReady(catalog, statuses, group.key);
        const state = on ? "已开启" : group.required ? "未连接" : chosen.has(group.key) ? "未完成" : "未开启";
        return <li key={group.key} className={on ? "is-on" : group.required ? "is-missing" : ""}>
          <span aria-hidden="true">{on ? "✓" : group.required ? "!" : "–"}</span><span>{group.pitch || group.title}</span><em>{state}</em>
        </li>;
      })}
    </ul>
  </>;
}

function Footer({phase, at, catalog, statuses, chosen, editing, back, next}: {
  phase: Phase; at: number; catalog: Catalog; statuses: Statuses; chosen: ReadonlySet<string>;
  editing: boolean; back: () => void; next: () => void;
}) {
  // 1. 必需分组必须就绪；2. 可选分组可以跳过；3. 有未保存修改时先保存。
  const group = phase.kind === "group" ? catalog.groups.find(item => item.key === phase.key) : undefined;
  const steps = group ? catalog.steps.filter(step => step.group === group.key) : [];
  const complete = steps.every(step => group?.required ? ready(statuses[step.id]) : settled(statuses[step.id]));
  const blocked = !!group && (editing || !complete);
  const optional = catalog.groups.filter(item => isAbility(item) && chosen.has(item.key)).length;
  const running = steps.some(step => statuses[step.id]?.running);
  const label = phase.kind === "done" ? "开始对话" : phase.kind === "abilities" && optional === 0 ? "先不用，直接开始" : "继续";
  const hint = editing ? "先保存当前设置" : running ? "装完后继续" : group?.required ? complete ? "已连接，点「继续」进入下一步" : "连接成功后继续" : "";
  return <footer className="onboarding-footer">
    <button type="button" className="onboarding-text-button" hidden={at <= 1} onClick={back}>上一步</button>
    <span className="onboarding-hint">
      {group && !group.required && !complete && !editing && !running ? <button type="button" className="onboarding-text-button" onClick={next}>跳过这项</button> : hint}
    </span>
    <button type="button" className="onboarding-primary" disabled={blocked} onClick={next}>{label}</button>
  </footer>;
}
