// basic.v1：毛坯页留给外部界面包的全部接口。包只经这里改界面，登记的每样东西都按包记账、能整体撤回，
// 所以插件目录变化时不刷新页面也能卸下旧版、换上新版；某个包出错只回落它碰到的那一块。
// 扩展点三种：区域（替换 / 前后追加）、变换（宿主预先声明的值变换与行为中间件）、外观（样式、图标、快捷键）。
import { $, regions, self, toast } from "./api.js";

const packages = new Map();
const icons = new Map(Object.entries({ newChat: "＋", collapse: "«", expand: "»" }));
const keys = new Map();
const changeListeners = new Set();
export const icon = (name) => icons.get(name) || "";
let app = { openSession: () => {}, setFilter: () => {}, openSettings: () => {}, refreshTimeline: () => {} };

// 安全模式：?safe 不加载任何界面包；?safe=styles 只不加载包的样式。兜底页被坏包弄坏时用它进来停掉包。
const safe = new URLSearchParams(location.search).get("safe");
const SAFE = safe === null ? "" : safe === "styles" ? "styles" : "all";

// 变换点：只有这里声明过的名字能登记，默认实现由毛坯提供。值变换是纯函数链；行为变换是中间件，调 next() 才走默认。
const VALUES = new Set(["session.title", "session.list", "composer.placeholder"]);
const BEHAVIORS = new Set(["session.open", "message.send", "sidebar.drag"]);
const transforms = [];

// 消息渲染器：键是 text（助手正文）或 tool:<工具名> / tool:*（工具调用连同结果）。最后登记的生效；
// 渲染抛错时只有这一条回落到毛坯默认渲染。
const renderers = [];
export function partRenderer(key) {
  return renderers.findLast((r) => r.key === key) || (key.startsWith("tool:") ? renderers.findLast((r) => r.key === "tool:*") : undefined);
}

export function applyValue(name, value, context = {}) {
  for (const t of transforms) {
    if (t.kind !== "value" || t.name !== name) continue;
    try { value = t.fn(value, context); } catch (error) { console.warn(`[basic] ${t.pkg} 的值变换 ${name} 出错，跳过`, error); }
  }
  return value;
}
export function runBehavior(name, context, base) {
  const chain = transforms.filter((t) => t.kind === "behavior" && t.name === name);
  const step = (index, ctx) => {
    if (index < 0) return base(ctx);
    try { return chain[index].fn(ctx, (next = ctx) => step(index - 1, next)); }
    catch (error) { console.warn(`[basic] ${chain[index].pkg} 的行为变换 ${name} 出错，跳过`, error); return step(index - 1, ctx); }
  };
  return step(chain.length - 1, context);
}

// 区域：替换取最后登记的包（多个包替换同一块时提示一次）；追加按 order 排在默认内容前后，多个包可以共存。
// 任何一段渲染抛错都只撤掉这一段、回落默认，并提示是哪个包。
const warned = new Set();
export function renderRegion(name, target) {
  const el = target || document.querySelector(`[data-region="${name}"]`);
  if (!el) return;
  el.dispose?.();
  el.replaceChildren();
  const disposers = [];
  const run = (pkg, render, host) => {
    try { const d = render(host); if (typeof d === "function") disposers.push(d); return true; }
    catch (error) { console.warn(`[basic] ${pkg} 渲染 ${name} 失败`, error); toast(`界面包 ${pkg} 渲染出错，已回落到默认界面`); return false; }
  };
  const owners = [...packages.values()].filter((p) => p.replaces.has(name));
  if (owners.length > 1 && !warned.has(name)) {
    warned.add(name);
    toast(`${owners.map((p) => p.id).join(" 和 ")} 都替换了「${name}」，用的是 ${owners.at(-1).id}`);
  }
  const owner = owners.at(-1);
  if (!owner || !run(owner.id, () => owner.replaces.get(name)(el, owner.host))) {
    if (owner) owner.replaces.delete(name);
    el.replaceChildren();
    const fallback = regions.get(name);
    if (fallback) run("毛坯", () => fallback(el));
  }
  const appends = [...packages.values()].flatMap((p) => p.appends.filter((a) => a.name === name).map((a) => ({ ...a, pkg: p })));
  for (const a of appends.sort((x, y) => x.order - y.order)) {
    const box = document.createElement("div");
    box.dataset.slot = `${name}.${a.position}`;
    if (a.position === "before") el.prepend(box);
    else el.append(box);
    if (!run(a.pkg.id, () => a.render(box, a.pkg.host))) box.remove();
  }
  el.dispose = () => { disposers.forEach((d) => { try { d(); } catch (error) { console.warn(error); } }); el.dispose = null; };
}
function renderAll() {
  document.querySelectorAll("[data-region]").forEach((el) => renderRegion(el.dataset.region));
  $("input").placeholder = applyValue("composer.placeholder", "发消息…");
}

export const sidebar = {
  collapse() { $("app").classList.add("collapsed"); localStorage.setItem("basic.collapsed", "1"); renderRegion("sidebar.edge"); },
  expand() { $("app").classList.remove("collapsed"); $("aside").style.opacity = ""; localStorage.removeItem("basic.collapsed"); renderRegion("sidebar.edge"); },
  isCollapsed: () => $("app").classList.contains("collapsed"),
  width: () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--side-w")),
  setWidth(px) { document.documentElement.style.setProperty("--side-w", `${Math.round(px)}px`); },
};

// 一个包看到的宿主：与毛坯共用同一套状态，但登记都记在这个包名下。
function scopedHost(pkg) {
  const declare = (kind, names, name, fn) => {
    if (!names.has(name)) throw new Error(`basic.v1 没有${kind === "value" ? "值" : "行为"}变换点 ${name}`);
    const t = { kind, name, fn, pkg: pkg.id };
    transforms.push(t);
    pkg.transforms.push(t);
    renderAll();
  };
  return {
    version: "basic.v1",
    has: (name) => VALUES.has(name) || BEHAVIORS.has(name) || name === "parts" || regions.has(name) || Boolean(document.querySelector(`[data-region="${name}"]`)),
    regions: {
      override(name, render) { pkg.replaces.set(name, render); renderRegion(name); },
      append(name, render, { position = "after", order = 0 } = {}) { pkg.appends.push({ name, render, position, order }); renderRegion(name); },
    },
    transform: {
      value: (name, fn) => declare("value", VALUES, name, fn),
      behavior: (name, fn) => declare("behavior", BEHAVIORS, name, fn),
    },
    parts: {
      register(key, render) {
        if (key !== "text" && !/^tool:[\w.*-]+$/.test(key)) throw new Error(`basic.v1 没有消息渲染键 ${key}`);
        const entry = { key, render, pkg: pkg.id, host: pkg.host };
        renderers.push(entry);
        pkg.renderers.push(entry);
        app.refreshTimeline();
      },
    },
    icons: {
      set(name, svg) { pkg.icons.push([name, icons.get(name)]); icons.set(name, svg); renderAll(); },
      get: (name) => icons.get(name) || "",
    },
    styles: {
      add(css) {
        if (SAFE) return;
        const node = document.createElement("style");
        node.textContent = css;
        pkg.nodes.push(node);
        document.head.append(node);
      },
    },
    keys: { bind(combo, fn) { pkg.keys.push(combo); keys.set(combo, fn); } },
    sessions: {
      create: () => app.openSession(null),
      open: (key) => app.openSession(key),
      setFilter: (query) => app.setFilter(query),
      onChange(fn) { pkg.listeners.push(fn); changeListeners.add(fn); },
    },
    sidebar,
    settings: { open: (tab) => app.openSettings(tab) },
    self,
    toast,
  };
}

// 撤回一个包：区域、变换、图标、样式、快捷键、监听都还原，再按剩下的包重画。
function unload(id) {
  const pkg = packages.get(id);
  if (!pkg) return;
  packages.delete(id);
  try { pkg.dispose?.(); } catch (error) { console.warn(error); }
  for (const t of pkg.transforms) transforms.splice(transforms.indexOf(t), 1);
  for (const r of pkg.renderers) renderers.splice(renderers.indexOf(r), 1);
  if (pkg.renderers.length) app.refreshTimeline();
  for (const [name, previous] of pkg.icons.reverse()) {
    if (previous === undefined) icons.delete(name);
    else icons.set(name, previous);
  }
  pkg.nodes.forEach((node) => node.remove());
  pkg.keys.forEach((combo) => keys.delete(combo));
  pkg.listeners.forEach((fn) => changeListeners.delete(fn));
  renderAll();
}

function assetUrl(item, kind, sha, path) {
  if (item.has_files && item.bundle_sha256 && path) {
    const safePath = path.split("/").map(encodeURIComponent).join("/");
    return `/api/chat/plugin-ui/files/${encodeURIComponent(item.id)}/${encodeURIComponent(item.revision)}/${item.bundle_sha256}/${safePath}`;
  }
  return `/api/chat/plugin-ui/asset?${new URLSearchParams({ plugin_id: item.id, plugin_revision: item.revision, kind, sha256: sha })}`;
}
// 包 = 可选样式表 + 模块。只有样式表、模块不导出 activate 的是纯主题包，只能经 CSS 变量改外观。
async function load(item) {
  const pkg = { id: item.id, revision: item.revision, replaces: new Map(), appends: [], transforms: [], renderers: [], icons: [], nodes: [], keys: [], listeners: [], dispose: null };
  pkg.host = scopedHost(pkg);
  packages.set(item.id, pkg);
  try {
    if (item.stylesheet_sha256 && !SAFE) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = assetUrl(item, "stylesheet", item.stylesheet_sha256, item.stylesheet_path);
      pkg.nodes.push(link);
      document.head.append(link);
    }
    const module = await import(assetUrl(item, "module", item.module_sha256, item.module_path));
    if (typeof module.activate === "function") pkg.dispose = module.activate(pkg.host) || null;
    else if (!item.stylesheet_sha256) throw new Error("界面包既没有样式表，也没有导出 activate(host)");
  } catch (error) {
    console.warn(`[basic] 界面包 ${item.id} 加载失败`, error);
    unload(item.id);
    toast(`界面包 ${item.id} 加载失败，已跳过`);
  }
}

// 插件目录（协议 4 只列毛坯叠加包）：版本没变什么都不做；变了就卸下消失或换代的包、装上新的。
let catalogRevision = "";
let checking = null;
export async function syncOverlays() {
  if (SAFE === "all") return;
  if (checking) return checking;
  checking = (async () => {
    const res = await fetch("/api/chat/plugin-ui/catalog?protocol=4");
    if (!res.ok) return;
    const catalog = await res.json();
    if (catalog.catalog_revision === catalogRevision) return;
    catalogRevision = catalog.catalog_revision;
    const items = catalog.items || [];
    for (const id of [...packages.keys()]) {
      if (!items.some((item) => item.id === id && item.revision === packages.get(id).revision)) unload(id);
    }
    for (const item of items) if (!packages.has(item.id)) await load(item);
  })().catch((error) => console.warn("[basic] 读取界面包目录失败", error)).finally(() => { checking = null; });
  return checking;
}

export function sessionsChanged(sessions) {
  changeListeners.forEach((fn) => { try { fn(sessions); } catch (error) { console.warn(error); } });
}

// 侧栏拖宽走行为变换 sidebar.drag：默认只夹在 200–440，松手时窄于 140 收起；包可以换成自己的手感。
function defaultDrag(ctx) {
  if (ctx.phase === "move") return { width: Math.max(200, Math.min(440, ctx.raw)) };
  return ctx.raw < 140 ? { collapse: true, restore: 260 } : { width: ctx.width };
}
function bindRail() {
  const handle = $("railHandle");
  handle.onpointerdown = (down) => {
    const start = sidebar.width();
    let last = { x: down.clientX, t: performance.now() }, vx = 0, width = start, raw = start;
    handle.setPointerCapture(down.pointerId);
    document.body.classList.add("dragging");
    handle.onpointermove = (move) => {
      const now = performance.now();
      vx = (move.clientX - last.x) / Math.max(1, now - last.t);
      last = { x: move.clientX, t: now };
      raw = start + move.clientX - down.clientX;
      const next = runBehavior("sidebar.drag", { phase: "move", raw, start }, defaultDrag);
      width = next.width;
      sidebar.setWidth(width);
      $("aside").style.opacity = next.opacity ?? "";
    };
    handle.onpointerup = () => {
      handle.onpointermove = handle.onpointerup = null;
      document.body.classList.remove("dragging");
      $("aside").style.opacity = "";
      const end = runBehavior("sidebar.drag", { phase: "release", raw, vx, width, start }, defaultDrag);
      sidebar.setWidth(end.collapse ? end.restore || start : end.width);
      if (end.collapse) sidebar.collapse();
      localStorage.setItem("basic.width", String(sidebar.width()));
    };
  };
}

// 快捷键："mod+k" 之类，mod 在 Mac 上是 ⌘，其他平台是 Ctrl。
function onKey(event) {
  const mod = navigator.platform.includes("Mac") ? event.metaKey : event.ctrlKey;
  const combo = `${mod ? "mod+" : ""}${event.shiftKey ? "shift+" : ""}${event.key.toLowerCase()}`;
  const fn = keys.get(combo);
  if (fn) { event.preventDefault(); fn(event); }
}

export function startHost(next) {
  app = next;
  const width = Number(localStorage.getItem("basic.width"));
  if (width) sidebar.setWidth(width);
  if (localStorage.getItem("basic.collapsed")) $("app").classList.add("collapsed");
  $("expand").onclick = () => sidebar.expand();
  bindRail();
  document.addEventListener("keydown", onKey);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) syncOverlays(); });
  renderAll();
  if (SAFE) toast(SAFE === "all" ? "安全模式：没有加载界面包。去掉地址里的 ?safe 恢复" : "安全模式：没有加载界面包的样式");
  return syncOverlays();
}
