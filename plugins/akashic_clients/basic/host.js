// basic.v1：毛坯页留给外部界面包的全部接口。包只经这里改界面，登记的每样东西都按包记账、能整体撤回，
// 所以插件目录变化时不刷新页面也能卸下旧版、换上新版；某个包出错只回落它碰到的那一块。
// 扩展点三种：区域（替换 / 前后追加）、变换（宿主预先声明的值变换与行为中间件）、外观（样式、图标、快捷键）。
import { $, regions, self, toast } from "./api.js";

const packages = new Map();
// 图标和快捷键按登记栈记：最后一个仍在的包生效，卸载只撤掉自己那一条，不会误删别的包的。
const DEFAULT_ICONS = { newChat: "＋", collapse: "«", expand: "»" };
const icons = new Map();
const keys = new Map();
const changeListeners = new Set();
const top = (stacks, name) => stacks.get(name)?.at(-1)?.value;
const push = (stacks, name, entry) => stacks.set(name, [...(stacks.get(name) || []), entry]);
const drop = (stacks, id) => { for (const [name, list] of stacks) stacks.set(name, list.filter((e) => e.pkg !== id)); };
export const icon = (name) => top(icons, name) ?? DEFAULT_ICONS[name] ?? "";
let app = { openSession: () => {}, setFilter: () => {}, openSettings: () => {}, refreshViews: () => {} };

// 安全模式：?safe 不加载任何界面包；?safe=styles 只不加载包的样式。兜底页被坏包弄坏时用它进来停掉包。
const safe = new URLSearchParams(location.search).get("safe");
const SAFE = safe === null ? "" : safe === "styles" ? "styles" : "all";

// 变换点：只有这里声明过的名字能登记，默认实现由毛坯提供。值变换是纯函数链；行为变换是中间件，调 next() 才走默认。
// 每个值变换点带返回值合同：包返回的值不合同就丢弃，保留上一个合法值，免得坏包把毛坯本身弄坏。
const VALUES = new Map([
  ["session.title", (v) => typeof v === "string"],
  ["session.list", (v) => Array.isArray(v) && v.every((s) => s && typeof s === "object" && typeof s.key === "string")],
  ["composer.placeholder", (v) => typeof v === "string"],
]);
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
    try {
      const out = t.fn(value, context);
      if (VALUES.get(name)(out)) value = out;
      else console.warn(`[basic] ${t.pkg} 的值变换 ${name} 返回了不合规的值，跳过`, out);
    } catch (error) { console.warn(`[basic] ${t.pkg} 的值变换 ${name} 出错，跳过`, error); }
  }
  return value;
}
// 行为中间件：next() 每层只能调一次；调过 next 之后再出错不回落（下游已经执行过，回落会重复执行，比如重复发送）。
export function runBehavior(name, context, base) {
  const chain = transforms.filter((t) => t.kind === "behavior" && t.name === name);
  const step = (index, ctx) => {
    if (index < 0) return base(ctx);
    let called = false;
    let result;
    const next = (nextCtx = ctx) => {
      if (called) throw new Error("next() 只能调用一次");
      called = true;
      result = step(index - 1, nextCtx);
      return result;
    };
    try { return chain[index].fn(ctx, next); }
    catch (error) {
      console.warn(`[basic] ${chain[index].pkg} 的行为变换 ${name} 出错${called ? "（默认动作已执行，不再重复）" : "，跳过"}`, error);
      return called ? result : step(index - 1, ctx);
    }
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
  const anchor = el.firstChild;
  for (const a of appends.sort((x, y) => x.order - y.order)) {
    const box = document.createElement("div");
    box.dataset.slot = `${name}.${a.position}`;
    if (a.position === "before") el.insertBefore(box, anchor);
    else el.append(box);
    if (!run(a.pkg.id, () => a.render(box, a.pkg.host))) box.remove();
  }
  el.dispose = () => { disposers.forEach((d) => { try { d(); } catch (error) { console.warn(error); } }); el.dispose = null; };
}
// 静态区域之外，会话列表、标题和时间线（含空会话时的 timeline.empty）也受包影响，一并重画。
function renderAll() {
  document.querySelectorAll("[data-region]").forEach((el) => renderRegion(el.dataset.region));
  $("input").placeholder = applyValue("composer.placeholder", "发消息…");
  app.refreshViews();
}

export const sidebar = {
  collapse() { $("app").classList.add("collapsed"); localStorage.setItem("basic.collapsed", "1"); renderRegion("sidebar.edge"); },
  expand() { $("app").classList.remove("collapsed"); $("aside").style.opacity = ""; localStorage.removeItem("basic.collapsed"); renderRegion("sidebar.edge"); },
  isCollapsed: () => $("app").classList.contains("collapsed"),
  width: () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--side-w")),
  setWidth(px) { document.documentElement.style.setProperty("--side-w", `${Math.round(px)}px`); },
};

// 一个包看到的宿主：与毛坯共用同一套状态，但登记都记在这个包名下。包卸载后这份宿主即失效，
// 晚到的异步回调再登记会直接报错，不会在账本之外留下撤不掉的东西。
function scopedHost(pkg) {
  const live = (fn) => (...args) => {
    if (!pkg.alive) throw new Error(`界面包 ${pkg.id} 已卸载`);
    return fn(...args);
  };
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
      override: live((name, render) => { pkg.replaces.set(name, render); renderAll(); }),
      append: live((name, render, { position = "after", order = 0 } = {}) => { pkg.appends.push({ name, render, position, order }); renderAll(); }),
    },
    transform: {
      value: live((name, fn) => declare("value", VALUES, name, fn)),
      behavior: live((name, fn) => declare("behavior", BEHAVIORS, name, fn)),
    },
    parts: {
      register: live((key, render) => {
        if (key !== "text" && !/^tool:[\w.*-]+$/.test(key)) throw new Error(`basic.v1 没有消息渲染键 ${key}`);
        const entry = { key, render, pkg: pkg.id, host: pkg.host };
        renderers.push(entry);
        pkg.renderers.push(entry);
        app.refreshViews();
      }),
    },
    icons: {
      set: live((name, svg) => { push(icons, name, { pkg: pkg.id, value: svg }); renderAll(); }),
      get: icon,
    },
    styles: {
      add: live((css) => {
        if (SAFE) return;
        const node = document.createElement("style");
        node.textContent = css;
        pkg.nodes.push(node);
        document.head.append(node);
      }),
    },
    keys: { bind: live((combo, fn) => push(keys, combo, { pkg: pkg.id, value: fn })) },
    sessions: {
      create: () => app.openSession(null),
      open: (key) => app.openSession(key),
      // 包设过的筛选随包卸载清掉，免得列表一直被筛着却没有地方取消。
      setFilter: live((query) => { pkg.filtered = Boolean(query); app.setFilter(query); }),
      onChange: live((fn) => { pkg.listeners.push(fn); changeListeners.add(fn); }),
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
  pkg.alive = false;
  try { pkg.dispose?.(); } catch (error) { console.warn(error); }
  for (const t of pkg.transforms) transforms.splice(transforms.indexOf(t), 1);
  for (const r of pkg.renderers) renderers.splice(renderers.indexOf(r), 1);
  drop(icons, id);
  drop(keys, id);
  pkg.nodes.forEach((node) => node.remove());
  pkg.listeners.forEach((fn) => changeListeners.delete(fn));
  if (pkg.filtered) app.setFilter("");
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
  const pkg = { id: item.id, revision: item.revision, alive: true, filtered: false, replaces: new Map(), appends: [], transforms: [], renderers: [], nodes: [], listeners: [], dispose: null };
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
    // 浏览器按地址缓存失败的模块导入，重试时带上次数换一个地址才会真的重新请求。
    const url = assetUrl(item, "module", item.module_sha256, item.module_path);
    const tries = failed.get(item.id) || 0;
    const module = await import(tries ? `${url}${url.includes("?") ? "&" : "?"}retry=${tries}` : url);
    if (typeof module.activate === "function") pkg.dispose = module.activate(pkg.host) || null;
    else if (!item.stylesheet_sha256) throw new Error("界面包既没有样式表，也没有导出 activate(host)");
    failed.delete(item.id);
  } catch (error) {
    console.warn(`[basic] 界面包 ${item.id} 加载失败`, error);
    unload(item.id);
    if (!failed.has(item.id)) toast(`界面包 ${item.id} 加载失败，已跳过`);
    failed.set(item.id, (failed.get(item.id) || 0) + 1);
  }
}

// 插件目录（协议 4 只列毛坯叠加包）：版本没变、也没有加载失败待重试的包就什么都不做；
// 否则卸下消失或换代的包、装上新的。加载失败（例如一时断网）的包在之后每次核对时重试。
let catalogRevision = "";
const failed = new Map();
let checking = null;
export async function syncOverlays() {
  if (SAFE === "all") return;
  if (checking) return checking;
  checking = (async () => {
    const res = await fetch("/api/chat/plugin-ui/catalog?protocol=4");
    if (!res.ok) return;
    const catalog = await res.json();
    if (catalog.catalog_revision === catalogRevision && !failed.size) return;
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
  const fn = top(keys, combo);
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
