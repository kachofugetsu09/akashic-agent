// basic.v1：毛坯页留给外部界面包的全部接口。包只经这里改界面，登记的每样东西都能按包撤回，
// 所以插件目录变化时不刷新页面也能卸下旧版、换上新版；某个包出错只回落它覆盖的区域。
import { $, regions, self, toast } from "./api.js";

const packages = new Map();
const icons = new Map(Object.entries({ newChat: "＋", collapse: "«", expand: "»", settings: "" }));
const keys = new Map();
const changeListeners = new Set();
let railPolicy = null;
let app = { openSession: () => {}, setFilter: () => {}, openSettings: () => {} };

// 区域：最后登记的覆盖优先；覆盖抛错就撤掉它、提示是哪个包，并回落到毛坯默认渲染。
export function renderRegion(name, target) {
  const el = target || document.querySelector(`[data-region="${name}"]`);
  if (!el) return;
  el.dispose?.();
  el.dispose = null;
  el.replaceChildren();
  const override = [...packages.values()].reverse().map((p) => [p, p.regions.get(name)]).find(([, render]) => render);
  if (override) {
    const [pkg, render] = override;
    try {
      el.dispose = render(el, pkg.host) || null;
      return;
    } catch (error) {
      console.warn(`[basic] ${pkg.id} 渲染 ${name} 失败`, error);
      pkg.regions.delete(name);
      el.replaceChildren();
      toast(`界面包 ${pkg.id} 渲染出错，已回落到默认界面`);
    }
  }
  const fallback = regions.get(name);
  if (fallback) el.dispose = fallback(el) || null;
}
function renderAll() {
  document.querySelectorAll("[data-region]").forEach((el) => renderRegion(el.dataset.region));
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
  const own = (list, value) => { list.push(value); return value; };
  return {
    version: "basic.v1",
    regions: { override(name, render) { pkg.regions.set(name, render); renderRegion(name); } },
    icons: {
      set(name, svg) { own(pkg.icons, [name, icons.get(name)]); icons.set(name, svg); renderAll(); },
      get: (name) => icons.get(name) || "",
    },
    styles: {
      add(css) { const node = own(pkg.nodes, document.createElement("style")); node.textContent = css; document.head.append(node); },
    },
    keys: { bind(combo, fn) { own(pkg.keys, combo); keys.set(combo, fn); } },
    sessions: {
      create: () => app.openSession(null),
      open: (key) => app.openSession(key),
      setFilter: (query) => app.setFilter(query),
      onChange(fn) { own(pkg.listeners, fn); changeListeners.add(fn); },
    },
    sidebar: { ...sidebar, setRailPolicy(policy) { pkg.rail = policy; railPolicy = policy; } },
    settings: { open: (tab) => app.openSettings(tab) },
    self,
    toast,
  };
}

// 撤回一个包：区域、图标、样式、快捷键、监听和侧栏策略都还原，再按剩下的包重画。
function unload(id) {
  const pkg = packages.get(id);
  if (!pkg) return;
  packages.delete(id);
  try { pkg.dispose?.(); } catch (error) { console.warn(error); }
  for (const [name, previous] of pkg.icons.reverse()) previous === undefined ? icons.delete(name) : icons.set(name, previous);
  pkg.nodes.forEach((node) => node.remove());
  pkg.keys.forEach((combo) => keys.delete(combo));
  pkg.listeners.forEach((fn) => changeListeners.delete(fn));
  if (railPolicy === pkg.rail) railPolicy = [...packages.values()].reverse().find((p) => p.rail)?.rail || null;
  renderAll();
}

function assetUrl(item, kind, sha, path) {
  if (item.has_files && item.bundle_sha256 && path) {
    const safe = path.split("/").map(encodeURIComponent).join("/");
    return `/api/chat/plugin-ui/files/${encodeURIComponent(item.id)}/${encodeURIComponent(item.revision)}/${item.bundle_sha256}/${safe}`;
  }
  return `/api/chat/plugin-ui/asset?${new URLSearchParams({ plugin_id: item.id, plugin_revision: item.revision, kind, sha256: sha })}`;
}
async function load(item) {
  const pkg = { id: item.id, revision: item.revision, regions: new Map(), icons: [], nodes: [], keys: [], listeners: [], rail: null, dispose: null };
  pkg.host = scopedHost(pkg);
  packages.set(item.id, pkg);
  try {
    if (item.stylesheet_sha256) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = assetUrl(item, "stylesheet", item.stylesheet_sha256, item.stylesheet_path);
      pkg.nodes.push(link);
      document.head.append(link);
    }
    const module = await import(assetUrl(item, "module", item.module_sha256, item.module_path));
    if (typeof module.activate !== "function") throw new Error("界面包没有导出 activate(host)");
    pkg.dispose = module.activate(pkg.host) || null;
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

// 侧栏拖宽：默认策略只是夹在 200–440，松手时窄于 140 收起；包可以换成自己的手感。
function defaultRail() {
  return { move: (raw) => ({ width: Math.max(200, Math.min(440, raw)) }), release: (raw, _vx, width) => (raw < 140 ? { collapse: true, restore: 260 } : { width }) };
}
function bindRail() {
  const handle = $("railHandle");
  handle.onpointerdown = (down) => {
    const policy = railPolicy || defaultRail();
    const start = sidebar.width();
    let last = { x: down.clientX, t: performance.now() }, vx = 0, width = start, raw = start;
    handle.setPointerCapture(down.pointerId);
    document.body.classList.add("dragging");
    handle.onpointermove = (move) => {
      const now = performance.now();
      vx = (move.clientX - last.x) / Math.max(1, now - last.t);
      last = { x: move.clientX, t: now };
      raw = start + move.clientX - down.clientX;
      const next = policy.move(raw);
      width = next.width;
      sidebar.setWidth(width);
      $("aside").style.opacity = next.opacity ?? "";
    };
    handle.onpointerup = () => {
      handle.onpointermove = handle.onpointerup = null;
      document.body.classList.remove("dragging");
      $("aside").style.opacity = "";
      const end = policy.release(raw, vx, width);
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
  return syncOverlays();
}
