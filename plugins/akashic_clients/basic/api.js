// 毛坯页的公共小件：Self-CLI 调用、提示条与转义。
export const $ = (id) => document.getElementById(id);
export const esc = (value) => String(value).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
export const hex = (n) => [...crypto.getRandomValues(new Uint8Array(n))].map((b) => b.toString(16).padStart(2, "0")).join("");

// Self-CLI：毛坯页除聊天外的唯一后端入口，结果与终端 akashic self 同形。
export async function self(argv) {
  const res = await fetch("/api/self/invoke", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ argv: argv.map(String) }),
  });
  if (!res.ok) throw new Error(`操作入口不可用（${res.status}）`);
  const out = await res.json();
  if (!out.ok) throw new Error(out.summary || "操作失败");
  return out.data || {};
}

export function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.style.display = "block";
  clearTimeout(el.hideTimer);
  el.hideTimer = setTimeout(() => (el.style.display = "none"), 3600);
}

// 区域：毛坯给每块界面一个名字和默认渲染，外部包将来按名字覆盖。
export const regions = new Map();
export function renderRegion(name, target) {
  const el = target || document.querySelector(`[data-region="${name}"]`);
  const render = regions.get(name);
  if (!el || !render) return;
  el.replaceChildren();
  render(el);
}
