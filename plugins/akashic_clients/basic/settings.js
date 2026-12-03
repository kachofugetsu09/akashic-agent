// 设置（模型、插件）与首装挑选：全部经 Self-CLI，与 Agent 用的是同一批命令。
import { $, esc, regions, self, toast } from "./api.js";

let hooks = { loadModels: async () => {}, connectModel: async () => {}, refresh: () => {}, synced: async () => {} };
let tab = "models";
let pluginTab = "installed";
let firstPick = null;

export function installSettings(next) {
  hooks = next;
  regions.set("sidebar.footer", (el) => {
    el.innerHTML = `<div class="foot"><button class="row-btn" type="button">设置</button></div>`;
    el.querySelector("button").onclick = () => openSettings();
  });
  const empty = regions.get("timeline.empty");
  regions.set("timeline.empty", (el) => (firstPick ? renderPick(el) : empty(el)));
  $("modelChip").onclick = () => openSettings("models");
  loadFirstPick();
}

export function openSettings(next) {
  if (next) tab = next;
  let dialog = $("settings");
  if (!dialog) {
    dialog = document.createElement("dialog");
    dialog.id = "settings";
    dialog.className = "settings";
    document.body.append(dialog);
    dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
  }
  if (!dialog.open) dialog.showModal();
  renderSettings();
}

// 框架：左侧两节、右侧内容；每次切换都重读，保证看到的是操作表的当前状态。
async function renderSettings() {
  const dialog = $("settings");
  dialog.innerHTML = `<nav class="snav"><button type="button" data-tab="models">模型</button><button type="button" data-tab="plugins">插件</button></nav>
    <section class="sbody" id="sbody"><p class="hint">读取中…</p></section><button class="iconbtn sclose" type="button" aria-label="关闭">×</button>`;
  dialog.querySelectorAll("[data-tab]").forEach((b) => {
    b.setAttribute("aria-current", String(b.dataset.tab === tab));
    b.onclick = () => { tab = b.dataset.tab; renderSettings(); };
  });
  dialog.querySelector(".sclose").onclick = () => dialog.close();
  try {
    await (tab === "models" ? renderModels($("sbody")) : renderPlugins($("sbody")));
  } catch (error) {
    $("sbody").innerHTML = `<p class="bad">${esc(error.message)}</p>`;
  }
}

// 模型：连接列表、默认对话模型、添加连接。更细的设置在完整界面里。
async function renderModels(el) {
  const catalog = await self(["model", "catalog", "show"]);
  const chat = (catalog.models || []).filter((m) => m.kind === "chat" && m.availability !== "disabled");
  const names = new Map((catalog.connections || []).map((c) => [c.id, c.name]));
  const current = catalog.roleBindings?.default;
  el.innerHTML = `<h2>模型</h2>
    <label for="defaultModel">默认对话模型</label>
    <select class="field" id="defaultModel">${chat.map((m) => `<option value="${esc(m.id)}" ${m.id === current ? "selected" : ""}>${esc(m.model)} · ${esc(names.get(m.connectionId) || "")}</option>`).join("") || "<option>尚未配置</option>"}</select>
    <h3>添加连接</h3>
    <form id="addConn"><label for="addEndpoint">地址</label><input class="field" id="addEndpoint" type="url" required placeholder="https://api.example.com/v1">
      <label for="addKey">API Key</label><input class="field" id="addKey" type="password" autocomplete="off">
      <div class="row end"><button class="primary" type="submit">读取模型并添加</button></div></form>
    <p class="hint">预设服务商、用量与额度在完整界面里。</p>`;
  // 每次写完都重读重画：下一次切换用的是最新 revision，失败时界面也回到服务端的真实选择。
  $("defaultModel").onchange = async (event) => {
    try {
      await self(["model", "default", "set", "--expected_revision", catalog.revision, "--role", JSON.stringify("default"), "--model_id", event.target.value]);
      await hooks.loadModels();
      toast("默认模型已切换");
    } catch (error) { toast(error.message); }
    renderSettings();
  };
  $("addConn").onsubmit = async (event) => {
    event.preventDefault();
    event.submitter.disabled = true;
    try {
      await hooks.connectModel($("addEndpoint").value.trim(), $("addKey").value.trim(), !chat.length);
      await hooks.loadModels();
      toast("连接已添加");
    } catch (error) { toast(error.message); }
    renderSettings();
  };
}

// 插件：已安装（启停、检查更新）、可安装（按组）、来源。
async function renderPlugins(el) {
  const tabs = [["installed", "已安装"], ["available", "可安装"], ["sources", "来源"]];
  el.innerHTML = `<h2>插件</h2><div class="row">${tabs.map(([k, n]) => `<button class="ghost" type="button" data-ptab="${k}" aria-current="${k === pluginTab}">${n}</button>`).join("")}</div><div id="pbody"></div>`;
  el.querySelectorAll("[data-ptab]").forEach((b) => (b.onclick = () => { pluginTab = b.dataset.ptab; renderSettings(); }));
  const body = $("pbody");
  if (pluginTab === "installed") return renderInstalled(body);
  if (pluginTab === "available") return renderAvailable(body);
  return renderSources(body);
}
async function renderInstalled(el) {
  const plugins = (await self(["plugin", "list"])).plugins || [];
  const extra = plugins.filter((p) => p.source !== "builtin");
  const core = plugins.length - extra.length;
  const rows = extra.map((p) => `<div class="item"><div><b>${esc(p.name)}</b><div class="hint">${esc(p.description || "")}${p.error ? ` · <span class="bad">${esc(p.error)}</span>` : ""}</div></div>
      <input type="checkbox" role="switch" data-id="${esc(p.id)}" ${p.enabled ? "checked" : ""} aria-label="启用 ${esc(p.name)}"></div>`).join("");
  el.innerHTML = `${rows ? `<div class="items">${rows}</div>` : `<p class="hint">只装了核心。去"可安装"里挑，或者直接在对话里让 Agent 装。</p>`}
    <p class="hint">另有 ${core} 个核心组件随 Core 发布。</p>
    <div class="row"><button class="ghost" type="button" id="checkUpdates">检查更新</button><span class="hint" id="updates"></span></div>`;
  el.querySelectorAll("[data-id]").forEach((box) => (box.onchange = async () => {
    try { await self(["plugin", "set-enabled", "--plugin_id", box.dataset.id, "--enabled", String(box.checked)]); await hooks.synced(); }
    catch (error) { toast(error.message); box.checked = !box.checked; }
  }));
  $("checkUpdates").onclick = async () => {
    $("updates").textContent = "检查中…";
    const data = await self(["plugin", "updates"]);
    const list = data.updates || data.plugins || [];
    $("updates").innerHTML = list.length ? `${list.length} 个可更新 <button class="ghost" type="button" id="upgradeAll">全部更新</button>` : "都是最新的";
    if (list.length) $("upgradeAll").onclick = () => runTask(["plugin", "upgrade"], $("updates"));
  };
}
async function renderAvailable(el) {
  const data = await self(["plugin", "installable"]);
  el.innerHTML = (data.groups || []).map((g) => `<h3>${esc(g.title)}</h3><div class="items">${g.packages.map((p) => `<div class="item"><div><b>${esc(p.name)}</b><div class="hint">${esc(p.desc)}</div></div>
      ${p.installed ? `<span class="hint">已安装</span>` : `<button class="primary" type="button" data-install="${esc(p.id)}">安装</button>`}</div>`).join("")}</div>`).join("")
    + (data.unreachable?.length ? `<p class="hint">取不到：${esc(data.unreachable.join("、"))}</p>` : "") + `<p class="hint" id="taskNote"></p>`;
  el.querySelectorAll("[data-install]").forEach((b) => (b.onclick = () => runTask(["plugin", "install", "--names", JSON.stringify([b.dataset.install])], $("taskNote"))));
}
async function renderSources(el) {
  const sources = (await self(["plugin", "source", "list"])).sources || [];
  el.innerHTML = `<div class="items">${sources.map((s) => `<div class="item"><div><b>${esc(s.name)}</b><div class="hint">${esc(s.url)}</div></div>
      ${s.official ? `<span class="hint">官方</span>` : `<button class="ghost" type="button" data-remove="${esc(s.name)}">移除</button>`}</div>`).join("")}</div>
    <h3>添加私有源</h3><form id="addSource"><label for="srcUrl">仓库地址</label><input class="field" id="srcUrl" required>
      <label for="srcName">名称</label><input class="field" id="srcName" required pattern="[a-z0-9_-]+">
      <label for="srcToken">只读 token（公开仓库不用填）</label><input class="field" id="srcToken" type="password" autocomplete="off">
      <div class="row end"><button class="primary" type="submit">添加</button></div></form>`;
  el.querySelectorAll("[data-remove]").forEach((b) => (b.onclick = async () => { await self(["plugin", "source", "remove", "--name", b.dataset.remove]); renderSettings(); }));
  $("addSource").onsubmit = async (event) => {
    event.preventDefault();
    const argv = ["plugin", "source", "add", "--name", $("srcName").value.trim(), "--url", $("srcUrl").value.trim()];
    if ($("srcToken").value) argv.push("--token", $("srcToken").value);
    try { await self(argv); toast("来源已添加"); renderSettings(); } catch (error) { toast(error.message); }
  };
}

// 安装和更新都是后台任务：记住发起时拿到的任务 ID，只认这个任务的结果。
// install-status 只给最近一个任务；ID 变了说明本次已结束、又有别的任务开始，这时如实说结果未知。
// 返回 { ok, reason }：ok 只在本任务成功且每个包都装上时为真。
async function runTask(argv, note) {
  let id;
  try { id = (await self(argv)).id; } catch (error) { toast(error.message); return { ok: false, reason: error.message }; }
  for (;;) {
    const task = (await self(["plugin", "install-status"])).task;
    if (!task || task.id !== id || task.state !== "running") {
      const mine = task && task.id === id;
      const bad = mine ? (task.outcomes || []).filter((o) => !["installed", "upgraded", "current"].includes(o.result)) : [];
      const ok = Boolean(mine && task.state === "succeeded" && !bad.length);
      const reason = !mine ? "本次任务的结果读不到了，请在插件页确认" : ok ? "" : bad.map((o) => `${o.name}：${o.detail || o.result}`).join("；") || (task.tail || []).slice(-1)[0] || "安装没有成功";
      toast(ok ? "完成" : reason);
      await hooks.synced();
      if ($("settings")?.open) renderSettings();
      return { ok, reason };
    }
    if (note) note.textContent = task.progress ? `正在处理（${task.progress.done + 1}/${task.progress.total}）${task.progress.current}` : "正在处理…";
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

// 首装挑选：服务端标着"等待首装挑选"，或上一次首装任务失败了，就出现在空白页。
// 只有"只用核心"或首装成功才离开；拒收和失败都留在卡片上，写明原因、可以重试。
let pickError = "";
const picked = new Set();
async function loadFirstPick() {
  try {
    const [data, status] = await Promise.all([self(["plugin", "installable"]), self(["plugin", "install-status"])]);
    const task = status.task;
    // 失败的首装任务只在首装窗口还开着时算数：点过“只用核心”后窗口已关，历史失败不再把卡片拉回来。
    const failed = data.first_install_open && task?.first_install && ["failed", "unknown"].includes(task.state);
    if (failed) pickError = `上次首装没有完成：${(task.outcomes || []).filter((o) => o.result !== "installed").map((o) => o.name).join("、") || (task.tail || []).slice(-1)[0] || "原因见插件页"}`;
    firstPick = data.first_install || failed ? data : null;
  } catch { firstPick = null; }
  if (firstPick) hooks.refresh();
}
function renderPick(el) {
  el.innerHTML = `<div class="empty"><h1>要不要顺便装点功能？</h1><p>来自官方源，按组勾选，依赖会自动带上。也可以只用核心，以后在设置里装，或者直接让我装。</p>
    <form class="card" id="pick">${firstPick.groups.map((g) => `<h3>${esc(g.title)}</h3>${g.packages.map((p) => `<label class="row"><input type="checkbox" value="${esc(p.id)}" ${p.installed || g.required || picked.has(p.id) ? "checked" : ""} ${g.required ? "disabled" : ""}> <b>${esc(p.name)}</b> <span class="hint">${esc(p.desc)}</span></label>`).join("")}`).join("")}
      <div class="row end"><span class="hint" id="pickNote" style="flex:1">${pickError ? `<span class="bad">${esc(pickError)}</span>` : ""}</span><button class="ghost" type="button" id="skipPick">只用核心</button><button class="primary" type="submit">安装选中的</button></div></form></div>`;
  $("skipPick").onclick = async () => { await self(["plugin", "first-install", "decline"]); firstPick = null; hooks.refresh(); };
  $("pick").onsubmit = async (event) => {
    event.preventDefault();
    const installed = new Set(firstPick.groups.flatMap((g) => g.packages.filter((p) => p.installed).map((p) => p.id)));
    const names = [...el.querySelectorAll("input:checked")].map((b) => b.value).filter((n) => !installed.has(n));
    if (!names.length) return void ($("pickNote").textContent = "没有勾选要装的包；不装就点“只用核心”");
    picked.clear();
    names.forEach((n) => picked.add(n));
    event.submitter.disabled = true;
    const result = await runTask(["plugin", "install", "--names", JSON.stringify(names), "--first_install", "true"], $("pickNote"));
    if (result.ok) { pickError = ""; firstPick = null; return void hooks.refresh(); }
    // 部分装上时重读可安装列表：已装的包标成已装，重试只提交剩下的。
    await loadFirstPick();
    pickError = result.reason;
    hooks.refresh();
  };
}
