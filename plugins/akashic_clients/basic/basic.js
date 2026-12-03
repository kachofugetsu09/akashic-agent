// 毛坯页：Core 自带的最小界面。聊天走 /api/chat 与 /ws，其余动作经 /api/self/invoke 调 Self-CLI 操作表。
import { $, esc, hex, regions, self, toast } from "./api.js";
import { applyValue, icon, partRenderer, renderRegion, runBehavior, sessionsChanged, sidebar, startHost, syncOverlays } from "./host.js";
import { installSettings, openSettings } from "./settings.js";

export const state = {
  sessions: [], current: null, items: new Map(), oldest: null, hasMore: false,
  previews: new Map(), loading: false, runtimes: [], defaultRuntime: "", socket: null, followed: "", filter: "",
  gen: 0, pending: new Map(), failed: new Map(), cursor: null, followRequest: "", ready: false,
};
// 普通 HTTP 不是安全上下文，没有 crypto.randomUUID；用 getRandomValues 拼一个 v4 形状的 ID。
const uuid = () => {
  const h = hex(16);
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-4${h.slice(13, 16)}-${(8 | (parseInt(h[16], 16) & 3)).toString(16)}${h.slice(17, 20)}-${h.slice(20)}`;
};

regions.set("timeline.empty", (el) => {
  el.innerHTML = `<div class="empty"><h1>想做什么？</h1><p>直接说。想要更多能力，也可以让我自己装扩展。</p></div>`;
});
regions.set("sidebar.header", (el) => {
  el.innerHTML = `<div class="brand">Akashic<button class="iconbtn collapse" type="button" aria-label="收起侧栏">${icon("collapse")}</button></div><button class="row-btn" type="button">${icon("newChat")} 新会话</button>`;
  el.querySelector(".collapse").onclick = () => sidebar.collapse();
  el.querySelector(".row-btn").onclick = () => openSession(null);
});

// 会话目录：首屏一页，"更多会话"按游标续读；sessions.changed 只重读首页，并保留已续读的更早会话。
async function loadSessions(more = false) {
  const cursor = more && state.cursor ? `&after_time=${encodeURIComponent(state.cursor.updated_at)}&after_key=${encodeURIComponent(state.cursor.session_id)}` : "";
  const res = await fetch(`/api/chat/sessions?page_size=100${cursor}`);
  if (!res.ok) return;
  const page = await res.json();
  const fresh = page.items || [];
  const keys = new Set(fresh.map((s) => s.key));
  // 按 key 合并：新页的条目替换旧的，已续读的其余会话都留着，再按服务端的排序（更新时间、key 倒序）重排。
  const merged = [...fresh, ...state.sessions.filter((s) => !keys.has(s.key))];
  state.sessions = more ? [...state.sessions, ...fresh.filter((s) => !state.sessions.some((o) => o.key === s.key))]
    : merged.sort((a, b) => (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  if (more || !state.cursor) state.cursor = page.next_cursor || null;
  renderList();
  sessionsChanged(state.sessions);
}
function renderList() {
  const query = state.filter.trim().toLowerCase();
  const visible = applyValue("session.list", state.sessions).filter((s) => !query || (s.title || s.first_message_content || "").toLowerCase().includes(query));
  const rows = visible.map((s) => {
    const title = sessionTitle(s);
    return `<button class="sess" type="button" data-key="${esc(s.key)}" aria-current="${s.key === state.current}">${esc(title)}</button>`;
  });
  const more = state.cursor ? `<button class="row-btn more-sess" type="button">更多会话</button>` : "";
  $("list").innerHTML = (rows.join("") || `<div class="hint" style="padding:6px 10px">${query ? "没有匹配的会话" : "还没有会话"}</div>`) + more;
}

function sessionTitle(s) {
  return applyValue("session.title", s.title || s.first_message_content || "新会话", { session: s });
}

// 打开会话走行为变换 session.open，包可以在打开前后做事或改成别的打开方式。
const openSession = (key) => runBehavior("session.open", { key }, (ctx) => showSession(ctx.key));

// 打开会话：先读尾页，再从尾页末尾续订；新会话由页面生成 ID，首条消息发出后才进目录。
// 每次打开记一个代次：切走之后才返回的旧响应不得写进新会话，也不得影响续订游标。
async function showSession(key) {
  const gen = ++state.gen;
  state.current = key || `akashic:${hex(16)}`;
  state.items = new Map();
  state.previews = new Map();
  state.oldest = null;
  state.hasMore = false;
  $("app").classList.remove("drawer");
  let through = -1;
  state.loading = Boolean(key);
  if (key) {
    const page = await (await fetch(`/api/chat/sessions/${encodeURIComponent(key)}/messages?page_size=60`)).json();
    if (gen !== state.gen) return;
    state.loading = false;
    addItems(page.items || []);
    state.hasMore = Boolean(page.has_more);
    through = page.through_seq ?? -1;
  }
  follow(through);
  renderList();
  renderTimeline(true);
}
async function loadEarlier() {
  const gen = state.gen;
  const res = await fetch(`/api/chat/sessions/${encodeURIComponent(state.current)}/messages?page_size=60&before_seq=${state.oldest}`);
  const page = await res.json();
  if (gen !== state.gen) return;
  addItems(page.items || []);
  state.hasMore = Boolean(page.has_more);
  renderTimeline(false);
}
function addItems(items) {
  for (const item of items) {
    state.items.set(item.seq, item);
    if (state.oldest === null || item.seq < state.oldest) state.oldest = item.seq;
  }
}

// WebSocket：订阅当前会话的消息与回复预览；断线后按已收到的最后 seq 续订。
// 用户消息在服务端回 message.accepted（或已入账）之前一直留在 pending，重连后用同一个 request_id 重发（服务端按 ID 去重）。
// 重连顺序：先重发 pending（发往哪个会话，连接就绑到哪个），再订阅当前会话，免得被重发撤掉订阅。
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${proto}://${location.host}/ws?watch_sessions=true`);
  state.socket = socket;
  socket.onopen = () => {
    state.followed = "";
    for (const frame of state.pending.values()) transmit(frame);
    if (state.current) follow(lastSeq());
  };
  socket.onclose = () => setTimeout(connect, 1500);
  socket.onmessage = (event) => onFrame(JSON.parse(event.data));
}
function lastSeq() {
  return state.items.size ? Math.max(...state.items.keys()) : -1;
}
function transmit(frame) {
  if (state.socket?.readyState !== WebSocket.OPEN) return false;
  state.socket.send(JSON.stringify({ request_id: uuid(), ...frame }));
  return true;
}
function follow(afterSeq) {
  if (!state.current || state.followed === state.current) return;
  const request_id = uuid();
  if (transmit({ type: "session.follow", request_id, version: 2, session_id: state.current, after_seq: afterSeq })) {
    state.followed = state.current;
    state.followRequest = request_id;
  }
}
function sendMessage(text) {
  const frame = { type: "message.send", request_id: uuid(), session_id: state.current, text, media: [] };
  state.pending.set(frame.request_id, frame);
  transmit(frame);
}
let sessionsTimer = 0;
function onFrame(frame) {
  if (frame.type === "sessions.changed") {
    clearTimeout(sessionsTimer);
    sessionsTimer = setTimeout(loadSessions, 300);
  } else if (frame.type === "message.accepted") {
    state.pending.delete(frame.request_id);
  } else if (frame.type === "messages.appended" && frame.session_id === state.current) {
    (frame.items || []).forEach((item) => state.pending.delete(item.id));
    addItems(frame.items || []);
    renderTimeline(true);
    // 一轮回复结束时核对界面包：Agent 刚在对话里装的界面包不用刷新就生效。
    if ((frame.items || []).some((i) => i.author !== "user" && i.body?.kind !== "tool_result" && i.body?.finish !== "continue")) syncOverlays();
  } else if (frame.type === "reply.status" && frame.session_id === state.current) {
    state.previews = new Map((frame.items || []).filter((i) => i.preview).map((i) => [i.handle, i.preview]));
    renderTimeline(true);
  } else if (frame.type === "error") {
    // 被拒收的消息不再自动重发：还在原会话且输入框空着，就把原文放回去；否则记进这个会话的失败列表，
    // 在时间线末尾显示原文，可以重试或丢弃，不会因为已经开始打下一条而丢掉。
    const rejected = state.pending.get(frame.request_id);
    state.pending.delete(frame.request_id);
    if (rejected && rejected.session_id === state.current && !$("input").value) $("input").value = rejected.text;
    else if (rejected) { state.failed.set(rejected.request_id, rejected); renderTimeline(true); }
    if (frame.request_id && frame.request_id === state.followRequest) state.followed = "";
    toast(frame.message || frame.detail || "出错了");
  }
}

// 时间线：用户正文、助手正文、工具调用与其结果配对折叠；隐藏片段不显示。
function textOf(parts) {
  return parts.filter((p) => p.kind === "text" && p.display !== "hidden").map((p) => p.value).join("");
}
// 包登记了渲染器的片段先输出占位，整页写好后再把包的渲染挂上去；抛错的那条换回默认 HTML。
let mounts = [];
const warnedParts = new Set();
function slot(key, data, fallback) {
  const renderer = partRenderer(key);
  if (!renderer) return fallback;
  mounts.push({ renderer, data, fallback });
  return `<div class="part" data-mount="${mounts.length - 1}"></div>`;
}
function mountParts(el, pending) {
  const disposers = [];
  pending.forEach((m, index) => {
    const target = el.querySelector(`[data-mount="${index}"]`);
    if (!target) return;
    try {
      const dispose = m.renderer.render(target, m.data, m.renderer.host);
      if (typeof dispose === "function") disposers.push(dispose);
    } catch (error) {
      // 时间线随回复预览反复重画，同一个包在同一条消息上的错误只记一次。
      const seen = `${m.renderer.pkg}:${m.data.item?.id}`;
      if (!warnedParts.has(seen)) console.warn(`[basic] ${m.renderer.pkg} 渲染消息出错，这一条用默认显示`, error);
      warnedParts.add(seen);
      target.innerHTML = m.fallback;
    }
  });
  el.dispose = () => { disposers.forEach((d) => { try { d(); } catch (error) { console.warn(error); } }); el.dispose = null; };
}

function renderTimeline(stick) {
  const el = $("timeline");
  mounts = [];
  const listed = state.sessions.find((s) => s.key === state.current);
  $("title").textContent = listed ? sessionTitle(listed) : titleFromItems() || "新会话";
  el.dispose?.();
  el.dispose = null;
  if (!state.runtimes.length) return renderConnect(el);
  const items = [...state.items.values()].sort((a, b) => a.seq - b.seq);
  const failed = [...state.failed.values()].filter((f) => f.session_id === state.current);
  if (!items.length && !state.previews.size && !failed.length) return renderRegion("timeline.empty", el);
  const results = new Map(items.filter((i) => i.body?.kind === "tool_result").map((i) => [`${i.body.call_ref?.message_id}:${i.body.call_ref?.part_index}`, i.body]));
  const calls = new Set(items.flatMap((i) => (i.body?.parts || []).map((p, index) => (p.kind === "tool_call" ? `${i.id}:${index}` : ""))));
  const rows = items.map((item) => (item.body?.kind !== "tool_result" ? renderItem(item, results)
    : calls.has(`${item.body.call_ref?.message_id}:${item.body.call_ref?.part_index}`) ? "" : renderOrphan(item.body)));
  for (const preview of state.previews.values()) rows.push(`<div class="a pending">${esc(preview.text || "…")}</div>`);
  for (const f of failed) rows.push(`<div class="u failed">${esc(f.text)}<div class="meta"><span class="bad">没有发出去</span> <button class="ghost" type="button" data-retry="${esc(f.request_id)}">重试</button> <button class="ghost" type="button" data-drop="${esc(f.request_id)}">丢弃</button></div></div>`);
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  const opened = new Set([...el.querySelectorAll("details[data-k][open]")].map((d) => d.dataset.k));
  const more = state.hasMore ? `<button class="ghost more" type="button" id="earlier">加载更早的消息</button>` : "";
  el.innerHTML = `<div class="col">${more}${rows.join("")}</div>`;
  mountParts(el, mounts);
  el.querySelectorAll("details[data-k]").forEach((d) => { if (opened.has(d.dataset.k)) d.open = true; });
  if (state.hasMore) $("earlier").onclick = loadEarlier;
  el.querySelectorAll("[data-retry],[data-drop]").forEach((button) => {
    button.onclick = () => {
      const f = state.failed.get(button.dataset.retry || button.dataset.drop);
      state.failed.delete(f.request_id);
      if (button.dataset.retry) { follow(lastSeq()); sendMessage(f.text); }
      renderTimeline(true);
    };
  });
  if (stick && atBottom) el.scrollTop = el.scrollHeight;
  else if (stick && !atBottom && rows.length < 3) el.scrollTop = el.scrollHeight;
}
function titleFromItems() {
  const first = [...state.items.values()].sort((a, b) => a.seq - b.seq).find((i) => i.author === "user");
  return first ? textOf(first.body?.parts || []).slice(0, 40) : "";
}
// 调用不在已加载窗口里的工具结果：单独显示，不因分页把执行结果藏掉。
function renderOrphan(body) {
  const mark = body.outcome === "success" ? `<span class="ok">✓</span>` : `<span class="bad">✗</span>`;
  return `<div class="a"><details class="tool"><summary>工具结果 ${mark}</summary><pre>${esc(textOf(body.parts || []))}</pre></details></div>`;
}
function renderItem(item, results) {
  if (item.body?.kind === "control") {
    if (item.body.action === "failure") return `<div class="a"><span class="bad">回复失败：${esc(item.body.reason || "未知原因")}</span></div>`;
    return item.body.action === "abandon" ? `<div class="a hint">这一轮已停止</div>` : "";
  }
  const parts = item.body?.parts || [];
  if (item.author === "user") return `<div class="u">${esc(textOf(parts))}</div>`;
  const tools = parts.map((p, index) => [p, index]).filter(([p]) => p.kind === "tool_call").map(([p, index]) => {
    const result = results.get(`${item.id}:${index}`);
    const mark = !result ? "…" : result.outcome === "success" ? `<span class="ok">✓</span>` : `<span class="bad">✗</span>`;
    const args = JSON.stringify(p.arguments ?? {});
    return slot(`tool:${p.name}`, { call: p, result, item }, `<details class="tool" data-k="${esc(`${item.id}:${index}`)}"><summary>${esc(p.name)} ${esc(args.slice(0, 80))} ${mark}</summary><pre>${esc(args)}\n\n${esc(result ? textOf(result.parts || []) : "运行中…")}</pre></details>`);
  });
  const text = textOf(parts);
  const time = item.timestamp ? new Date(item.timestamp).toTimeString().slice(0, 5) : "";
  const meta = item.body?.finish === "continue" ? "" : `<div class="meta">${time}</div>`;
  const body = text ? slot("text", { text, item }, esc(text)) : "";
  return `<div class="a">${tools.join("")}${body}${text ? meta : ""}</div>`;
}

// 模型：只认"有没有可用的聊天模型"和"默认是哪一个"；连接卡片走与设置页相同的 Self-CLI 命令。
export async function loadModels() {
  const data = await self(["model", "chat", "list"]);
  state.runtimes = data.runtimes || [];
  state.defaultRuntime = data.defaultRuntime || "";
  const current = state.runtimes.find((r) => r.id === state.defaultRuntime);
  $("modelChip").textContent = current ? `${current.model} ▾` : "未连接模型";
}
function renderConnect(el) {
  el.innerHTML = `<div class="empty"><h1>先连一个对话模型</h1><p>任何 OpenAI 兼容地址都行。连上就能聊，其余能力之后让我自己装。</p>
    <form class="card" id="connect">
      <label for="endpoint">地址</label><input class="field" id="endpoint" required type="url" placeholder="https://api.example.com/v1">
      <label for="apiKey">API Key</label><input class="field" id="apiKey" type="password" autocomplete="off" placeholder="sk-…">
      <div class="row end"><span class="hint" id="connectHint" style="flex:1">保存后读取模型，第一个设为默认</span><button class="primary" type="submit">保存</button></div>
    </form></div>`;
  $("connect").onsubmit = async (event) => {
    event.preventDefault();
    const button = event.submitter;
    button.disabled = true;
    $("connectHint").textContent = "连接中…";
    try {
      await connectModel($("endpoint").value.trim(), $("apiKey").value.trim());
      await loadModels();
      renderTimeline(false);
    } catch (error) {
      $("connectHint").innerHTML = `<span class="bad">${esc(error.message)}</span>`;
      button.disabled = false;
    }
  };
}
export async function connectModel(endpoint, apiKey, makeDefault = true) {
  const id = `openai-compatible-${hex(16)}`;
  const revision = async () => (await self(["model", "catalog", "show"])).revision;
  await self(["model", "connection", "add", "--expected_revision", await revision(), "--connection_id", id,
    "--name", new URL(endpoint).host, "--driver_id", "openai-compatible", "--endpoint", endpoint,
    "--auth_identity", `api:${id}`, "--credential", JSON.stringify({ driver: "api_key", access_token: apiKey }),
    "--driver_config", JSON.stringify({ format_version: 1, catalog_provider_id: "openai", thinking_format: "none", allow_unverified_manual: true }),
    "--catalog_mode", "all", "--adopt_models", "[]"]);
  await self(["model", "connection", "discover-saved", "--expected_revision", await revision(), "--connection_id", id]);
  const catalog = await self(["model", "catalog", "show"]);
  const model = (catalog.models || []).find((m) => m.connectionId === id && m.kind === "chat" && m.availability !== "disabled");
  if (!model) throw new Error("没有读到可用的聊天模型，检查地址和 Key");
  if (makeDefault) await self(["model", "default", "set", "--expected_revision", catalog.revision, "--role", JSON.stringify("default"), "--model_id", model.id]);
}

// 发送：页面先订阅再发，回复经 reply.status 预览、messages.appended 定稿。
function submit(event) {
  event.preventDefault();
  const text = $("input").value.trim();
  if (!text || !state.runtimes.length) return;
  if (!state.current) openSession(null);
  // 发送走行为变换 message.send：包可以改写正文或拦下，调 next() 才真正发出。
  runBehavior("message.send", { text, session: state.current }, (ctx) => {
    follow(lastSeq());
    sendMessage(ctx.text);
  });
  $("input").value = "";
}

async function boot() {
  $("composer").onsubmit = submit;
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  });
  $("list").onclick = (event) => {
    if (event.target.closest(".more-sess")) return void loadSessions(true);
    const row = event.target.closest(".sess");
    if (row) openSession(row.dataset.key);
  };
  $("menu").onclick = (event) => { event.stopPropagation(); $("app").classList.toggle("drawer"); };
  document.querySelector("main").addEventListener("click", () => $("app").classList.remove("drawer"));
  installSettings({ loadModels, connectModel, refresh: () => renderTimeline(false), synced: syncOverlays });
  // 包登记或卸载后重画会话列表、标题和时间线；首屏数据读完之前、会话历史还在读时不画时间线，
  // 用户正在填的连模型卡和首装卡也不重画，免得清掉输入。
  const refreshViews = () => {
    if (!state.ready) return;
    renderList();
    if (!state.loading && !$("connect") && !$("pick")) renderTimeline(false);
  };
  startHost({ openSession, openSettings, refreshViews, setFilter: (query) => { state.filter = query; renderList(); } });
  try { await loadModels(); } catch (error) { toast(error.message); }
  await loadSessions();
  state.ready = true;
  connect();
  await openSession(state.sessions[0]?.key || null);
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
else boot();
