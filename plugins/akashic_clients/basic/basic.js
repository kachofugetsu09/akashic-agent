// 毛坯页：Core 自带的最小界面。聊天走 /api/chat 与 /ws，其余动作经 /api/self/invoke 调 Self-CLI 操作表。
import { $, esc, hex, regions, renderRegion, self, toast } from "./api.js";

export const state = {
  sessions: [], current: null, items: new Map(), oldest: null, hasMore: false,
  previews: new Map(), runtimes: [], defaultRuntime: "", socket: null, followed: "", outbox: [],
};

regions.set("timeline.empty", (el) => {
  el.innerHTML = `<div class="empty"><h1>想做什么？</h1><p>直接说。想要更多能力，也可以让我自己装扩展。</p></div>`;
});
regions.set("sidebar.header", (el) => {
  el.innerHTML = `<div class="brand">Akashic</div><button class="row-btn" type="button">＋ 新会话</button>`;
  el.querySelector("button").onclick = () => openSession(null);
});

// 会话目录：首屏一页，sessions.changed 时重读。
async function loadSessions() {
  const res = await fetch("/api/chat/sessions?page_size=100");
  if (res.ok) state.sessions = (await res.json()).items || [];
  renderList();
}
function renderList() {
  const rows = state.sessions.map((s) => {
    const title = s.title || s.first_message_content || "新会话";
    return `<button class="sess" type="button" data-key="${esc(s.key)}" aria-current="${s.key === state.current}">${esc(title)}</button>`;
  });
  $("list").innerHTML = rows.join("") || `<div class="hint" style="padding:6px 10px">还没有会话</div>`;
}

// 打开会话：先读尾页，再从尾页末尾续订；新会话由页面生成 ID，首条消息发出后才进目录。
async function openSession(key) {
  state.current = key || `akashic:${hex(16)}`;
  state.items = new Map();
  state.previews = new Map();
  state.oldest = null;
  state.hasMore = false;
  $("app").classList.remove("drawer");
  let through = -1;
  if (key) {
    const page = await (await fetch(`/api/chat/sessions/${encodeURIComponent(key)}/messages?page_size=60`)).json();
    addItems(page.items || []);
    state.hasMore = Boolean(page.has_more);
    through = page.through_seq ?? -1;
  }
  follow(through);
  renderList();
  renderTimeline(true);
}
async function loadEarlier() {
  const before = state.oldest;
  const res = await fetch(`/api/chat/sessions/${encodeURIComponent(state.current)}/messages?page_size=60&before_seq=${before}`);
  const page = await res.json();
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
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${proto}://${location.host}/ws?watch_sessions=true`);
  state.socket = socket;
  socket.onopen = () => {
    state.followed = "";
    if (state.current) follow(lastSeq());
    for (const frame of state.outbox.splice(0)) send(frame);
  };
  socket.onclose = () => setTimeout(connect, 1500);
  socket.onmessage = (event) => onFrame(JSON.parse(event.data));
}
function lastSeq() {
  return state.items.size ? Math.max(...state.items.keys()) : -1;
}
// 断线期间要发的帧先排队，重连并续订后按序补发，不吞用户的消息。
function send(frame) {
  if (state.socket?.readyState !== WebSocket.OPEN) return void state.outbox.push(frame);
  state.socket.send(JSON.stringify({ request_id: crypto.randomUUID(), ...frame }));
}
function follow(afterSeq) {
  if (!state.current || state.followed === state.current) return;
  if (state.socket?.readyState !== WebSocket.OPEN) return;
  state.followed = state.current;
  send({ type: "session.follow", version: 2, session_id: state.current, after_seq: afterSeq });
}
let sessionsTimer = 0;
function onFrame(frame) {
  if (frame.type === "sessions.changed") {
    clearTimeout(sessionsTimer);
    sessionsTimer = setTimeout(loadSessions, 300);
  } else if (frame.type === "messages.appended" && frame.session_id === state.current) {
    addItems(frame.items || []);
    renderTimeline(true);
  } else if (frame.type === "reply.status" && frame.session_id === state.current) {
    state.previews = new Map((frame.items || []).filter((i) => i.preview).map((i) => [i.handle, i.preview]));
    renderTimeline(true);
  } else if (frame.type === "error") {
    toast(frame.message || frame.detail || "出错了");
  }
}

// 时间线：用户正文、助手正文、工具调用与其结果配对折叠；隐藏片段不显示。
function textOf(parts) {
  return parts.filter((p) => p.kind === "text" && p.display !== "hidden").map((p) => p.value).join("");
}
function renderTimeline(stick) {
  const el = $("timeline");
  $("title").textContent = state.sessions.find((s) => s.key === state.current)?.title || titleFromItems() || "新会话";
  if (!state.runtimes.length) return renderConnect(el);
  const items = [...state.items.values()].sort((a, b) => a.seq - b.seq);
  if (!items.length && !state.previews.size) return renderRegion("timeline.empty", el);
  const results = new Map(items.filter((i) => i.body?.kind === "tool_result").map((i) => [`${i.body.call_ref?.message_id}:${i.body.call_ref?.part_index}`, i.body]));
  const rows = items.filter((i) => i.body?.kind !== "tool_result").map((item) => renderItem(item, results));
  for (const preview of state.previews.values()) rows.push(`<div class="a pending">${esc(preview.text || "…")}</div>`);
  const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  const more = state.hasMore ? `<button class="ghost more" type="button" id="earlier">加载更早的消息</button>` : "";
  el.innerHTML = `<div class="col">${more}${rows.join("")}</div>`;
  if (state.hasMore) $("earlier").onclick = loadEarlier;
  if (stick && atBottom) el.scrollTop = el.scrollHeight;
  else if (stick && !atBottom && rows.length < 3) el.scrollTop = el.scrollHeight;
}
function titleFromItems() {
  const first = [...state.items.values()].sort((a, b) => a.seq - b.seq).find((i) => i.author === "user");
  return first ? textOf(first.body?.parts || []).slice(0, 40) : "";
}
function renderItem(item, results) {
  const parts = item.body?.parts || [];
  if (item.author === "user") return `<div class="u">${esc(textOf(parts))}</div>`;
  const tools = parts.map((p, index) => [p, index]).filter(([p]) => p.kind === "tool_call").map(([p, index]) => {
    const result = results.get(`${item.id}:${index}`);
    const mark = !result ? "…" : result.outcome === "success" ? `<span class="ok">✓</span>` : `<span class="bad">✗</span>`;
    const args = JSON.stringify(p.arguments ?? {});
    return `<details class="tool"><summary>${esc(p.name)} ${esc(args.slice(0, 80))} ${mark}</summary><pre>${esc(args)}\n\n${esc(result ? textOf(result.parts || []) : "运行中…")}</pre></details>`;
  });
  const text = textOf(parts);
  const time = item.timestamp ? new Date(item.timestamp).toTimeString().slice(0, 5) : "";
  const meta = item.body?.finish === "continue" ? "" : `<div class="meta">${time}</div>`;
  return `<div class="a">${tools.join("")}${esc(text)}${text ? meta : ""}</div>`;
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
  follow(lastSeq());
  send({ type: "message.send", session_id: state.current, text, media: [] });
  $("input").value = "";
}

async function boot() {
  $("composer").onsubmit = submit;
  $("input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("composer").requestSubmit(); }
  });
  $("list").onclick = (event) => { const row = event.target.closest(".sess"); if (row) openSession(row.dataset.key); };
  $("menu").onclick = (event) => { event.stopPropagation(); $("app").classList.toggle("drawer"); };
  document.querySelector("main").addEventListener("click", () => $("app").classList.remove("drawer"));
  for (const name of ["sidebar.header", "sidebar.footer"]) renderRegion(name);
  try { await loadModels(); } catch (error) { toast(error.message); }
  await loadSessions();
  connect();
  await openSession(state.sessions[0]?.key || null);
}
document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", boot) : boot();
