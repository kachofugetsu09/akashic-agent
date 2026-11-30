/** 真实 Chromium + CDP 弱网模拟：验证弱网加载速度、工具折叠跳变、切会话定位与侧栏项目吸顶收起。 */
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { gzipSync } from "node:zlib";
import { mkdtempSync, mkdirSync, readFileSync, existsSync, writeFileSync } from "node:fs";
import { resolve, dirname, extname } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { WebSocketServer } from "ws";
import { chromium } from "playwright-core";
import { desktopModels } from "../../../../../scripts/webui-performance/fixtures.mjs";

const sourceIndex = process.argv.indexOf("--source");
const repo = sourceIndex < 0
  ? resolve(dirname(fileURLToPath(import.meta.url)), "../../../../..")
  : resolve(process.argv[sourceIndex + 1]);
const baseline = process.argv.includes("--baseline");
const root = process.env.EVIDENCE_DIR
  ? resolve(process.env.EVIDENCE_DIR)
  : mkdtempSync(resolve(tmpdir(), "akashic-weak-net-"));
mkdirSync(root, { recursive: true });
console.info("证据目录:", root);

const build = spawnSync(
  process.execPath,
  [
    resolve(repo, "node_modules/vite/bin/vite.js"),
    "build",
    "--config",
    "frontend/plugins/akashic_clients/chat/vite.harness.config.ts",
    "--outDir",
    resolve(root, "dist"),
  ],
  { cwd: repo, encoding: "utf8" },
);
writeFileSync(resolve(root, "build.log"), (build.stdout ?? "") + (build.stderr ?? ""));
assert.equal(build.status, 0, "前端构建失败，见 " + resolve(root, "build.log"));

// 构造测试数据：
// 1. session-live：正在运行中，有 10 条连续 finish=continue 的 output + 10 个已完成工具调用
// 2. session-long：多轮长对话（50 条大体积消息），最后一轮用户消息后面跟着很长的 agent 回复
// 3. session-b：轻量会话，用于来回切换
// 4. proj-alpha 项目下共 75 个会话，用于验证侧栏项目展开后的 sticky 吸顶收起
const SESSION_LIVE = "akashic:session-live";
const SESSION_LONG = "akashic:session-long";
const SESSION_B = "akashic:session-b";

function makeLiveMessages() {
  const items = [];
  let seq = 0;
  items.push({
    id: "live-u0",
    seq: seq++,
    author: "user",
    actor: "user",
    source: "akashic",
    timestamp: "2026-11-30T10:00:00Z",
    session_id: SESSION_LIVE,
    attachments: [],
    body: { kind: "input", parts: [{ kind: "text", value: "请排查弱网下工具调用跳变的问题" }] },
  });
  for (let i = 0; i < 10; i++) {
    const outId = `live-out-${i}`;
    items.push({
      id: outId,
      seq: seq++,
      author: "assistant",
      actor: "model",
      source: "akashic",
      timestamp: `2026-11-30T10:00:${String(i + 1).padStart(2, "0")}Z`,
      session_id: SESSION_LIVE,
      attachments: [],
      body: {
        kind: "output",
        finish: "continue",
        parts: [
          {
            kind: "tool_call",
            binding_id: `call-${i}`,
            name: "read_file",
            arguments: { path: `frontend/plugins/akashic_clients/chat/src/module-${i}.tsx` },
          },
        ],
      },
    });
    items.push({
      id: `live-res-${i}`,
      seq: seq++,
      author: "tool",
      actor: "tool",
      source: "akashic",
      timestamp: `2026-11-30T10:00:${String(i + 1).padStart(2, "0")}Z`,
      session_id: SESSION_LIVE,
      attachments: [],
      body: {
        kind: "tool_result",
        call_ref: { message_id: outId, part_index: 0 },
        outcome: "success",
        parts: [{ kind: "text", value: `// module-${i}.tsx content\n${"const line = 1;\n".repeat(40)}` }],
      },
    });
  }
  return items;
}

function makeLongMessages() {
  const items = [];
  let seq = 0;
  const codeBlock = "```ts\n" + Array.from({ length: 40 }, (_, k) => `export function step_${k}(x: number) { return x * ${k + 1}; }`).join("\n") + "\n```";
  // 前 24 轮（48 条）
  for (let t = 0; t < 24; t++) {
    items.push({
      id: `long-u-${t}`,
      seq: seq++,
      author: "user",
      actor: "user",
      source: "akashic",
      timestamp: `2026-11-30T09:${String(t).padStart(2, "0")}:00Z`,
      session_id: SESSION_LONG,
      attachments: [],
      body: { kind: "input", parts: [{ kind: "text", value: `第 ${t + 1} 轮提问：请帮我分析第 ${t + 1} 个模块的性能。` }] },
    });
    items.push({
      id: `long-a-${t}`,
      seq: seq++,
      author: "assistant",
      actor: "model",
      source: "akashic",
      timestamp: `2026-11-30T09:${String(t).padStart(2, "0")}:30Z`,
      session_id: SESSION_LONG,
      attachments: [],
      body: {
        kind: "output",
        finish: "complete",
        parts: [{ kind: "text", value: `第 ${t + 1} 轮分析结论：\n\n${codeBlock}\n\n这里是一段详细的弱网性能排查说明，用于模拟真实大体积消息响应。` }],
      },
    });
  }
  // 最后一轮：用户提问 + 超长 agent 回复（超过 1600px，确保底部和用户提问顶部明显分离）
  items.push({
    id: "long-u-last",
    seq: seq++,
    author: "user",
    actor: "user",
    source: "akashic",
    timestamp: "2026-11-30T09:50:00Z",
    session_id: SESSION_LONG,
    attachments: [],
    body: { kind: "input", parts: [{ kind: "text", value: "最后一轮用户消息：切回这个会话时应该停在我这条消息顶部" }] },
  });
  const longReply = Array.from({ length: 36 }, (_, idx) =>
    `### 第 ${idx + 1} 段详细回复\n\n这是用来把回复拉长到超过两屏高度的正文段落，方便验证切回会话时视口是停在用户最后一条消息顶部，而不是掉到回复最底部。`,
  ).join("\n\n");
  items.push({
    id: "long-a-last",
    seq: seq++,
    author: "assistant",
    actor: "model",
    source: "akashic",
    timestamp: "2026-11-30T09:50:30Z",
    session_id: SESSION_LONG,
    attachments: [],
    body: { kind: "output", finish: "complete", parts: [{ kind: "text", value: longReply }] },
  });
  return items;
}

const liveMessages = makeLiveMessages();
const longMessages = makeLongMessages();
const bMessages = [
  {
    id: "b-u0",
    seq: 0,
    author: "user",
    actor: "user",
    source: "akashic",
    timestamp: "2026-11-30T10:05:00Z",
    session_id: SESSION_B,
    attachments: [],
    body: { kind: "input", parts: [{ kind: "text", value: "临时切过来的会话 B" }] },
  },
  {
    id: "b-a0",
    seq: 1,
    author: "assistant",
    actor: "model",
    source: "akashic",
    timestamp: "2026-11-30T10:05:05Z",
    session_id: SESSION_B,
    attachments: [],
    body: { kind: "output", finish: "complete", parts: [{ kind: "text", value: "好的，这是会话 B 的简短回复。" }] },
  },
];

// 构造 75 个归属 proj-alpha 的会话
const sessions = [
  {
    key: SESSION_LIVE,
    title: "运行中的工具流会话",
    first_message_content: "请排查弱网下工具调用跳变的问题",
    updated_at: "2026-11-30T10:01:00Z",
    message_count: liveMessages.length,
    head_seq: liveMessages.at(-1).seq,
    scope: { project: "proj-alpha" },
  },
  {
    key: SESSION_LONG,
    title: "长回复定位验证会话",
    first_message_content: "最后一轮用户消息",
    updated_at: "2026-11-30T10:00:30Z",
    message_count: longMessages.length,
    head_seq: longMessages.at(-1).seq,
    scope: { project: "proj-alpha" },
  },
  {
    key: SESSION_B,
    title: "临时切换会话 B",
    first_message_content: "临时切过来的会话 B",
    updated_at: "2026-11-30T10:00:00Z",
    message_count: bMessages.length,
    head_seq: bMessages.at(-1).seq,
    scope: { project: "proj-alpha" },
  },
  ...Array.from({ length: 72 }, (_, idx) => ({
    key: `akashic:proj-item-${idx}`,
    title: `项目会话 #${idx + 1}`,
    first_message_content: `项目会话 #${idx + 1}`,
    updated_at: `2026-11-29T${String(23 - (idx % 24)).padStart(2, "0")}:${String(59 - (idx % 60)).padStart(2, "0")}:00Z`,
    message_count: 2,
    head_seq: 1,
    scope: { project: "proj-alpha" },
  })),
  {
    key: "akashic:proj-beta-0",
    title: "项目 Beta 会话",
    first_message_content: "项目 Beta 会话",
    updated_at: "2026-11-28T10:00:00Z",
    message_count: 2,
    head_seq: 1,
    scope: { project: "proj-beta" },
  },
];

// 插件 UI 模块：提供一个最小 navigation.groups 分组插件，把 proj-alpha / proj-beta 渲染到侧栏
const groupPluginCode = `
export default {
  slots: {
    "navigation.groups": {
      // boundary-ok: 验收夹具自己扮演分组插件，宿主代码不认识这个名字
      dimension: "project",
      label: "项目",
      load: async () => [
        { id: "proj-alpha", label: "Alpha 大项目 (75)" },
        { id: "proj-beta", label: "Beta 项目" },
      ],
    },
  },
};
`;

let messagesHttpRequests = [];
const wsSockets = new Set();
let replyStatusDelayMs = 450;

const server = createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  const path = url.pathname;
  const sendJson = (data, { compress = false } = {}) => {
    const raw = Buffer.from(JSON.stringify(data), "utf8");
    const acceptGzip = (req.headers["accept-encoding"] ?? "").includes("gzip");
    if (compress && acceptGzip && raw.length >= 1024) {
      const body = gzipSync(raw, { level: 5 });
      res.writeHead(200, { "content-type": "application/json", "content-encoding": "gzip", vary: "Accept-Encoding" });
      res.end(body);
      return body.length;
    }
    res.writeHead(200, { "content-type": "application/json" });
    res.end(raw);
    return raw.length;
  };

  if (path === "/api/shell/state") return void sendJson({ status: "ready", configured: true, chatReady: true });
  if (path === "/api/chat/models") return void sendJson({ ...desktopModels(1), unavailableRuntimes: [] });
  if (path === "/api/chat/sessions") return void sendJson({ items: sessions, next_cursor: null }, { compress: !baseline });
  if (path === "/api/chat/navigation/pins") return void sendJson({ items: [], sessions: [] });
  if (path === "/api/runtime/host-bridge") return void sendJson({ state: "healthy", failures: 0 });
  if (path === "/api/chat/plugin-ui/catalog") {
    return void sendJson({
      catalog_revision: "1".repeat(64),
      items: [
        {
          id: "projects@fixture",
          revision: "rev-1",
          module_sha256: "a".repeat(64),
          stylesheet_sha256: null,
          slots: ["navigation.groups"],
          navigation: null,
        },
      ],
    });
  }
  if (path === "/api/chat/plugin-ui/asset") {
    res.writeHead(200, { "content-type": "text/javascript; charset=utf-8" });
    res.end(groupPluginCode);
    return;
  }
  if (path.startsWith("/api/chat/sessions/") && path.endsWith("/messages")) {
    const id = decodeURIComponent(path.slice("/api/chat/sessions/".length, -"/messages".length));
    let items = bMessages;
    if (id === SESSION_LIVE) items = liveMessages;
    else if (id === SESSION_LONG) items = longMessages;
    const payload = {
      version: 2,
      items,
      through_seq: items.at(-1).seq,
      has_more: false,
      before_seq: null,
      deleted: false,
    };
    const wireBytes = sendJson(payload, { compress: !baseline });
    messagesHttpRequests.push({ id, wireBytes, rawBytes: Buffer.byteLength(JSON.stringify(payload)), at: Date.now() });
    return;
  }

  const file = resolve(
    root,
    "dist",
    path === "/" || path === "/chat" ? "index.html" : path.replace(/^\/assets\//, "").replace(/^\//, ""),
  );
  if (!file.startsWith(resolve(root, "dist") + "/") || !existsSync(file)) {
    res.writeHead(404).end();
    return;
  }
  res.writeHead(200, {
    "content-type":
      ({ ".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2", ".svg": "image/svg+xml" })[
        extname(file)
      ] ?? "application/octet-stream",
  });
  res.end(readFileSync(file));
});

const wss = new WebSocketServer({ noServer: true });
server.on("upgrade", (req, socket, head) => {
  const pathname = new URL(req.url, "http://localhost").pathname;
  if (pathname !== "/ws") {
    socket.destroy();
    return;
  }
  wss.handleUpgrade(req, socket, head, (ws) => wss.emit("connection", ws, req));
});

wss.on("connection", (ws) => {
  wsSockets.add(ws);
  ws.send(
    JSON.stringify({
      type: "sessions.activity",
      version: 1,
      snapshot: true,
      available: true,
      active: [SESSION_LIVE],
      heads: Object.fromEntries(sessions.map((s) => [s.key, s.head_seq])),
      removed: [],
      read: {},
      read_available: false,
    }),
  );
  ws.on("message", (raw) => {
    const frame = JSON.parse(String(raw));
    if (frame.type === "session.follow") {
      const sid = frame.session_id;
      const head = sessions.find((s) => s.key === sid)?.head_seq ?? 0;
      ws.send(JSON.stringify({ type: "session.following", version: 2, request_id: frame.request_id, session_id: sid, through_seq: head }));
      setTimeout(() => {
        if (ws.readyState !== 1) return;
        const activeItems = sid === SESSION_LIVE
          ? [
              {
                session_id: SESSION_LIVE,
                handle: "live-handle-1",
                source: "akashic",
                head,
                active: true,
                admission_busy: false,
                pausing: false,
                restoring: false,
                preview: {
                  message_id: "live-draft-1",
                  text: "",
                  thinking: "正在整理最后一步分析…",
                },
              },
            ]
          : [];
        ws.send(
          JSON.stringify({
            type: "reply.status",
            version: 2,
            session_id: sid,
            snapshot_id: `snap-${Date.now()}`,
            available: true,
            items: activeItems,
          }),
        );
      }, replyStatusDelayMs);
    }
  });
  ws.on("close", () => wsSockets.delete(ws));
});

await new Promise((done) => server.listen(0, "127.0.0.1", done));
const baseUrl = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH ?? "/usr/bin/chromium",
  headless: true,
  args: ["--no-sandbox"],
});

const report = { mode: baseline ? "baseline" : "optimized", bench: {}, checks: {} };

try {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));

  // 先在正常网络加载首屏壳，确保项目分组就绪
  await page.goto(baseUrl, { waitUntil: "domcontentloaded" });
  await page.locator(".navigation-group__open").filter({ hasText: "Alpha 大项目" }).waitFor({ timeout: 15000 });

  // 展开 Alpha 大项目
  await page.locator(".navigation-group__open").filter({ hasText: "Alpha 大项目" }).click();
  await page.locator(".conversation-session, .group-session").filter({ hasText: "运行中的工具流会话" }).waitFor();

  // 开启 CDP 弱网模拟：350ms 延迟，400kbps 下行 (50KB/s)，200kbps 上行
  const cdp = await context.newCDPSession(page);
  const snap = async (filename) => {
    const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(resolve(root, filename), Buffer.from(data, "base64"));
  };
  await cdp.send("Network.enable");
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: 350,
    downloadThroughput: 50 * 1024,
    uploadThroughput: 25 * 1024,
  });

  // ==========================================================
  // Bench 1: 弱网首次打开 50 条大体积 agent 消息会话
  // ==========================================================
  messagesHttpRequests = [];
  const t1Start = performance.now();
  await page.locator(".conversation-session, .group-session").filter({ hasText: "长回复定位验证会话" }).click();
  await page.locator('[data-message-id="long-u-last"]').waitFor({ timeout: 20000 });
  const t1Ms = Math.round(performance.now() - t1Start);
  const longReq = messagesHttpRequests.find((r) => r.id === SESSION_LONG);
  report.bench.weakNetFirstLoadLongSession = {
    elapsedMs: t1Ms,
    wireBytes: longReq?.wireBytes ?? 0,
    rawBytes: longReq?.rawBytes ?? 0,
  };

  // ==========================================================
  // Bench 3: 切回会话停留在最后一条用户消息顶部（而非对话底部）
  // ==========================================================
  // 先切去会话 B，再切回长回复会话
  await page.locator(".conversation-session, .group-session").filter({ hasText: "临时切换会话 B" }).click();
  await page.locator('[data-message-id="b-a0"]').waitFor({ timeout: 15000 });
  await page.locator(".conversation-session, .group-session").filter({ hasText: "长回复定位验证会话" }).click();
  await page.locator('[data-message-id="long-u-last"]').waitFor({ timeout: 15000 });
  await page.waitForTimeout(400);
  const scrollPos = await page.evaluate(() => {
    const scroller = document.querySelector(".conversation-scroll");
    const userAnchor = document.querySelector('.web-message-anchor[data-message-id="long-u-last"]');
    const sRect = scroller.getBoundingClientRect();
    const uRect = userAnchor.getBoundingClientRect();
    const style = getComputedStyle(scroller);
    const padTop = parseFloat(style.paddingTop) || 0;
    return {
      scrollTop: Math.round(scroller.scrollTop),
      maxScroll: Math.round(scroller.scrollHeight - scroller.clientHeight),
      userTopInScroller: Math.round(uRect.top - sRect.top),
      padTop: Math.round(padTop),
      turnAnchored: scroller.dataset.turnAnchored ?? null,
    };
  });
  report.checks.switchBackScrollToLastUserMessage = scrollPos;
  await snap(`01-switch-back-user-top-${report.mode}.png`);

  // ==========================================================
  // Bench 2: 切回运行中的会话，监测工具调用是否先铺开再跳变成 3 个
  // ==========================================================
  await page.locator(".conversation-session, .group-session").filter({ hasText: "运行中的工具流会话" }).click();
  await page.locator(".reply-activity").waitFor({ timeout: 15000 });
  // 切去 B，等待 300ms
  await page.locator(".conversation-session, .group-session").filter({ hasText: "临时切换会话 B" }).click();
  await page.locator('[data-message-id="b-a0"]').waitFor({ timeout: 15000 });

  // 切回运行中的会话，同时在浏览器里逐帧采样可见 .tool-step 数量和 .tool-group 折叠行数量
  messagesHttpRequests = [];
  const t2Start = performance.now();
  const switchTracePromise = page.evaluate(async () => {
    const samples = [];
    const t0 = performance.now();
    for (let i = 0; i < 65; i++) {
      await new Promise((r) => requestAnimationFrame(r));
      const directSteps = [...document.querySelectorAll(".process-trace .tool-step")]
        .filter((el) => !el.closest(".tool-group-items")).length;
      const collapsedGroups = document.querySelectorAll(".process-trace .tool-group").length;
      const mode = document.querySelector(".composer-action-button")?.dataset.mode ?? "";
      samples.push({ t: Math.round(performance.now() - t0), directSteps, collapsedGroups, mode });
    }
    return samples;
  });
  await page.locator(".conversation-session, .group-session").filter({ hasText: "运行中的工具流会话" }).click();
  const switchSamples = await switchTracePromise;
  const t2Ms = Math.round(performance.now() - t2Start);
  const maxDirectSteps = Math.max(...switchSamples.map((s) => s.directSteps));
  const nonZeroSamples = switchSamples.filter((s) => s.directSteps > 0);
  const foldJumps = nonZeroSamples.reduce(
    (acc, cur, idx) => (idx > 0 && nonZeroSamples[idx - 1].directSteps > 4 && cur.directSteps <= 4 ? acc + 1 : acc),
    0,
  );
  const stopButtonFlashedIdle = nonZeroSamples.some((s) => s.mode === "send");
  report.checks.toolFoldSwitchBack = {
    maxDirectSteps,
    foldJumps,
    stopButtonFlashedIdle,
    extraHttpRequests: messagesHttpRequests.filter((r) => r.id === SESSION_LIVE).length,
    sampleCount: switchSamples.length,
    elapsedMs: t2Ms,
  };
  await snap(`02-live-tool-fold-${report.mode}.png`);

  // WS 弱网闪断重连期间的工具跳变检测
  const reconnectTracePromise = page.evaluate(async () => {
    const samples = [];
    for (let i = 0; i < 50; i++) {
      await new Promise((r) => requestAnimationFrame(r));
      samples.push({
        directSteps: [...document.querySelectorAll(".process-trace .tool-step")]
          .filter((el) => !el.closest(".tool-group-items")).length,
        hasDraft: Boolean(document.querySelector(".reply-activity")),
        mode: document.querySelector(".composer-action-button")?.dataset.mode ?? "",
      });
    }
    return samples;
  });
  for (const ws of wsSockets) ws.terminate();
  const reconnectSamples = await reconnectTracePromise;
  report.checks.wsDropNoJump = {
    maxDirectStepsDuringDrop: Math.max(...reconnectSamples.map((s) => s.directSteps)),
    draftDropped: reconnectSamples.some((s) => !s.hasDraft),
    stopButtonFlashedIdle: reconnectSamples.some((s) => s.mode === "send"),
  };

  // ==========================================================
  // Bench 4: 左侧项目栏展开 75 条会话 -> 滚到底 -> 吸顶标题点击直接收起
  // ==========================================================
  const moreBtn = page.locator(".group-session--more").first();
  if (await moreBtn.isVisible()) await moreBtn.click();
  await page.waitForTimeout(150);
  const navSticky = await page.evaluate(async () => {
    const nav = document.querySelector(".chat-sidebar__navigation");
    const group = document.querySelector('.navigation-group[data-group-key="project:proj-alpha"]');
    const row = group.querySelector(":scope > .navigation-group__row");
    nav.scrollTop = 1400;
    await new Promise((r) => requestAnimationFrame(r));
    await new Promise((r) => requestAnimationFrame(r));
    const navRect = nav.getBoundingClientRect();
    const rowRect = row.getBoundingClientRect();
    const groupRect = group.getBoundingClientRect();
    return {
      scrollTop: Math.round(nav.scrollTop),
      navTop: Math.round(navRect.top),
      rowTop: Math.round(rowRect.top),
      groupTop: Math.round(groupRect.top),
      rowVisibleInNav: rowRect.bottom > navRect.top && rowRect.top < navRect.bottom,
      stickyDelta: Math.round(rowRect.top - navRect.top),
    };
  });
  await snap(`03-sidebar-sticky-open-${report.mode}.png`);

  let collapseCheck = { skipped: true };
  if (navSticky.rowVisibleInNav) {
    await page.locator('.navigation-group[data-group-key="project:proj-alpha"] > .navigation-group__row .navigation-group__open').click();
    await page.waitForTimeout(250);
    collapseCheck = await page.evaluate(() => {
      const nav = document.querySelector(".chat-sidebar__navigation");
      const group = document.querySelector('.navigation-group[data-group-key="project:proj-alpha"]');
      const btn = group.querySelector(".navigation-group__open");
      const rowRect = group.querySelector(":scope > .navigation-group__row").getBoundingClientRect();
      const navRect = nav.getBoundingClientRect();
      return {
        expandedAfterClick: btn.getAttribute("aria-expanded"),
        rowTopAfterCollapse: Math.round(rowRect.top),
        navTop: Math.round(navRect.top),
        rowInViewAfterCollapse: rowRect.top >= navRect.top - 4 && rowRect.bottom <= navRect.bottom + 4,
      };
    });
    await snap(`04-sidebar-sticky-collapsed-${report.mode}.png`);
  }
  report.checks.sidebarStickyGroup = { ...navSticky, ...collapseCheck };
  report.pageErrors = errors;

  writeFileSync(resolve(root, `report-${report.mode}.json`), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));

  if (!baseline) {
    assert.deepEqual(errors, [], "页面报错: " + JSON.stringify(errors));
    assert.ok(report.checks.toolFoldSwitchBack.maxDirectSteps <= 4, "切回会话工具调用铺开超限: " + JSON.stringify(report.checks.toolFoldSwitchBack));
    assert.equal(report.checks.toolFoldSwitchBack.foldJumps, 0, "切回会话发生工具折叠跳变");
    assert.equal(report.checks.toolFoldSwitchBack.stopButtonFlashedIdle, false, "切回运行中会话时停止按钮闪成发送");
    assert.equal(report.checks.toolFoldSwitchBack.extraHttpRequests, 0, "命中缓存切回会话不应重复拉取整页 HTTP");
    assert.ok(report.checks.wsDropNoJump.maxDirectStepsDuringDrop <= 4, "WS 断线时工具调用铺开跳变");
    assert.equal(report.checks.wsDropNoJump.draftDropped, false, "WS 断线时实时草稿消失");
    assert.ok(
      report.checks.switchBackScrollToLastUserMessage.userTopInScroller >= 0
      && report.checks.switchBackScrollToLastUserMessage.userTopInScroller <= 120,
      "切回会话未停留在最后一条用户消息顶部: " + JSON.stringify(report.checks.switchBackScrollToLastUserMessage),
    );
    assert.equal(report.checks.sidebarStickyGroup.rowVisibleInNav, true, "项目展开滚动后标题行未吸顶可见");
    assert.ok(Math.abs(report.checks.sidebarStickyGroup.stickyDelta) <= 4, "项目吸顶偏移异常: " + JSON.stringify(report.checks.sidebarStickyGroup));
    assert.equal(report.checks.sidebarStickyGroup.expandedAfterClick, "false", "点击吸顶项目行未能收起");
    assert.equal(report.checks.sidebarStickyGroup.rowInViewAfterCollapse, true, "收起后项目行滚出视口");
  }
} finally {
  await browser.close();
  for (const ws of wsSockets) ws.terminate();
  await new Promise((done) => wss.close(done));
  await new Promise((done) => server.close(done));
}
