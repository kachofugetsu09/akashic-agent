/** 真实 Chromium 验收聊天 Agent 输出的纸感底 + Obsidian 1.15.1 排版骨架与几何约束。 */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, extname, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { WebSocketServer } from 'ws';
import { chromium } from 'playwright-core';
import { desktopModels } from '../../../../../scripts/webui-performance/fixtures.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../../../../..');
const root = mkdtempSync(resolve(tmpdir(), 'akashic-obsidian-typography-'));
const evidenceDir = process.env.EVIDENCE_DIR || root;
mkdirSync(evidenceDir, { recursive: true });
console.info('证据目录:', evidenceDir);

const build = spawnSync(process.execPath, [
  resolve(repo, 'node_modules/vite/bin/vite.js'),
  'build',
  '--config',
  'frontend/plugins/akashic_clients/chat/vite.harness.config.ts',
  '--outDir',
  `${root}/dist`,
], { cwd: repo, encoding: 'utf8' });
writeFileSync(`${root}/build.log`, build.stdout + build.stderr);
assert.equal(build.status, 0, `前端构建失败：${root}/build.log`);

const session = 'akashic:typography-verify';
const replyMarkdown = `# COMP3039J 排版实测样本

本段用于验证 **Inter Variable 加粗（600）**、中英混排以及行内代码 \`07-Agile Roles\` 是否在不撑开 24px 行盒的情况下保持清晰对比度。

## 二级标题：Q6 多选与概念清单

> Which are impediments a Scrum master should help remove or escalate?
> 以下哪些属于 Scrum Master 应协助移除或上报的阻碍（Impediments）？

- a) Use hardware limitations（硬件使用限制）
- b) Missing supporting software/licenses（缺失支撑软件或授权许可）
- c) Management interference (e.g., scope changes mid-sprint)（管理层干预）
- d) Bureaucratic delays（官僚流程延迟）

**答案：\`a, b, c, d\`**

- **Use Case**：追求一次性写全、代替后续沟通，开发阶段不再追问客户。
- **User Story**：故意只写一两句，定位成后续继续跟客户聊的入场券。

---

### 三级标题：Q16 标准背诵模板

| Item（项目） | 考场默写英文（对齐课件原话） | 中文意思 & 记法 |
| :--- | :--- | :--- |
| **Purpose** | Clusters of teams discuss areas of **overlap** and **dependencies**. | 讨论工作重叠区域与依赖关系。 |
| **When held** | **Each day after the Daily Scrum.** | 每天在 Daily Scrum 之后举行。 |
| **Participants** | **A designated person from each Scrum team.** | 每个团队派一名指定代表参加。 |

#### 四级标题：代码与公式混排

\`\`\`ts
export function checkRhythm(width: number, lineHeight: number) {
  return width === 700 && lineHeight === 24;
}
\`\`\`
`;

const inputMsg = {
  id: 'typo-input-1',
  seq: 0,
  author: 'user',
  actor: 'user',
  source: 'akashic',
  timestamp: '2026-11-29T02:55:00Z',
  session_id: session,
  attachments: [],
  body: { kind: 'input', parts: [{ kind: 'text', value: '用 COMP3039J 的问答、表格和代码验证一下新的排版。' }] },
};

const outputMsg = {
  id: 'typo-output-1',
  seq: 1,
  author: 'assistant',
  actor: 'model',
  source: 'akashic',
  timestamp: '2026-11-29T02:55:05Z',
  session_id: session,
  attachments: [],
  metadata: {},
  body: { kind: 'output', finish: 'complete', parts: [{ kind: 'text', value: replyMarkdown }] },
};

const mime = {
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.html': 'text/html',
  '.woff2': 'font/woff2',
  '.svg': 'image/svg+xml',
};

const server = createServer((req, res) => {
  const path = new URL(req.url, 'http://localhost').pathname;
  const json = (data) => {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify(data));
  };
  if (path === '/api/shell/state') return json({ status: 'ready', configured: true, chatReady: true });
  if (path === '/api/chat/models') return json({ ...desktopModels(1), unavailableRuntimes: [] });
  if (path === '/api/chat/projects') return json({ items: [] });
  if (path === '/api/chat/navigation/pins') return json({ pins: [], sessions: [] });
  if (path === '/api/chat/sessions') {
    return json({
      items: [{
        key: session,
        title: 'COMP3039J 排版验收',
        first_message_content: inputMsg.body.parts[0].value,
        updated_at: outputMsg.timestamp,
        message_count: 2,
      }],
      next_cursor: null,
    });
  }
  if (path === `/api/chat/sessions/${encodeURIComponent(session)}/messages`) {
    return json({ version: 2, items: [inputMsg, outputMsg], through_seq: 1, has_more: false, before_seq: null });
  }
  if (path === '/api/chat/plugin-ui/catalog') return json({ catalog_revision: '0'.repeat(64), items: [] });
  if (path === '/api/runtime/host-bridge') return json({ state: 'healthy', failures: 0 });
  const file = resolve(`${root}/dist`, path === '/' || path === '/chat' ? 'index.html' : path.replace(/^\/assets\//, '').replace(/^\//, ''));
  if (!file.startsWith(`${root}/dist/`) || !existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': mime[extname(file)] ?? 'application/octet-stream' });
  res.end(readFileSync(file));
});

const wss = new WebSocketServer({ server, path: '/ws' });
wss.on('connection', () => {});

await new Promise((done) => server.listen(0, '127.0.0.1', done));
const baseUrl = `http://127.0.0.1:${server.address().port}/?session=${encodeURIComponent(session)}`;

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH ?? '/usr/bin/chromium',
  headless: true,
  args: ['--no-sandbox'],
});

try {
  // 1. Desktop 1440x900 Light ("纸感")
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));

  await page.goto(baseUrl);
  const sessionRow = page.locator('.conversation-session').first();
  if (await sessionRow.isVisible({ timeout: 5000 }).catch(() => false)) {
    await sessionRow.click();
  }
  await page.locator('.agent-content h1').waitFor({ timeout: 15000 });
  await page.locator('.agent-content .code-block-header').waitFor({ timeout: 15000 });
  await page.evaluate(() => document.fonts.ready);

  const metrics = await page.evaluate(() => {
    const content = document.querySelector('.agent-content');
    const p = content.querySelector('p');
    const h1 = content.querySelector('h1');
    const h2 = content.querySelector('h2');
    const h3 = content.querySelector('h3');
    const h4 = content.querySelector('h4');
    const strong = p.querySelector('strong');
    const code = p.querySelector(':not(pre) > code');
    const bq = content.querySelector('blockquote');
    const li = content.querySelector('ul > li');
    const table = content.querySelector('table');
    const th = content.querySelector('th');
    const td = content.querySelector('td');
    const hr = content.querySelector('hr');

    const cs = (el) => getComputedStyle(el);
    const rect = (el) => el.getBoundingClientRect();

    return {
      interLoaded: document.fonts.check('16px "Inter"'),
      contentWidth: Math.round(rect(content).width),
      bodyFontSize: cs(p).fontSize,
      bodyLineHeight: cs(p).lineHeight,
      bodyColor: cs(p).color,
      h1: { fs: cs(h1).fontSize, fw: cs(h1).fontWeight, ls: cs(h1).letterSpacing, color: cs(h1).color },
      h2: { fs: cs(h2).fontSize, fw: cs(h2).fontWeight, ls: cs(h2).letterSpacing, color: cs(h2).color },
      h3: { fs: cs(h3).fontSize, fw: cs(h3).fontWeight, ls: cs(h3).letterSpacing, color: cs(h3).color },
      h4: { fs: cs(h4).fontSize, fw: cs(h4).fontWeight, ls: cs(h4).letterSpacing, color: cs(h4).color },
      pToH2Gap: Math.round(rect(h2).top - rect(p).bottom),
      h2ToBqGap: Math.round(rect(bq).top - rect(h2).bottom),
      strongWeight: cs(strong).fontWeight,
      inlineCodeSize: cs(code).fontSize,
      bqColor: cs(bq).color,
      bqFontStyle: cs(bq).fontStyle,
      bqPaddingLeft: cs(bq).paddingLeft,
      bqBorderLeftWidth: cs(bq).borderLeftWidth,
      liPaddingTop: cs(li).paddingTop,
      liMarginLeft: cs(li).marginLeft,
      conceptsCount: content.querySelectorAll('.reading-concepts').length,
      topicCount: content.querySelectorAll('.reading-topic, .reading-emphasis').length,
      tableLineHeight: cs(table).lineHeight,
      thSize: cs(th).fontSize,
      thWeight: cs(th).fontWeight,
      tdBorderTopWidth: cs(td).borderTopWidth,
      hrMarginTop: cs(hr).marginTop,
      hrBorderTopWidth: cs(hr).borderTopWidth,
      overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    };
  });

  writeFileSync(`${evidenceDir}/metrics.json`, JSON.stringify(metrics, null, 2));
  assert.equal(errors.length, 0, `页面 JS 错误: ${JSON.stringify(errors)}`);
  assert.equal(metrics.interLoaded, true, `Inter 字体未加载: ${JSON.stringify(metrics)}`);
  assert.equal(metrics.contentWidth, 700, `正文版心宽度应为 700px，实际: ${metrics.contentWidth}`);
  assert.equal(metrics.bodyFontSize, '16px', `正文字号实际: ${metrics.bodyFontSize}`);
  assert.equal(metrics.bodyLineHeight, '24px', `正文行高实际: ${metrics.bodyLineHeight}`);
  assert.equal(metrics.h3.color, metrics.bodyColor, `H3 不应染色，实际: ${metrics.h3.color} vs ${metrics.bodyColor}`);
  assert.equal(metrics.h1.fw, '700', `H1 字重实际: ${metrics.h1.fw}`);
  assert.equal(metrics.h2.fw, '680', `H2 字重实际: ${metrics.h2.fw}`);
  assert.equal(metrics.h3.fw, '660', `H3 字重实际: ${metrics.h3.fw}`);
  assert.equal(metrics.h4.fw, '640', `H4 字重实际: ${metrics.h4.fw}`);
  assert.equal(metrics.pToH2Gap, 40, `p→h2 间距应为 40px，实际: ${metrics.pToH2Gap}`);
  assert.equal(metrics.h2ToBqGap, 16, `h2→blockquote 间距应为 16px，实际: ${metrics.h2ToBqGap}`);
  assert.equal(metrics.strongWeight, '600', `加粗字重实际: ${metrics.strongWeight}`);
  assert.equal(metrics.inlineCodeSize, '14px', `行内代码字号实际: ${metrics.inlineCodeSize}`);
  assert.equal(metrics.bqColor, metrics.bodyColor, `引用块应保持正文全对比度，实际: ${metrics.bqColor}`);
  assert.equal(metrics.bqFontStyle, 'normal', `引用块不应斜体，实际: ${metrics.bqFontStyle}`);
  assert.equal(metrics.bqPaddingLeft, '24px', `引用块左内边距应为 24px，实际: ${metrics.bqPaddingLeft}`);
  assert.equal(metrics.bqBorderLeftWidth, '2px', `引用块左边框应为 2px，实际: ${metrics.bqBorderLeftWidth}`);
  assert.equal(metrics.conceptsCount, 0, `不应存在 .reading-concepts 卡片，实际: ${metrics.conceptsCount}`);
  assert.equal(metrics.topicCount, 0, `不应存在 .reading-topic/.reading-emphasis，实际: ${metrics.topicCount}`);
  assert.equal(metrics.thSize, '16px', `表头字号实际: ${metrics.thSize}`);
  assert.equal(metrics.thWeight, '600', `表头字重实际: ${metrics.thWeight}`);
  assert.equal(metrics.tdBorderTopWidth, '1px', `表格单元格边框实际: ${metrics.tdBorderTopWidth}`);
  assert.equal(metrics.hrMarginTop, '32px', `HR 上边距实际: ${metrics.hrMarginTop}`);
  assert.equal(metrics.hrBorderTopWidth, '2px', `HR 线宽实际: ${metrics.hrBorderTopWidth}`);
  assert.equal(metrics.overflowX, 0, `桌面端横向溢出: ${metrics.overflowX}`);

  await page.locator('.user-bubble').scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${evidenceDir}/desktop-light.png`, animations: 'disabled' });

  // Scroll down to capture table + code block in desktop light
  await page.locator('.agent-content .code-block-container').scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${evidenceDir}/desktop-light-table-code.png`, animations: 'disabled' });

  // 2. Desktop Dark ("墨纸")
  await page.evaluate(() => {
    document.cookie = 'akashic_theme=dark; path=/';
  });
  await page.reload();
  if (await page.locator('.conversation-session').first().isVisible({ timeout: 5000 }).catch(() => false)) {
    await page.locator('.conversation-session').first().click();
  }
  await page.locator('.agent-content h1').waitFor({ timeout: 15000 });
  await page.locator('.agent-content .code-block-header').waitFor({ timeout: 15000 });
  await page.evaluate(() => document.fonts.ready);
  await page.locator('.user-bubble').scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${evidenceDir}/desktop-dark.png`, animations: 'disabled' });

  // 3. Mobile 390x844 Light
  await page.setViewportSize({ width: 390, height: 844 });
  await page.evaluate(() => {
    document.cookie = 'akashic_theme=light; path=/';
  });
  await page.reload();
  await page.locator('.agent-content h1').waitFor({ timeout: 15000 });
  await page.locator('.agent-content .code-block-header').waitFor({ timeout: 15000 });
  await page.evaluate(() => document.fonts.ready);
  const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  assert.equal(mobileOverflow, 0, `移动端横向溢出: ${mobileOverflow}`);
  await page.screenshot({ path: `${evidenceDir}/mobile-light.png`, animations: 'disabled' });

  console.info('PASS: obsidian typography verification', JSON.stringify(metrics));
} finally {
  await browser.close();
  wss.close();
  server.close();
}
