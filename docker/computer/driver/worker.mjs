import { create as createDomain } from "node:domain";
import { AsyncLocalStorage } from "node:async_hooks";
import { parentPort, workerData, Worker } from "node:worker_threads";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { start as startRepl } from "node:repl";
import { readFile, writeFile, rm } from "node:fs/promises";
import { randomUUID } from "node:crypto";

let nextId = 1;
const pending = new Map();
let context;
const callScope = new AsyncLocalStorage();
let output = [];
function requireCall() {
  if (!context || callScope.getStore() !== context)
    throw new Error("Computer output is outside a live call");
}
const hooks = [],
  turnHooks = [];
function call(kind, method, params) {
  if (!context || callScope.getStore() !== context)
    return Promise.reject(
      new Error("Computer operation is outside a live call"),
    );
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    parentPort.postMessage({
      kind,
      id,
      callId: context.call_id,
      method,
      params,
    });
  });
}
const pipes = new Set();
class BrowserPipe extends EventEmitter {
  buffer = Buffer.alloc(0);
  constructor(browserId = workerData.browserId ?? "primary") {
    super();
    this.browserId = browserId;
    pipes.add(this);
  }
  send(message) {
    const data = Buffer.from(JSON.stringify(message)),
      header = Buffer.alloc(4);
    header.writeUInt32LE(data.length);
    this.emit("data", Buffer.concat([header, data]));
  }
  write(data) {
    this.buffer = Buffer.concat([this.buffer, data]);
    while (
      this.buffer.length >= 4 &&
      this.buffer.length >= 4 + this.buffer.readUInt32LE(0)
    ) {
      const size = this.buffer.readUInt32LE(0);
      const message = JSON.parse(this.buffer.subarray(4, size + 4));
      this.buffer = this.buffer.subarray(size + 4);
      call("browser", message.method, {
        browserId: this.browserId,
        params: message.params ?? {},
      }).then(
        (result) => {
          if (message.id != null)
            this.send({ jsonrpc: "2.0", id: message.id, result });
        },
        (error) => {
          if (message.id != null)
            this.send({
              jsonrpc: "2.0",
              id: message.id,
              error: { code: -32000, message: error.message },
            });
        },
      );
    }
    return true;
  }
  end() {
    pipes.delete(this);
    this.emit("close");
  }
}
const configPath = (path) => {
  if (typeof path !== "string" || path.includes("..") || path.startsWith("/"))
    throw new Error("Invalid driver config key");
  return `${workerData.directory}/config-${Buffer.from(path).toString("hex")}.json`;
};
const nodeRepl = {
  cwd: workerData.directory,
  tmpDir: workerData.directory,
  env: Object.freeze({
    BROWSER_USE_DISABLE_AMBIENT_NETWORK: "1",
    BROWSER_USE_DISABLE_ROLLOUT_TRACKING: "1",
    BROWSER_USE_SECURITY_MODE: "akashic-container",
    BROWSER_USE_AVAILABLE_BACKENDS: "cdp",
    CDP_BROWSER_BACKEND_PIPE_PATH: workerData.pipePath,
    BROWSER_AUTH_EVAL_EXACT_CDP_BACKEND_SOCKET: "true",
  }),
  get requestMeta() {
    return {
      "x-codex-turn-metadata": context && {
        session_id: context.session_id,
        turn_id: context.turn_id,
      },
    };
  },
  config: {
    async read() {
      return { config: {} };
    },
    async readRequirements() {
      return null;
    },
    async readToml(path) {
      try {
        return JSON.parse(await readFile(configPath(path), "utf8"));
      } catch (error) {
        if (error.code === "ENOENT") return {};
        throw error;
      }
    },
    async writeToml(path, value) {
      await writeFile(configPath(path), JSON.stringify(value), { mode: 0o600 });
    },
  },
  nativePipe: {
    async createConnection(path) {
      if (path !== workerData.pipePath)
        throw new Error("Unknown browser backend pipe");
      return new BrowserPipe();
    },
  },
  async createElicitation(params) {
    throw new Error(
      `This operation requires an approval provider unavailable in the container: ${params.message}`,
    );
  },
  addAfterSubmittedCodeHook(hook) {
    hooks.push(hook);
  },
  addTurnEndedHandler(hook) {
    turnHooks.push(hook);
    return () => {
      turnHooks.splice(turnHooks.indexOf(hook), 1);
    };
  },
  setResponseMeta(value) {
    requireCall();
    parentPort.postMessage({ kind: "metadata", value });
  },
  emitContentItem(value) {
    requireCall();
    output.push(value);
  },
  write(value) {
    requireCall();
    output.push({
      type: "text",
      text: typeof value === "string" ? value : JSON.stringify(value),
    });
  },
  async emitImage(value) {
    requireCall();
    const bytes = value?.bytes ?? value;
    if (!(bytes instanceof Uint8Array))
      throw new TypeError("emitImage expects image bytes");
    output.push({
      type: "image",
      data: Buffer.from(bytes).toString("base64"),
      mimeType:
        value.mimeType ?? (bytes[0] === 0x89 ? "image/png" : "image/jpeg"),
    });
  },
  async fetch() {
    throw new Error(
      "Driver ambient network access is disabled; use browser page APIs",
    );
  },
};
const browserScope = new AsyncLocalStorage();
Object.defineProperty(globalThis, "nodeRepl", {
  configurable: true,
  get: () => browserScope.getStore() ?? nodeRepl,
});
const { handleRpc } =
  await import("./reference/browser/scripts/browser-service.mjs");
nodeRepl.rpc = (service, request) => {
  if (service !== "browser") throw new Error(`Unknown service: ${service}`);
  return handleRpc(request);
};
const { setupBrowserRuntime } =
  await import("./reference/browser/scripts/browser-client.mjs");

const services = new Map();
const closedBrowsers = new Map();

/** 每个匿名 service 属于可终止的 worker，关闭后连同模块缓存一起释放。 */
async function createBrowser() {
  // 1. 创建空 Context，service 的模块缓存由独立 worker 持有。
  const turn = context.turn_id;
  const browserId = await call("browser", "createBrowser", {});
  const pipePath = `${workerData.pipePath}-${browserId}`;
  let closed = false;
  let failure;
  const replies = new Map();
  let sequence = 0;
  await writeFile(pipePath, "", { mode: 0o600 });
  const worker = new Worker(new URL(import.meta.url), {
    workerData: { ...workerData, pipePath, browserId, service: true },
  });
  const request = (rpc) => {
    requireCall();
    if (closed) return Promise.reject(new Error("Anonymous browser is closed"));
    if (failure) return Promise.reject(failure);
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      replies.set(id, { resolve, reject });
      worker.postMessage({ kind: "service", id, rpc, context });
    });
  };
  const hook = { run: () => context.turn_id === turn ? request({ method: "afterCode" }) : undefined };
  const turnHook = { run: (metadata) => metadata.turn_id === turn ? request({ method: "endTurn", params: metadata }) : undefined };
  const dispose = async () => {
    if (closed) return;
    closed = true;
    services.delete(browserId);
    hooks.splice(hooks.indexOf(hook), 1);
    turnHooks.splice(turnHooks.indexOf(turnHook), 1);
    await worker.terminate();
    await rm(pipePath);
  };
  // 2. RPC 只转发属于当前调用的 backend 请求；退出会拒绝所有等待者。
  worker.on("message", (message) => {
    if (message.kind === "serviceResult") {
      const reply = replies.get(message.id);
      replies.delete(message.id);
      if (!reply) return;
      if (message.error) reply.reject(new Error(message.error));
      else { output.push(...message.content); reply.resolve(message.result); }
    } else if (message.kind === "browser") {
      const work = message.callId !== context?.call_id
        ? Promise.reject(new Error("Anonymous operation is outside a live call"))
        : callScope.run(context, () => call("browser", message.method, message.params));
      work.then(
        (result) => worker.postMessage({ kind: "reply", id: message.id, result }),
        (error) => worker.postMessage({ kind: "reply", id: message.id, error: error.message }),
      );
    }
  });
  const fail = (error) => {
    failure = error;
    for (const reply of replies.values()) reply.reject(error);
    replies.clear();
  };
  worker.on("error", fail);
  worker.on("exit", (code) => fail(new Error(`Anonymous service exited: ${code}`)));
  hooks.push(hook);
  turnHooks.push(turnHook);
  services.set(browserId, { worker, turn, dispose });
  // 3. 用户获得原参考 Browser API；关闭和 Turn 结束都终止 service。
  try {
    const host = Object.create(nodeRepl);
    host.rpc = (name, rpc) => {
      if (name !== "browser") throw new Error(`Unknown service: ${name}`);
      return request(rpc);
    };
    return await browserScope.run(host, async () => {
      const client = await setupBrowserRuntime({ environment: "training" });
      const browser = await client.browsers.get("cdp");
      browser.close = async () => {
        if (closed) return;
        await call("browser", "closeBrowser", { browserId, params: {} });
        await dispose();
      };
      const exposed = new Proxy(browser, { get(target, key) {
        if (key === "browserId") return browserId;
        const value = Reflect.get(target, key, target);
        return typeof value === "function" ? value.bind(target) : value;
      } });
      services.get(browserId).browser = exposed;
      return exposed;
    });
  } catch (error) {
    await dispose();
    await call("browser", "closeBrowser", { browserId, params: {} });
    throw error;
  }
}

let initialized = false;
const terminal = new PassThrough();
terminal.on("data", (data) => {
  if (context && callScope.getStore() === context && data.toString().trim())
    nodeRepl.write(data.toString());
});
let evaluation;
const evaluationDomain = createDomain();
evaluationDomain.on("error", (error) => {
  if (evaluation && callScope.getStore() === context) evaluation.reject(error);
});
const repl = startRepl({
  domain: evaluationDomain,
  input: new PassThrough(),
  output: terminal,
  terminal: false,
  prompt: "",
  ignoreUndefined: true,
  useGlobal: false,
});
// Reference service 使用私有 host；用户 REPL 只获得公开的输出与临时目录接口。
Object.defineProperty(repl.context, "nodeRepl", {
  value: Object.freeze({
    write: nodeRepl.write,
    emitImage: nodeRepl.emitImage,
    cwd: nodeRepl.cwd,
    tmpDir: nodeRepl.tmpDir,
  }),
});
const evaluate = (code) =>
  new Promise((resolve, reject) => {
    evaluation = { reject };
    repl.eval(code + "\n", repl.context, "computer.js", (error, value) =>
      error ? reject(error) : resolve(value),
    );
  }).finally(() => {
    evaluation = undefined;
  });
let serviceQueue = Promise.resolve();
if (workerData.service) parentPort.once("close", () => process.exit(0));
parentPort.on("message", (message) => {
  if (message.kind === "service") {
    serviceQueue = serviceQueue.then(() => runService(message));
    return;
  }
  if (message.kind === "reply") {
    const item = pending.get(message.id);
    if (!item) return;
    pending.delete(message.id);
    if (message.error) item.reject(new Error(message.error));
    else item.resolve(message.result);
  } else if (message.kind === "event") {
    services.get(message.browserId)?.worker.postMessage(message);
    for (const pipe of pipes)
      if (pipe.browserId === (message.browserId ?? "primary"))
        callScope.run(context, () =>
          pipe.send({
            jsonrpc: "2.0",
            method: "onCDPEvent",
            params: message.event,
          }),
        );
  } else if (message.kind === "browserClosed") {
    closedBrowsers.set(message.browserId, message.reason === "idle" ? "was released after idle timeout" : "was closed");
    if (closedBrowsers.size > 64) closedBrowsers.delete(closedBrowsers.keys().next().value);
    const service = services.get(message.browserId);
    if (service) void service.dispose().catch(error => { throw error; });
  } else if (message.kind === "run") {
    callScope
      .run(message.context, () => run(message))
      .then(
        (content) => parentPort.postMessage({ kind: "result", content }),
        async (error) => {
          const text = error.stack ?? String(error);
          parentPort.postMessage({
            kind: "result",
            content: output,
            error: text + await scriptHint(text).catch(() => ""),
            scriptError: error.scriptError === true,
          });
        },
      );
  }
});
let apiOwners;
// 线上失败多是按 Playwright 习惯调错对象或沿用旧绑定；错误本身不说该用哪个 API，补一句可执行的纠正。
async function scriptHint(text) {
  // 1. 成员名到声明它的 API 类型，来自随驱动发布的 API 清单。
  apiOwners ??= JSON.parse(await readFile(new URL("./api-matrix.json", import.meta.url), "utf8"))
    .members.reduce((owners, { api }) => {
      const [type, member] = api.split(".");
      owners.set(member, [...(owners.get(member) ?? []), type]);
      return owners;
    }, new Map());
  // 2. 按错误形态给出唯一提示。
  const missing = /([\w$]+) is not a function/.exec(text)?.[1];
  if (missing === "fetch")
    return "\nHint: the REPL has no fetch; run it in the page with tab.playwright.evaluate(() => fetch(...)).";
  if (missing) {
    const owners = apiOwners.get(missing);
    return owners
      ? `\nHint: ${missing} is declared on ${owners.join(", ")}; tab.goto/url/screenshot/close are on Tab, waitForLoadState/locator/getByRole on tab.playwright. Check which object you called it on.`
      : `\nHint: ${missing} is not in the documented API; read browser.documentation() for the available methods.`;
  }
  if (/Cannot read properties of (undefined|null)/.test(text))
    return "\nHint: a value from an earlier call or lookup is missing; re-read browser.tabs.list() and check it before use.";
  const declared = /Identifier '([\w$]+)' has already been declared/.exec(text)?.[1];
  if (declared)
    return `\nHint: top-level const/let persist across calls; use var ${declared}, a new name, or reset: true.`;
  return "";
}
async function run(message) {
  context = message.context;
  output = [];
  try {
    if (!initialized) {
      const agent = await setupBrowserRuntime({ environment: "training" });
      const docs = JSON.parse(
        await readFile(
          new URL("./reference/browser/docs/documents.json", import.meta.url),
          "utf8",
        ),
      );
      for (const doc of docs)
        if (doc.requiredFor?.length) await agent.documentation.get(doc.name);
      const getBrowser = agent.browsers.get.bind(agent.browsers);
      const listBrowsers = agent.browsers.list.bind(agent.browsers);
      const browsers = Object.create(agent.browsers);
      browsers.get = async (id) => {
        const service = services.get(id);
        if (service) {
          requireCall();
          if (service.turn !== context.turn_id) throw new Error("Anonymous browser belongs to another Turn");
          return service.browser;
        }
        if (/^[0-9a-f]{8}-[0-9a-f-]{27}$/.test(id))
          throw new Error(`Anonymous browser ${closedBrowsers.get(id) ?? "is closed or unknown"}; list browsers before creating a replacement`);
        return getBrowser(id);
      };
      browsers.list = async () => [...await listBrowsers(), ...[...services].map(([id]) =>
        ({ id, name: `Anonymous ${id.slice(0, 4)}`, type: "cdp" }))];
      browsers.create = createBrowser;
      // 参考 SDK 缓存方法包装，扩展放在外层，不覆盖已缓存的方法。
      repl.context.agent = new Proxy(agent, { get(target, key) {
        return key === "browsers" ? browsers : Reflect.get(target, key, target);
      } });
      repl.context.browser = await getBrowser("cdp");
      await repl.context.browser.documentation();
      initialized = true;
    }
    if (message.endTurn) {
      for (const hook of turnHooks)
        await hook.run({
          session_id: context.session_id,
          turn_id: context.turn_id,
        });
      for (const service of [...services.values()])
        if (service.turn === context.turn_id) await service.dispose();
    } else {
      let scriptError;
      try {
        // 赋值也有求值结果；只发布显式输出，避免把截图数组当文本回显。
        await evaluate(message.code);
      } catch (error) { scriptError = error; }
      // 脚本失败也运行参考客户端的结算 hook；hook 失败不能保留绑定。
      for (const hook of hooks) await hook.run();
      if (scriptError) { scriptError.scriptError = true; throw scriptError; }
    }
    return output;
  } finally {
    context = undefined;
  }
}
/** 顺序处理 service RPC，输出与 backend 调用始终绑定发起它的 Computer call。 */
async function runService(message) {
  context = message.context;
  output = [];
  await callScope.run(context, async () => {
    try {
      let result;
      if (message.rpc.method === "afterCode") {
        for (const hook of hooks) await hook.run();
      } else if (message.rpc.method === "endTurn") {
        for (const hook of turnHooks) await hook.run(message.rpc.params);
      } else result = await handleRpc(message.rpc);
      parentPort.postMessage({ kind: "serviceResult", id: message.id, result, content: output });
    } catch (error) {
      parentPort.postMessage({ kind: "serviceResult", id: message.id, error: error.message });
    } finally { context = undefined; }
  });
}

parentPort.postMessage({ kind: "ready" });
