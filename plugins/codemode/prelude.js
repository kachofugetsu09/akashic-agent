// codemode 沙箱预置脚本：每次执行前注入一个全新的 QuickJS 上下文（WebAssembly 隔离，没有 process/require/fetch）。
// 宿主只暴露四个函数：__toolsMeta() 返回可用工具的 JSON；__call(name, argsJson) 发起一次嵌套工具调用（失败时返回 {__hostError}，在这里抛出）；__sleep(ms)；__done() 在脚本出结果时通知宿主收尾。
// 下面的行为与旧的 Node runner 一致：日志与返回值截断、tools 代理、collectArtifact 只认本次调用返回过的产物。
const __MAX_LOG_CHARS = 160_000;
const __MAX_RESULT_JSON_CHARS = 160_000;
const __logs = [];
let __logChars = 0;
const __seen = new Set();
const __collected = [];

const __format = (value) => {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
};

const __log = (prefix, args) => {
  if (__logChars >= __MAX_LOG_CHARS) return;
  const line = prefix + args.map(__format).join(" ");
  const remain = __MAX_LOG_CHARS - __logChars;
  if (line.length > remain) {
    __logs.push(line.slice(0, remain) + "... [logs truncated]");
    __logChars = __MAX_LOG_CHARS;
  } else {
    __logs.push(line);
    __logChars += line.length;
  }
};

globalThis.console = Object.freeze({
  log: (...args) => __log("", args),
  info: (...args) => __log("", args),
  warn: (...args) => __log("[warn] ", args),
  error: (...args) => __log("[error] ", args),
});

const __meta = JSON.parse(__toolsMeta());
const __target = Object.assign(Object.create(null), {
  list() {
    return __meta.map((tool) => ({ name: tool.name, owner: tool.owner, description: tool.description }));
  },
  describe(name) {
    return __meta.find((tool) => tool.name === name) || null;
  },
});

globalThis.tools = new Proxy(__target, {
  get(target, prop) {
    if (prop === "then" || typeof prop !== "string") return undefined;
    if (Object.hasOwn(target, prop)) return target[prop];
    return async (args = {}) => {
      const plain = args && typeof args === "object" && !Array.isArray(args) ? args : {};
      const result = JSON.parse(await __call(prop, JSON.stringify(plain)));
      if (result && typeof result.__hostError === "string") throw new Error(result.__hostError);
      for (const id of Array.isArray(result?.artifacts) ? result.artifacts : []) {
        if (typeof id === "string") __seen.add(id);
      }
      return result;
    };
  },
});

globalThis.sleep = (ms) => __sleep(Math.max(0, Math.min(Number(ms) || 0, 30_000)));

globalThis.collectArtifact = (id) => {
  const key = String(id || "");
  if (!__seen.has(key) || __collected.includes(key)) return false;
  __collected.push(key);
  return true;
};

const __wire = (value) => {
  if (value === undefined) return null;
  try {
    const serialized = JSON.stringify(value);
    if (serialized === undefined) return null;
    if (serialized.length <= __MAX_RESULT_JSON_CHARS) return JSON.parse(serialized);
    return serialized.slice(0, __MAX_RESULT_JSON_CHARS) + "... [result truncated]";
  } catch {
    return String(value).slice(0, __MAX_RESULT_JSON_CHARS);
  }
};

const __describeError = (error) => {
  if (!error) return "Unknown error";
  if (typeof error === "string") return error;
  // 非 Error 对象（例如 throw {message}）按旧 runner 的顺序取 message，免得只剩 [object Object]。
  const head = error instanceof Error || typeof error.message !== "string" ? String(error) : error.message;
  return error.stack ? `${head}\n${error.stack}` : head;
};

// 脚本结束时由包裹代码调用，返回给宿主的唯一一帧（JSON 字符串）。
globalThis.__finish = (ok, value) => {
  const frame = JSON.stringify({
    ok,
    result: ok ? __wire(value) : null,
    error: ok ? null : __describeError(value),
    logs: __logs,
    collectedArtifacts: __collected,
  });
  __done(frame);
  return frame;
};
