// 优先用 tsgo（TypeScript 7 native preview）执行主项目与插件子项目类型检查，未安装时回退 tsc。
import { existsSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));

function discoverSubprojects(baseDir, subDirName) {
  if (!existsSync(baseDir)) return [];
  const found = [];
  for (const entry of readdirSync(baseDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const container = subDirName ? join(baseDir, entry.name, subDirName) : join(baseDir, entry.name);
    if (!existsSync(container)) continue;
    for (const child of readdirSync(container, { withFileTypes: true })) {
      if (!child.isDirectory() || child.name === "node_modules" || child.name.startsWith(".")) continue;
      const tsconfig = join(container, child.name, "tsconfig.json");
      if (existsSync(tsconfig)) found.push(tsconfig);
    }
  }
  return found;
}

function findTsgo() {
  if (process.env.TSGO_BIN && existsSync(process.env.TSGO_BIN)) return process.env.TSGO_BIN;
  const probe = spawnSync("which", ["tsgo"], { encoding: "utf8" });
  if (probe.status === 0) return probe.stdout.trim();
  return null;
}

function writeTsgoConfig(tsconfigPath) {
  const raw = JSON.parse(readFileSync(tsconfigPath, "utf8"));
  const co = { ...(raw.compilerOptions ?? {}) };
  if ("baseUrl" in co) delete co.baseUrl;
  if (co.paths && typeof co.paths === "object") {
    co.paths = Object.fromEntries(
      Object.entries(co.paths).map(([key, targets]) => [
        key,
        Array.isArray(targets)
          ? targets.map((t) => (t.startsWith("./") || t.startsWith("../") ? t : `./${t}`))
          : targets,
      ]),
    );
  }
  co.noUncheckedSideEffectImports = false;
  const outPath = join(dirname(tsconfigPath), ".tsconfig.tsgo.tmp.json");
  writeFileSync(outPath, JSON.stringify({ ...raw, compilerOptions: co }, null, 2));
  return outPath;
}

const tsgo = findTsgo();
const projects = [
  join(root, "tsconfig.json"),
  ...discoverSubprojects(join(root, "plugins"), "web"),
  ...discoverSubprojects(join(root, "frontend/plugins"), ""),
];

const tempFiles = [];
let exitCode = 0;
try {
  const bin = tsgo ?? resolve(root, "node_modules/.bin/tsc");
  for (const project of projects) {
    const targetConfig = tsgo ? writeTsgoConfig(project) : project;
    if (tsgo) tempFiles.push(targetConfig);
    const result = spawnSync(bin, ["--noEmit", "-p", targetConfig], { cwd: root, stdio: "inherit" });
    if (result.status !== 0) {
      exitCode = result.status ?? 1;
      break;
    }
  }
} finally {
  for (const tmp of tempFiles) rmSync(tmp, { force: true });
}
if (exitCode !== 0) process.exit(exitCode);
