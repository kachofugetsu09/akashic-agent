import { useSyncExternalStore } from "react";
import catalogJson from "./theme-catalog.json";
import { isDarkThemePreferenceFallback, migrateThemePreference } from "./theme-preference";

export type ThemeStatus = "stable" | "experimental";
export type ThemeColorScheme = "light" | "dark";

/** 明暗偏好：固定亮、固定暗，或随系统外观切换。 */
export type ThemeMode = ThemeColorScheme | "system";

export interface ThemeDefinition {
  id: string;
  label: string;
  family: string;
  status: ThemeStatus;
  colorScheme: ThemeColorScheme;
  material: Record<MaterialColorRole, string>;
  domain: Record<DomainColorRole, string>;
  chart: Record<ChartColorRole, string>;
}

/** 外部插件提交的单面主题定义；domain 与 chart 可省略或按角色覆写，其余沿用同明暗默认色。 */
export interface ThemeDefinitionInput {
  readonly id: string;
  readonly label: string;
  readonly family: string;
  readonly status?: ThemeStatus;
  readonly colorScheme: ThemeColorScheme;
  readonly material: Readonly<Record<string, string>>;
  readonly domain?: Readonly<Record<string, string>>;
  readonly chart?: Readonly<Record<string, string>>;
}

/** 一套配色：同一组色相关系下的一个亮色主题和一个暗色主题。 */
export interface ThemeFamily {
  id: string;
  label: string;
  light: ThemeDefinition;
  dark: ThemeDefinition;
}

/** 供外部插件登记的一套完整配色（亮暗成对）。 */
export interface ThemeFamilyRegistration {
  readonly id: string;
  readonly label: string;
  readonly light: ThemeDefinitionInput;
  readonly dark: ThemeDefinitionInput;
}

export interface ThemeSelection {
  requestedThemeId: string;
  effectiveThemeId: string;
  family: string;
  mode: ThemeMode;
  unavailable: boolean;
}

const MATERIAL_COLOR_ROLES = [
  "primary", "onPrimary", "primaryContainer", "onPrimaryContainer",
  "secondary", "onSecondary", "secondaryContainer", "onSecondaryContainer",
  "tertiary", "onTertiary", "tertiaryContainer", "onTertiaryContainer",
  "error", "onError", "errorContainer", "onErrorContainer",
  "background", "onBackground", "surface", "onSurface", "surfaceVariant", "onSurfaceVariant",
  "outline", "outlineVariant", "shadow", "scrim", "inverseSurface", "inverseOnSurface",
  "inversePrimary", "surfaceDim", "surfaceBright", "surfaceContainerLowest",
  "surfaceContainerLow", "surfaceContainer", "surfaceContainerHigh",
  "surfaceContainerHighest", "surfaceTint",
] as const;

const DOMAIN_COLOR_ROLES = [
  "success", "onSuccess", "successContainer", "onSuccessContainer",
  "warning", "onWarning", "warningContainer", "onWarningContainer",
  "trace", "onTrace", "traceContainer", "onTraceContainer",
  "info", "onInfo", "infoContainer", "onInfoContainer",
] as const;

const CHART_COLOR_ROLES = ["1", "2", "3", "4", "5", "6"] as const;
export type ChartColorRole = (typeof CHART_COLOR_ROLES)[number];

export type MaterialColorRole = (typeof MATERIAL_COLOR_ROLES)[number];
export type DomainColorRole = (typeof DOMAIN_COLOR_ROLES)[number];

type LegacyColorSource = ["material", MaterialColorRole] | ["domain", DomainColorRole];

const LEGACY_COLOR_ALIASES = {
  bgCanvas: ["material", "background"],
  bgSurface: ["material", "surfaceContainerLowest"],
  bgSurfaceLow: ["material", "surfaceContainerLow"],
  bgSurfaceHigh: ["material", "surfaceContainerHigh"],
  textPrimary: ["material", "onSurface"],
  textSecondary: ["material", "onSurfaceVariant"],
  textMuted: ["material", "outline"],
  borderDefault: ["material", "outlineVariant"],
  borderStrong: ["material", "outline"],
  actionPrimary: ["material", "primary"],
  onActionPrimary: ["material", "onPrimary"],
  actionHover: ["material", "primary"],
  actionSoft: ["material", "primaryContainer"],
  actionContainer: ["material", "primaryContainer"],
  onActionContainer: ["material", "onPrimaryContainer"],
  statusError: ["material", "error"],
  statusErrorContainer: ["material", "errorContainer"],
  statusWarning: ["domain", "warning"],
  statusSuccess: ["domain", "success"],
  statusTrace: ["domain", "trace"],
  statusTraceText: ["domain", "trace"],
  statusTraceContainer: ["domain", "traceContainer"],
  shadow: ["material", "shadow"],
  imageOutline: ["material", "outlineVariant"],
} as const satisfies Record<string, LegacyColorSource>;

const THEME_COOKIE = "akashic_theme";
const THEME_SPLASH_KEY = "akashic_theme_splash";
const THEME_ID_PATTERN = /^[a-z0-9][a-z0-9-]{0,63}$/;
const HEX_COLOR_PATTERN = /^#[0-9a-f]{6}(?:[0-9a-f]{2})?$/i;
const THEME_EVENT = "akashic-theme-change";
const THEME_CHANNEL_NAME = "akashic.theme-sync";
// 跟随系统的偏好写成 system-<配色>，与主题 id 共用 cookie 和同步频道。
const SYSTEM_PREFIX = "system-";

interface SplashPairEntry {
  id: string;
  background: string;
  ink: string;
}

interface CachedSplash {
  requested: string;
  id: string;
  colorScheme: ThemeColorScheme;
  background?: string;
  ink?: string;
  pair?: {
    light: SplashPairEntry;
    dark: SplashPairEntry;
  };
}

function freezeTheme(theme: ThemeDefinition): ThemeDefinition {
  return Object.freeze({
    ...theme,
    material: Object.freeze({ ...theme.material }),
    domain: Object.freeze({ ...theme.domain }),
    chart: Object.freeze({ ...theme.chart }),
  });
}

function freezeFamily(family: ThemeFamily): ThemeFamily {
  return Object.freeze({
    id: family.id,
    label: family.label,
    light: freezeTheme(family.light),
    dark: freezeTheme(family.dark),
  });
}

/** Validate the bundled catalog once and expose immutable theme definitions. */
function validateCatalog(value: unknown): { defaultThemeId: string; themes: ThemeDefinition[]; families: ThemeFamily[] } {
  // 1. 校验目录结构与主题身份
  if (!value || typeof value !== "object") throw new Error("Theme catalog 不是对象");
  const catalog = value as { version?: unknown; defaultThemeId?: unknown; themes?: unknown; families?: unknown };
  if (catalog.version !== 3 || typeof catalog.defaultThemeId !== "string" || !Array.isArray(catalog.themes)) {
    throw new Error("Theme catalog 结构无效");
  }
  const themes = catalog.themes.map((raw, index) => {
    if (!raw || typeof raw !== "object") throw new Error(`Theme catalog themes[${index}] 不是对象`);
    const theme = raw as Record<string, unknown>;
    if (typeof theme.id !== "string" || !THEME_ID_PATTERN.test(theme.id)) {
      throw new Error(`Theme catalog themes[${index}].id 无效`);
    }
    if (typeof theme.label !== "string" || !theme.label.trim()) {
      throw new Error(`Theme catalog themes[${index}].label 无效`);
    }
    if (typeof theme.family !== "string" || !THEME_ID_PATTERN.test(theme.family)) {
      throw new Error(`Theme catalog themes[${index}].family 无效`);
    }
    if (theme.status !== "stable" && theme.status !== "experimental") {
      throw new Error(`Theme catalog themes[${index}].status 无效`);
    }
    if (theme.colorScheme !== "light" && theme.colorScheme !== "dark") {
      throw new Error(`Theme catalog themes[${index}].colorScheme 无效`);
    }

    // 2. 校验所有公开颜色角色完整且可解析
    const material = validateColorGroup(theme, "material", MATERIAL_COLOR_ROLES);
    const domain = validateColorGroup(theme, "domain", DOMAIN_COLOR_ROLES);
    return {
      id: theme.id,
      label: theme.label,
      family: theme.family,
      status: theme.status,
      colorScheme: theme.colorScheme,
      material,
      domain,
      chart: validateColorGroup(theme, "chart", CHART_COLOR_ROLES),
    } as ThemeDefinition;
  });

  // 3. 建立目录级不变量
  if (new Set(themes.map((theme) => theme.id)).size !== themes.length) {
    throw new Error("Theme catalog 存在重复 theme id");
  }
  if (!themes.some((theme) => theme.id === catalog.defaultThemeId)) {
    throw new Error("Theme catalog 默认主题不存在");
  }
  return { defaultThemeId: catalog.defaultThemeId, themes, families: validateFamilies(catalog.families, themes) };
}

/** 每套配色恰好有一个亮色和一个暗色主题，选择器才能只按「配色 × 明暗」两个维度切换。 */
function validateFamilies(value: unknown, themes: ThemeDefinition[]): ThemeFamily[] {
  if (!Array.isArray(value)) throw new Error("Theme catalog families 无效");
  const families = value.map((raw, index) => {
    const family = (raw ?? {}) as { id?: unknown; label?: unknown };
    if (typeof family.id !== "string" || !THEME_ID_PATTERN.test(family.id)
      || typeof family.label !== "string" || !family.label.trim()) {
      throw new Error(`Theme catalog families[${index}] 无效`);
    }
    const members = themes.filter((theme) => theme.family === family.id);
    const light = members.find((theme) => theme.colorScheme === "light");
    const dark = members.find((theme) => theme.colorScheme === "dark");
    if (members.length !== 2 || !light || !dark) {
      throw new Error(`Theme catalog 配色 ${family.id} 需要恰好一个亮色和一个暗色主题`);
    }
    return { id: family.id, label: family.label, light, dark };
  });
  if (new Set(families.map((family) => family.id)).size !== families.length
    || themes.some((theme) => !families.some((family) => family.id === theme.family))) {
    throw new Error("Theme catalog 配色重复或主题引用了不存在的配色");
  }
  return families;
}

function validateColorGroup<Role extends string>(
  theme: Record<string, unknown>,
  groupName: "material" | "domain" | "chart",
  roles: readonly Role[],
): Record<Role, string> {
  const rawGroup = theme[groupName];
  if (!rawGroup || typeof rawGroup !== "object") {
    throw new Error(`Theme catalog ${String(theme.id)}.${groupName} 无效`);
  }
  const group = rawGroup as Record<string, unknown>;
  for (const role of roles) {
    if (typeof group[role] !== "string" || !HEX_COLOR_PATTERN.test(group[role])) {
      throw new Error(`Theme catalog ${String(theme.id)}.${groupName}.${role} 无效`);
    }
  }
  return Object.fromEntries(roles.map((role) => [role, group[role]])) as Record<Role, string>;
}

function validateOptionalColorGroup<Role extends string>(
  theme: Record<string, unknown>,
  groupName: "domain" | "chart",
  roles: readonly Role[],
  fallback: Record<Role, string>,
): Record<Role, string> {
  const rawGroup = theme[groupName];
  if (rawGroup === undefined) return { ...fallback };
  if (!rawGroup || typeof rawGroup !== "object" || Array.isArray(rawGroup)) {
    throw new Error(`主题 ${String(theme.id)}.${groupName} 无效`);
  }
  const roleSet = new Set<string>(roles);
  const group = rawGroup as Record<string, unknown>;
  for (const key of Object.keys(group)) {
    if (!roleSet.has(key)) {
      throw new Error(`主题 ${String(theme.id)}.${groupName}.${key} 不是公开颜色角色`);
    }
  }
  const merged = { ...fallback };
  for (const role of roles) {
    if (!(role in group)) continue;
    const value = group[role];
    if (typeof value !== "string" || !HEX_COLOR_PATTERN.test(value)) {
      throw new Error(`主题 ${String(theme.id)}.${groupName}.${role} 不是十六进制颜色`);
    }
    merged[role] = value;
  }
  return merged;
}

const BUILTIN_CATALOG = (() => {
  const validated = validateCatalog(catalogJson);
  const families = Object.freeze(validated.families.map(freezeFamily));
  const themes = Object.freeze(families.flatMap((family) => [family.light, family.dark]));
  return { defaultThemeId: validated.defaultThemeId, themes, families };
})();
const BUILTIN_THEME_BY_ID = new Map(BUILTIN_CATALOG.themes.map((theme) => [theme.id, theme]));
const BUILTIN_FAMILY_BY_ID = new Map(BUILTIN_CATALOG.families.map((family) => [family.id, family]));
const DEFAULT_THEME = BUILTIN_THEME_BY_ID.get(BUILTIN_CATALOG.defaultThemeId)!;
const DEFAULT_FAMILY = BUILTIN_FAMILY_BY_ID.get(DEFAULT_THEME.family)!;
const DEFAULT_BY_SCHEME: Record<ThemeColorScheme, ThemeDefinition> = {
  light: DEFAULT_FAMILY.light,
  dark: DEFAULT_FAMILY.dark,
};

let activeThemes: readonly ThemeDefinition[] = BUILTIN_CATALOG.themes;
let activeFamilies: readonly ThemeFamily[] = BUILTIN_CATALOG.families;
let themeById = new Map(BUILTIN_THEME_BY_ID);
let familyById = new Map(BUILTIN_FAMILY_BY_ID);
let externalCatalogSettled = false;

let selection: ThemeSelection = {
  requestedThemeId: DEFAULT_THEME.id,
  effectiveThemeId: DEFAULT_THEME.id,
  family: DEFAULT_THEME.family,
  mode: DEFAULT_THEME.colorScheme,
  unavailable: false,
};

function validateExternalTheme(
  raw: unknown,
  familyId: string,
  expectedScheme: ThemeColorScheme,
): ThemeDefinition {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error(`主题配色 ${familyId}.${expectedScheme} 不是对象`);
  }
  const theme = raw as Record<string, unknown>;
  if (typeof theme.id !== "string" || !THEME_ID_PATTERN.test(theme.id)) {
    throw new Error(`主题配色 ${familyId}.${expectedScheme}.id 无效`);
  }
  if (theme.id.startsWith(SYSTEM_PREFIX)) {
    throw new Error(`外部主题 id 不能使用保留前缀 ${SYSTEM_PREFIX}: ${theme.id}`);
  }
  if (migrateThemePreference(theme.id) !== theme.id) {
    throw new Error(`外部主题不能占用退役别名: ${theme.id}`);
  }
  if (BUILTIN_THEME_BY_ID.has(theme.id)) {
    throw new Error(`外部主题不能覆盖内置主题 id: ${theme.id}`);
  }
  if (typeof theme.label !== "string" || !theme.label.trim()) {
    throw new Error(`主题 ${theme.id}.label 无效`);
  }
  if (theme.family !== familyId) {
    throw new Error(`主题 ${theme.id}.family 必须与所属配色一致: ${familyId}`);
  }
  if (theme.colorScheme !== expectedScheme) {
    throw new Error(`主题 ${theme.id}.colorScheme 必须为 ${expectedScheme}`);
  }
  const status = theme.status ?? "stable";
  if (status !== "stable" && status !== "experimental") {
    throw new Error(`主题 ${theme.id}.status 无效`);
  }
  const material = validateColorGroup(theme, "material", MATERIAL_COLOR_ROLES);
  const defaults = DEFAULT_BY_SCHEME[expectedScheme];
  const domain = validateOptionalColorGroup(theme, "domain", DOMAIN_COLOR_ROLES, defaults.domain);
  const chart = validateOptionalColorGroup(theme, "chart", CHART_COLOR_ROLES, defaults.chart);
  return freezeTheme({
    id: theme.id,
    label: theme.label.trim(),
    family: familyId,
    status,
    colorScheme: expectedScheme,
    material,
    domain,
    chart,
  });
}

/** 校验并规范化外部插件注册的亮暗成对配色。 */
export function validateThemeFamilyRegistration(raw: unknown): ThemeFamily {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("主题配色定义必须是对象");
  }
  const family = raw as Record<string, unknown>;
  if (typeof family.id !== "string" || !THEME_ID_PATTERN.test(family.id) || !THEME_ID_PATTERN.test(SYSTEM_PREFIX + family.id)) {
    throw new Error("主题配色 id 无效或超出跟随系统偏好长度上限");
  }
  if (family.id.startsWith(SYSTEM_PREFIX)) {
    throw new Error(`外部配色 id 不能使用保留前缀 ${SYSTEM_PREFIX}: ${family.id}`);
  }
  if (migrateThemePreference(SYSTEM_PREFIX + family.id) !== SYSTEM_PREFIX + family.id) {
    throw new Error(`外部配色不能占用退役别名: ${family.id}`);
  }
  if (BUILTIN_FAMILY_BY_ID.has(family.id)) {
    throw new Error(`外部配色不能覆盖内置配色: ${family.id}`);
  }
  if (typeof family.label !== "string" || !family.label.trim()) {
    throw new Error(`主题配色 ${family.id}.label 无效`);
  }
  const light = validateExternalTheme(family.light, family.id, "light");
  const dark = validateExternalTheme(family.dark, family.id, "dark");
  if (light.id === dark.id) {
    throw new Error(`主题配色 ${family.id} 的亮暗主题 id 不能相同: ${light.id}`);
  }
  return freezeFamily({ id: family.id, label: family.label.trim(), light, dark });
}

function cssName(role: string): string {
  return role.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`);
}

function rgbChannels(value: string): string {
  return `${Number.parseInt(value.slice(1, 3), 16)} ${Number.parseInt(value.slice(3, 5), 16)} ${Number.parseInt(value.slice(5, 7), 16)}`;
}

/** 浏览器与离线预检使用同一份主题变量。 */
export function themeCss(): string {
  return activeThemes.map((theme) => {
    const declarations = MATERIAL_COLOR_ROLES.flatMap((role) => colorDeclarations("md-sys-color", role, theme.material[role]));
    declarations.push(...CHART_COLOR_ROLES.map((role) => `--ak-chart-${role}:${theme.chart[role]}`));
    declarations.push(...DOMAIN_COLOR_ROLES.flatMap((role) => colorDeclarations("ak-sys-color", role, theme.domain[role])));
    for (const [legacyRole, [group, role]] of Object.entries(LEGACY_COLOR_ALIASES)) {
      const value = group === "material"
        ? theme.material[role as MaterialColorRole]
        : theme.domain[role as DomainColorRole];
      declarations.push(...colorDeclarations("ak-color", legacyRole, value));
    }
    declarations.push(`--ak-ink-image-filter:${theme.colorScheme === "dark" ? "brightness(0) invert(1)" : "brightness(0)"}`);
    declarations.push(`color-scheme:${theme.colorScheme}`);
    return `:root[data-theme="${theme.id}"]{${declarations.join(";")}}`;
  }).join("\n");
}

function colorDeclarations(namespace: string, role: string, value: string): string[] {
  const name = cssName(role);
  return [`--${namespace}-${name}:${value}`, `--${namespace}-${name}-rgb:${rgbChannels(value)}`];
}

function installThemeCss(): void {
  const existing = document.getElementById("akashic-theme-catalog");
  if (existing instanceof HTMLStyleElement) {
    existing.textContent = themeCss();
    return;
  }
  const style = document.createElement("style");
  style.id = "akashic-theme-catalog";
  style.textContent = themeCss();
  document.head.prepend(style);
}

function isSplashPairEntry(value: unknown): value is SplashPairEntry {
  if (!value || typeof value !== "object") return false;
  const entry = value as Record<string, unknown>;
  return typeof entry.id === "string" && THEME_ID_PATTERN.test(entry.id)
    && typeof entry.background === "string" && HEX_COLOR_PATTERN.test(entry.background)
    && typeof entry.ink === "string" && HEX_COLOR_PATTERN.test(entry.ink);
}

function readSplashCache(): CachedSplash | null {
  try {
    const raw = window.localStorage.getItem(THEME_SPLASH_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    if (typeof parsed.requested !== "string" || !THEME_ID_PATTERN.test(parsed.requested)) return null;
    if (typeof parsed.id !== "string" || !THEME_ID_PATTERN.test(parsed.id)) return null;
    if (parsed.colorScheme !== "light" && parsed.colorScheme !== "dark") return null;
    const hasColors = typeof parsed.background === "string" && HEX_COLOR_PATTERN.test(parsed.background)
      && typeof parsed.ink === "string" && HEX_COLOR_PATTERN.test(parsed.ink);
    const pairRaw = parsed.pair as Record<string, unknown> | undefined;
    const pair = pairRaw && isSplashPairEntry(pairRaw.light) && isSplashPairEntry(pairRaw.dark)
      ? { light: pairRaw.light, dark: pairRaw.dark }
      : undefined;
    return {
      requested: parsed.requested,
      id: parsed.id,
      colorScheme: parsed.colorScheme,
      ...(hasColors ? { background: parsed.background as string, ink: parsed.ink as string } : {}),
      ...(pair ? { pair } : {}),
    };
  } catch {
    return null;
  }
}

function syncSplashCache(next: ThemeSelection, theme: ThemeDefinition, settled: boolean): void {
  try {
    if (next.unavailable) {
      if (!settled) return;
      // 外置固定暗色主题卸载后清除陈旧自定义双色，但保留极性记录，避免后续聚焦/刷新跳回亮色。
      const cached = readSplashCache();
      if (!next.requestedThemeId.startsWith(SYSTEM_PREFIX)
        && ((cached && cached.requested === next.requestedThemeId && cached.colorScheme === "dark")
          || theme.colorScheme === "dark")) {
        const polarityOnly: CachedSplash = {
          requested: next.requestedThemeId,
          id: DEFAULT_BY_SCHEME.dark.id,
          colorScheme: "dark",
        };
        window.localStorage.setItem(THEME_SPLASH_KEY, JSON.stringify(polarityOnly));
      } else {
        window.localStorage.removeItem(THEME_SPLASH_KEY);
      }
      return;
    }
    if (BUILTIN_FAMILY_BY_ID.has(next.family)) {
      window.localStorage.removeItem(THEME_SPLASH_KEY);
      return;
    }
    const family = familyById.get(next.family);
    const payload: CachedSplash = {
      requested: next.requestedThemeId,
      id: theme.id,
      colorScheme: theme.colorScheme,
      background: theme.material.background,
      ink: theme.material.onSurfaceVariant,
      ...(next.mode === "system" && family
        ? {
          pair: {
            light: {
              id: family.light.id,
              background: family.light.material.background,
              ink: family.light.material.onSurfaceVariant,
            },
            dark: {
              id: family.dark.id,
              background: family.dark.material.background,
              ink: family.dark.material.onSurfaceVariant,
            },
          },
        }
        : {}),
    };
    window.localStorage.setItem(THEME_SPLASH_KEY, JSON.stringify(payload));
  } catch {
    // 隐私模式或禁用存储时静默跳过，不影响运行时切主题。
  }
}

function readCookieTheme(): string | null {
  const entry = document.cookie.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${THEME_COOKIE}=`));
  if (!entry) return null;
  const value = decodeURIComponent(entry.slice(THEME_COOKIE.length + 1));
  if (!THEME_ID_PATTERN.test(value)) {
    console.warn("[theme] 丢弃格式无效的主题偏好");
    return null;
  }
  return value;
}

function systemPrefersDark(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function resolveSelection(requestedThemeId: string): ThemeSelection {
  const normalized = migrateThemePreference(requestedThemeId);
  // 1. 跟随系统：按当前系统外观取该配色的亮或暗主题；外置配色未就绪时保留系统明暗极性。
  if (normalized.startsWith(SYSTEM_PREFIX)) {
    const followed = familyById.get(normalized.slice(SYSTEM_PREFIX.length));
    if (followed) {
      const theme = systemPrefersDark() ? followed.dark : followed.light;
      return { requestedThemeId, effectiveThemeId: theme.id, family: followed.id, mode: "system", unavailable: false };
    }
    const fallback = systemPrefersDark() ? DEFAULT_BY_SCHEME.dark : DEFAULT_BY_SCHEME.light;
    return { requestedThemeId, effectiveThemeId: fallback.id, family: fallback.family, mode: "system", unavailable: true };
  }
  // 2. 固定主题；已退役的身份沿用当前纸感，外置主题未就绪时参考首屏缓存保住暗色极性，避免冷启动白屏闪烁。
  const exact = themeById.get(normalized);
  if (exact) {
    return {
      requestedThemeId,
      effectiveThemeId: exact.id,
      family: exact.family,
      mode: exact.colorScheme,
      unavailable: false,
    };
  }
  const cached = readSplashCache();
  const preferDark = (cached && cached.requested === normalized && cached.colorScheme === "dark")
    || isDarkThemePreferenceFallback(normalized);
  const fallback = preferDark ? DEFAULT_BY_SCHEME.dark : DEFAULT_THEME;
  return {
    requestedThemeId,
    effectiveThemeId: fallback.id,
    family: fallback.family,
    mode: fallback.colorScheme,
    unavailable: true,
  };
}

function applySelection(
  next: ThemeSelection,
  options: { settled?: boolean; preserveSplash?: boolean } = {},
): void {
  selection = next;
  const theme = themeById.get(next.effectiveThemeId);
  if (!theme) throw new Error(`Theme catalog 缺少有效主题: ${next.effectiveThemeId}`);
  const settled = Boolean(options.settled);
  document.documentElement.dataset.theme = theme.id;
  // markstream/shiki 与 tailwind darkMode:["class"] 都按根元素 .dark 判暗色；
  // 与 data-theme 同步切换，否则暗色下代码块与 dark: 工具类永远落在亮色分支。
  document.documentElement.classList.toggle("dark", theme.colorScheme === "dark");
  document.documentElement.style.colorScheme = theme.colorScheme;
  if (!next.unavailable || settled) {
    document.documentElement.style.removeProperty("--ak-splash-bg");
    document.documentElement.style.removeProperty("--ak-splash-ink");
    document.documentElement.style.removeProperty("--ak-color-bg-canvas");
  } else {
    const splashBg = document.documentElement.style.getPropertyValue("--ak-splash-bg").trim();
    if (splashBg && HEX_COLOR_PATTERN.test(splashBg)) {
      document.documentElement.style.setProperty("--ak-color-bg-canvas", splashBg);
    }
  }
  document.querySelector('meta[name="color-scheme"]')?.setAttribute("content", theme.colorScheme);
  if (!options.preserveSplash) {
    syncSplashCache(next, theme, settled);
  }
  window.dispatchEvent(new CustomEvent(THEME_EVENT));
}

/** 用户主动切换主题时整页淡交；reduced-motion 或不支持 View Transitions 时瞬时切换。 */
function applySelectionWithCrossfade(
  next: ThemeSelection,
  options: { settled?: boolean; preserveSplash?: boolean } = {},
): void {
  const startViewTransition = (document as Document & {
    startViewTransition?: (update: () => void) => { ready: Promise<void> };
  }).startViewTransition;
  if (!startViewTransition || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    applySelection(next, options);
    return;
  }
  // View Transition callbacks are deferred. Keep repeated clicks based on the
  // latest choice, and do not let a superseded callback restore an older theme.
  selection = next;
  const transition = startViewTransition.call(document, () => {
    if (selection === next) applySelection(next, options);
  });
  // Starting another transition or hiding the document can skip the animation.
  void transition.ready.catch(() => {});
}

let themeChannel: BroadcastChannel | null = null;

/** 外层 Shell 与 /chat iframe 是同源不同文档，主题在任一文档切换时经 BroadcastChannel
    即时同步，不再等 focus 重读 cookie。接收方以权威 cookie 为准，避免并发切换互相覆写；
    偏好相同直接忽略，不会成环。 */
function joinThemeChannel(): BroadcastChannel | null {
  if (typeof BroadcastChannel === "undefined") return null;
  if (themeChannel) return themeChannel;
  themeChannel = new BroadcastChannel(THEME_CHANNEL_NAME);
  themeChannel.addEventListener("message", (event) => {
    if (typeof event.data !== "string" || !THEME_ID_PATTERN.test(event.data)) return;
    const authoritative = readCookieTheme() ?? event.data;
    if (authoritative === selection.requestedThemeId) return;
    applySelection(resolveSelection(authoritative), { settled: externalCatalogSettled });
  });
  return themeChannel;
}

let systemWatched = false;

/** 跟随系统时，系统外观一变就换到同一配色的另一面；每个文档各自监听，不广播。 */
function watchSystemScheme(): void {
  if (systemWatched || typeof window.matchMedia !== "function") return;
  systemWatched = true;
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (selection.mode === "system") {
      applySelectionWithCrossfade(resolveSelection(selection.requestedThemeId), { settled: externalCatalogSettled });
    }
  });
}

export function initializeTheme(): ThemeSelection {
  installThemeCss();
  joinThemeChannel();
  watchSystemScheme();
  applySelection(resolveSelection(readCookieTheme() ?? BUILTIN_CATALOG.defaultThemeId), { settled: externalCatalogSettled });
  return selection;
}

/** 原子替换当前生效的外部插件配色集合，由 Web Host 在目录提交或关闭时调用。 */
export function setExternalThemeFamilies(
  families: readonly ThemeFamily[],
  options: { settled?: boolean; preserveSplash?: boolean } = {},
): void {
  const nextFamilyById = new Map(BUILTIN_FAMILY_BY_ID);
  const nextThemeById = new Map(BUILTIN_THEME_BY_ID);
  const normalizedFamilies = families.map(freezeFamily);
  for (const family of normalizedFamilies) {
    if (nextFamilyById.has(family.id)) {
      throw new Error(`外部配色重复: ${family.id}`);
    }
    if (nextThemeById.has(family.light.id) || nextThemeById.has(family.dark.id)) {
      throw new Error(`外部主题 id 重复: ${family.id}`);
    }
    nextFamilyById.set(family.id, family);
    nextThemeById.set(family.light.id, family.light);
    nextThemeById.set(family.dark.id, family.dark);
  }
  activeFamilies = Object.freeze([...BUILTIN_CATALOG.families, ...normalizedFamilies]);
  activeThemes = Object.freeze([
    ...BUILTIN_CATALOG.themes,
    ...normalizedFamilies.flatMap((family) => [family.light, family.dark]),
  ]);
  familyById = nextFamilyById;
  themeById = nextThemeById;
  if (options.settled) externalCatalogSettled = true;
  const settled = options.settled ?? externalCatalogSettled;
  if (typeof document !== "undefined") {
    installThemeCss();
    applySelection(resolveSelection(selection.requestedThemeId), {
      settled,
      preserveSplash: Boolean(options.preserveSplash),
    });
  }
}

export function setTheme(requestedThemeId: string, persist = true): ThemeSelection {
  if (!THEME_ID_PATTERN.test(requestedThemeId)) throw new Error(`Theme id 无效: ${requestedThemeId}`);
  const next = resolveSelection(requestedThemeId);
  const theme = themeById.get(next.effectiveThemeId);
  if (persist) {
    document.cookie = `${THEME_COOKIE}=${encodeURIComponent(requestedThemeId)}; Path=/; Max-Age=31536000; SameSite=Lax`;
    // 随 cookie 同步提交首屏缓存，避免 View Transition 回调尚未执行时立即刷新丢失缓存。
    if (theme) syncSplashCache(next, theme, true);
  }
  applySelectionWithCrossfade(next, { settled: true, preserveSplash: persist });
  joinThemeChannel()?.postMessage(requestedThemeId);
  return next;
}

/** 按「配色 × 明暗」选择；跟随系统存成 system-<配色>。 */
export function setThemePreference(familyId: string, mode: ThemeMode): ThemeSelection {
  const family = familyById.get(familyId);
  if (!family) throw new Error(`配色不存在: ${familyId}`);
  return setTheme(mode === "system" ? SYSTEM_PREFIX + family.id : family[mode].id);
}

/** 在当前配色里切换亮与暗。 */
export function cycleTheme(): ThemeSelection {
  return setThemePreference(selection.family, currentTheme().colorScheme === "dark" ? "light" : "dark");
}

export function currentTheme(): ThemeDefinition {
  const theme = themeById.get(selection.effectiveThemeId);
  if (!theme) throw new Error(`Theme catalog 缺少有效主题: ${selection.effectiveThemeId}`);
  return theme;
}

export function themes(): readonly ThemeDefinition[] {
  return activeThemes;
}

export function themeFamilies(): readonly ThemeFamily[] {
  return activeFamilies;
}

export function themeSelection(): ThemeSelection {
  return selection;
}

export function useThemeSelection(): ThemeSelection {
  return useSyncExternalStore(subscribeTheme, themeSelection, themeSelection);
}

export function useThemeFamilies(): readonly ThemeFamily[] {
  return useSyncExternalStore(subscribeTheme, themeFamilies, themeFamilies);
}

export function subscribeTheme(listener: () => void): () => void {
  window.addEventListener(THEME_EVENT, listener);
  return () => window.removeEventListener(THEME_EVENT, listener);
}

export function useTheme(): ThemeDefinition {
  return useSyncExternalStore(subscribeTheme, currentTheme, currentTheme);
}

export function startCrossPortThemeSync(): () => void {
  const refresh = () => applySelection(
    resolveSelection(readCookieTheme() ?? BUILTIN_CATALOG.defaultThemeId),
    { settled: externalCatalogSettled },
  );
  window.addEventListener("focus", refresh);
  return () => window.removeEventListener("focus", refresh);
}
