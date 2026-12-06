/** 把已退役的主题偏好映射到当前配色，保留亮暗与跟随系统模式。 */
export function migrateThemePreference(id: string): string {
  switch (id) {
    case "warm-paper":
    case "tuned-light":
      return "light";
    case "tuned-dark":
      return "dark";
    case "system-tuned":
      return "system-paper";
    default:
      return id;
  }
}

/** 固定主题未就绪或已卸载时，依据标准 `-dark` 命名约定保留暗色回落极性。 */
export function isDarkThemePreferenceFallback(id: string): boolean {
  return id === "dark" || id.endsWith("-dark");
}
