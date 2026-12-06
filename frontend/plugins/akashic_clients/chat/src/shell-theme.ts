// 同文档挂载时主题与 Material 组件由外壳拥有：聊天用外壳运行时里的同一份，不再自己初始化、同步或登记自定义元素。
export {
  currentTheme, cycleTheme, MaterialButton, setThemePreference, subscribeTheme, themeFamilies, themes, themeSelection,
  useTheme, useThemeFamilies, useThemeSelection,
} from "@akashic/web-ui-v1";
export type { ThemeMode } from "@akashic/web-ui-v1";
