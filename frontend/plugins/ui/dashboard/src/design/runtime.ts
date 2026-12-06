import * as React from "react";
import * as ReactJSXRuntime from "react/jsx-runtime";
import * as ReactDOM from "react-dom";
import * as ReactDOMClient from "react-dom/client";
import {
  currentTheme,
  cycleTheme,
  setThemePreference,
  subscribeTheme,
  themeFamilies,
  themes,
  themeSelection,
  useTheme,
  useThemeFamilies,
  useThemeSelection,
} from "../../../../../../packages/akashic-theme/src/theme-runtime";
import {
  MaterialButton,
  MaterialFilterChip,
  MaterialIconButton,
} from "../../../../../../packages/akashic-theme/src/material-react";
import { foregroundOverlay, overlaySelector } from "./overlay";

const WebUi = {
  currentTheme,
  cycleTheme,
  setThemePreference,
  subscribeTheme,
  themeFamilies,
  themes,
  themeSelection,
  useTheme,
  useThemeFamilies,
  useThemeSelection,
  MaterialButton,
  MaterialFilterChip,
  MaterialIconButton,
  foregroundOverlay,
  overlaySelector,
};

// The shared runtime handed to dynamically-imported plugin modules. The static
// shim files under /assets/sdk/*.js read these off window so that plugins and
// the host resolve React and the small Web UI runtime to one instance.
export interface AkashicRuntime {
  React: typeof React;
  ReactJSXRuntime: typeof ReactJSXRuntime;
  ReactDOM: typeof ReactDOM;
  ReactDOMClient: typeof ReactDOMClient;
  WebUi: typeof WebUi;
}

declare global {
  interface Window {
    __akashicRuntime?: AkashicRuntime;
  }
}

// Publish the runtime before any plugin is imported.
export function exposeRuntime(): void {
  window.__akashicRuntime = { React, ReactJSXRuntime, ReactDOM, ReactDOMClient, WebUi };
}
