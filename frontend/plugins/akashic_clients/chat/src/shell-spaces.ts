import { useSyncExternalStore } from "react";

import { hostLink } from "./chat-host";

export interface ShellSpaceItem {
  readonly id: string;
  readonly label: string;
  readonly route: string;
  readonly iconSvg: string;
  readonly alert?: boolean;
  readonly live?: boolean;
  readonly summary?: string;
}

export interface ShellSpaceRect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export interface ShellSpaceGeometry {
  readonly heroRect?: ShellSpaceRect;
  readonly tileRect?: ShellSpaceRect;
}

export interface ShellSpacesState {
  readonly activeId: string;
  readonly items: readonly ShellSpaceItem[];
}

const EMPTY: ShellSpacesState = { activeId: "", items: [] };
let current: ShellSpacesState = EMPTY;
const listeners = new Set<() => void>();

function isSpaceItem(entry: unknown): entry is ShellSpaceItem {
  if (typeof entry !== "object" || entry === null) return false;
  const candidate = entry as Record<string, unknown>;
  return typeof candidate.id === "string"
    && typeof candidate.label === "string"
    && typeof candidate.route === "string"
    && typeof candidate.iconSvg === "string"
    && candidate.iconSvg.startsWith("<svg");
}

export function setShellSpaces(value: unknown): void {
  if (typeof value !== "object" || value === null) {
    current = EMPTY;
  } else {
    const raw = value as Record<string, unknown>;
    const activeId = typeof raw.activeId === "string" ? raw.activeId : "";
    const items = Array.isArray(raw.items) ? raw.items.filter(isSpaceItem) : [];
    current = { activeId, items };
  }
  for (const listener of listeners) listener();
}

export function useShellSpaces(): ShellSpacesState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    () => current,
  );
}

export function activateShellSpace(id: string, geometry?: ShellSpaceGeometry): void {
  hostLink()?.activateSpace?.(id, geometry);
}
