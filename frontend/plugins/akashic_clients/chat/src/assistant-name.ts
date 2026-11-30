import { useSyncExternalStore } from "react";

const listeners = new Set<() => void>();
let current = "Akashic";

export function assistantName(): string {
  return current;
}

export function setAssistantName(next: unknown): void {
  const clean = typeof next === "string" && next.trim() ? next.trim() : "Akashic";
  if (clean === current) return;
  current = clean;
  for (const listener of [...listeners]) listener();
}

export function useAssistantName(): string {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    () => current,
  );
}
