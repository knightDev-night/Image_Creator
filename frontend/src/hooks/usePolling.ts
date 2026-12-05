import { useEffect, useRef } from "react";

/** Calls fn every `ms` while `enabled`; pauses when the tab is hidden. */
export function usePolling(fn: () => void | Promise<void>, ms: number, enabled = true) {
  const saved = useRef(fn);
  useEffect(() => {
    saved.current = fn;
  }, [fn]);
  useEffect(() => {
    if (!enabled) return;
    let stopped = false;
    let timer: number | undefined;
    const tick = async () => {
      if (!document.hidden) {
        try {
          await saved.current();
        } catch {
          /* surfaced by the caller */
        }
      }
      if (!stopped) timer = window.setTimeout(tick, ms);
    };
    timer = window.setTimeout(tick, ms);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [ms, enabled]);
}
