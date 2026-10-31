import { useCallback, useEffect, useRef, useState } from "react";
import { checkBackendHealth } from "@/lib/api";

export type BackendState = "online" | "offline" | "checking";

/**
 * Polls the FastAPI backend health endpoint every `intervalMs` milliseconds while
 * the tab is visible (checking again as soon as it becomes visible). A check never
 * starts while the previous one is still running.
 * Returns the current backend connection state and the last-known version.
 */
export function useBackendStatus(intervalMs = 8000) {
  const [state, setState] = useState<BackendState>("checking");
  const [version, setVersion] = useState<string>("");
  const inFlight = useRef(false);
  const mounted = useRef(true);

  const check = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const result = await checkBackendHealth();
      if (!mounted.current) return;
      if (result.status === "healthy") {
        setState("online");
        setVersion(result.version);
      } else {
        setState("offline");
      }
    } finally {
      inFlight.current = false;
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    let timer: ReturnType<typeof setInterval> | undefined;
    let lastCheckAt = 0;
    const tick = () => {
      lastCheckAt = Date.now();
      void check();
    };
    const start = () => {
      if (timer !== undefined) return;
      // Re-check on becoming visible only if the last result is stale, so rapid
      // visibility changes cannot multiply requests.
      if (Date.now() - lastCheckAt >= intervalMs) tick();
      timer = setInterval(tick, intervalMs);
    };
    const stop = () => {
      clearInterval(timer);
      timer = undefined;
    };
    const onVisibilityChange = () => (document.hidden ? stop() : start());

    if (!document.hidden) start();
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      mounted.current = false;
      stop();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [check, intervalMs]);

  return { state, version, recheck: check };
}
