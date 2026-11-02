import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  fetchHistoricalEvidence,
  fetchPersistedViolations,
  type HistoricalEvidence,
} from "@/lib/api";
import type { LiveLogEvent, Violation } from "@/lib/types";
import { buildLibrary } from "@/lib/libraryModel";

const VIOLATION_LIMIT = 100;
const HISTORY_LIMIT = 500;
/** Minimum spacing between violation polls while a session runs. */
const POLL_INTERVAL_MS = 5000;
/** Debounce for refreshes triggered by new live incidents. */
const LIVE_EVENT_DEBOUNCE_MS = 1500;

const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : "Could not load saved evidence from the backend.";

const isAbort = (error: unknown) => error instanceof DOMException && error.name === "AbortError";

interface Options {
  liveEvents: LiveLogEvent[];
  /** True while a live session is running; enables violation polling. */
  sessionRunning: boolean;
  /** Changes when a session completes; triggers a full refresh. */
  completedSessionId: string | null;
}

/**
 * Loads persisted violations and on-disk evidence history.
 * - Violations: loaded on mount, polled at most every 5s while a session runs (paused
 *   while the tab is hidden), refreshed shortly after new live incidents appear.
 * - History (heavier): loaded only when requested (Saved tab opened / manual refresh)
 *   or when a session completes.
 */
export function useEvidenceLibrary({ liveEvents, sessionRunning, completedSessionId }: Options) {
  const [persisted, setPersisted] = useState<Violation[]>([]);
  const [history, setHistory] = useState<HistoricalEvidence[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const controllerRef = useRef<AbortController | null>(null);
  const violationsInFlight = useRef(false);
  const historyInFlight = useRef(false);
  const historyLoaded = useRef(false);
  const lastViolationFetch = useRef(0);

  useEffect(() => {
    controllerRef.current = new AbortController();
    return () => controllerRef.current?.abort();
  }, []);

  const loadViolations = useCallback(async () => {
    if (violationsInFlight.current) return;
    violationsInFlight.current = true;
    lastViolationFetch.current = Date.now();
    try {
      const events = await fetchPersistedViolations(VIOLATION_LIMIT, controllerRef.current?.signal);
      setPersisted(events);
      setError("");
    } catch (err) {
      if (!isAbort(err)) setError(errorMessage(err));
    } finally {
      violationsInFlight.current = false;
      setLoading(false);
    }
  }, []);

  const loadHistory = useCallback(async () => {
    if (historyInFlight.current) return;
    historyInFlight.current = true;
    try {
      const items = await fetchHistoricalEvidence(HISTORY_LIMIT, 0, controllerRef.current?.signal);
      historyLoaded.current = true;
      setHistory(items);
      setError("");
    } catch (err) {
      if (!isAbort(err)) setError(errorMessage(err));
    } finally {
      historyInFlight.current = false;
    }
  }, []);

  /** Polls violations only if visible and the last poll is old enough. */
  const pollViolations = useCallback(() => {
    if (document.visibilityState === "hidden") return;
    if (Date.now() - lastViolationFetch.current < POLL_INTERVAL_MS - 250) return;
    void loadViolations();
  }, [loadViolations]);

  const refresh = useCallback(async () => {
    setLoading(true);
    await Promise.all([loadViolations(), loadHistory()]);
    setLoading(false);
  }, [loadHistory, loadViolations]);

  /** Loads history the first time the user opens the saved-evidence view. */
  const ensureHistory = useCallback(() => {
    if (historyLoaded.current) return;
    setLoading(true);
    void loadHistory().finally(() => setLoading(false));
  }, [loadHistory]);

  // Initial load: violations only.
  useEffect(() => {
    void loadViolations();
  }, [loadViolations]);

  // Poll while a session runs; resume immediately when the tab becomes visible.
  useEffect(() => {
    if (!sessionRunning) return;
    const timer = window.setInterval(pollViolations, POLL_INTERVAL_MS);
    const onVisible = () => {
      if (document.visibilityState === "visible") pollViolations();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [pollViolations, sessionRunning]);

  // New live incidents: debounced, still subject to the 5s spacing.
  const liveEventKey = liveEvents.map((event) => event.id).join("|");
  useEffect(() => {
    if (!liveEventKey) return;
    const timer = window.setTimeout(pollViolations, LIVE_EVENT_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [liveEventKey, pollViolations]);

  // A completed session has fresh clips on disk: refresh everything.
  useEffect(() => {
    if (completedSessionId) void refresh();
  }, [completedSessionId, refresh]);

  const library = useMemo(
    () => buildLibrary(persisted, history, liveEvents),
    [persisted, history, liveEvents],
  );

  return { ...library, loading, error, refresh, ensureHistory };
}
