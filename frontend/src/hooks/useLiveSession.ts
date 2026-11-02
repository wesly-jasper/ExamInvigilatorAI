import { useCallback, useEffect, useRef, useState } from "react";
import { analyzeMediaWithLiveSession, checkBackendHealth } from "@/lib/api";
import type { AnalysisResult, LiveLogEvent, LiveStudent, UploadedMedia } from "@/lib/types";
import { DEFAULT_MAX_UPLOAD_BYTES, formatBytes } from "@/lib/format";

export type DemoPhase = "upload" | "processing" | "results";

export interface ProcessingStats {
  videoFps: number;
  backendProcessingFps: number;
  processingLatencyMs: number;
}

const EMPTY_STATS: ProcessingStats = {
  videoFps: 0,
  backendProcessingFps: 0,
  processingLatencyMs: 0,
};
const MAX_LIVE_EVENTS = 200;

/** Upserts incidents by event_id (one event per incident), newest first. */
function upsertEvents(previous: LiveLogEvent[], incoming: LiveLogEvent[]): LiveLogEvent[] {
  if (!incoming.length) return previous;
  const byId = new Map(previous.map((event) => [event.id, event]));
  for (const event of incoming) byId.set(event.id, event);
  return Array.from(byId.values())
    .sort((a, b) => b.timestamp - a.timestamp)
    .slice(0, MAX_LIVE_EVENTS);
}

/** Owns the selected media and the lifecycle of one backend live-analysis session. */
export function useLiveSession() {
  const cleanupRef = useRef<(() => Promise<void>) | null>(null);
  const phaseTimerRef = useRef<number | undefined>(undefined);
  const [media, setMedia] = useState<UploadedMedia | null>(null);
  const [phase, setPhase] = useState<DemoPhase>("upload");
  const [progress, setProgress] = useState(0);
  const [currentStage, setCurrentStage] = useState("QUEUED");
  const [currentOperation, setCurrentOperation] = useState("Waiting to start...");
  const [streamUrl, setStreamUrl] = useState("");
  const [liveStudents, setLiveStudents] = useState<LiveStudent[]>([]);
  const [liveEvents, setLiveEvents] = useState<LiveLogEvent[]>([]);
  const [stats, setStats] = useState<ProcessingStats>(EMPTY_STATS);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [mediaError, setMediaError] = useState("");
  const [pipelineError, setPipelineError] = useState("");
  const [maxUploadBytes, setMaxUploadBytes] = useState(DEFAULT_MAX_UPLOAD_BYTES);

  // Use the backend's real upload limit so oversized files are rejected before uploading.
  useEffect(() => {
    let cancelled = false;
    void checkBackendHealth().then((health) => {
      if (!cancelled && health.maxUploadMb && health.maxUploadMb > 0) {
        setMaxUploadBytes(health.maxUploadMb * 1024 * 1024);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Revoke object URLs created for local files.
  useEffect(
    () => () => {
      if (media && !media.sample) URL.revokeObjectURL(media.url);
    },
    [media],
  );

  // On unmount: stop the backend session without blocking, and drop pending timers.
  useEffect(
    () => () => {
      window.clearTimeout(phaseTimerRef.current);
      void cleanupRef.current?.();
      cleanupRef.current = null;
    },
    [],
  );

  const selectFile = useCallback(
    (file?: File) => {
      if (!file) return;
      const validType = file.type === "video/mp4" || file.name.toLowerCase().endsWith(".mp4");
      if (!validType || file.size > maxUploadBytes) {
        setMediaError(
          `Choose an MP4 video up to ${formatBytes(maxUploadBytes)}. The backend analyzes video, not still images.`,
        );
        return;
      }
      setMediaError("");
      setMedia({
        id: crypto.randomUUID(),
        name: file.name,
        size: file.size,
        type: "video",
        url: URL.createObjectURL(file),
        file,
      });
    },
    [maxUploadBytes],
  );

  const selectSample = useCallback((sample: UploadedMedia) => {
    setMedia(sample);
    setMediaError("");
  }, []);

  const clear = useCallback(async () => {
    window.clearTimeout(phaseTimerRef.current);
    const stopActiveSession = cleanupRef.current;
    cleanupRef.current = null;
    if (stopActiveSession) {
      setCurrentOperation("Stopping backend analysis...");
      await stopActiveSession();
    }
    setMedia(null);
    setResult(null);
    setStreamUrl("");
    setLiveStudents([]);
    setLiveEvents([]);
    setStats(EMPTY_STATS);
    setPhase("upload");
    setProgress(0);
    setPipelineError("");
    setCurrentStage("QUEUED");
    setCurrentOperation("Waiting to start...");
  }, []);

  const start = useCallback(async () => {
    if (!media) return;
    window.clearTimeout(phaseTimerRef.current);
    const stopPrevious = cleanupRef.current;
    cleanupRef.current = null;
    if (stopPrevious) {
      // Free the previous backend session first, or a retry can hit the session limit.
      setPhase("processing");
      setCurrentStage("STOPPING");
      setCurrentOperation("Stopping the previous analysis...");
      await stopPrevious();
    }
    setPhase("processing");
    setProgress(0);
    setCurrentStage("STARTING");
    setCurrentOperation("Starting exam video analysis...");
    setPipelineError("");
    setStreamUrl("");
    setLiveStudents([]);
    setLiveEvents([]);
    setStats(EMPTY_STATS);
    cleanupRef.current = analyzeMediaWithLiveSession(media, {
      onUploadProgress: (event) => {
        setCurrentStage("UPLOADING");
        setProgress(event.percent);
        setCurrentOperation(`Uploading ${formatBytes(event.loaded)} / ${formatBytes(event.total)}`);
      },
      onStarted: (session) => {
        setStreamUrl(session.streamUrl);
        setProgress(0);
        setCurrentStage("STARTING");
        setCurrentOperation(
          session.totalFrames
            ? `Video uploaded · ${session.totalFrames.toLocaleString()} frames queued for full analysis`
            : "Video uploaded · preparing full-video analysis",
        );
      },
      onProgress: (event) => {
        setProgress(event.percent);
        setCurrentStage(event.stage);
        setCurrentOperation(event.operation);
        setLiveStudents(event.students);
        setLiveEvents((previous) => upsertEvents(previous, event.events));
        setStats({
          videoFps: event.videoFps,
          backendProcessingFps: event.backendProcessingFps,
          processingLatencyMs: event.processingLatencyMs,
        });
      },
      onComplete: (analysisResult) => {
        cleanupRef.current = null;
        setProgress(100);
        setResult(analysisResult);
        phaseTimerRef.current = window.setTimeout(() => setPhase("results"), 300);
      },
      onError: (message) => {
        setPipelineError(message);
        setCurrentStage("FAILED");
        setCurrentOperation(message);
      },
    });
  }, [media]);

  const retry = useCallback(() => {
    setPipelineError("");
    void start();
  }, [start]);

  return {
    media,
    mediaError,
    phase,
    progress,
    currentStage,
    currentOperation,
    streamUrl,
    liveStudents,
    liveEvents,
    stats,
    result,
    pipelineError,
    maxUploadBytes,
    sessionRunning: phase === "processing" && !pipelineError,
    selectFile,
    selectSample,
    start,
    retry,
    clear,
  };
}
