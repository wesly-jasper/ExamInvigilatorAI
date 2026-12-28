import type {
  AnalysisResult,
  EvidenceStudentSnapshot,
  HealthStatus,
  LiveLogEvent,
  LiveStudent,
  ReviewAction,
  ReviewResponse,
  UploadedMedia,
  Violation,
  ViolationOrigin,
} from "@/lib/types";

export type { EvidenceStudentSnapshot } from "@/lib/types";

const API_ORIGIN = ((import.meta.env["VITE_API_URL"] as string | undefined) ?? "").replace(
  /\/$/,
  "",
);
let warnedMissingApiUrl = false;

/**
 * Builds a backend URL. In development an empty VITE_API_URL is fine because Vite
 * proxies /api; production builds have no proxy and need VITE_API_URL set.
 */
export function apiUrl(path: string) {
  if (
    !API_ORIGIN &&
    import.meta.env.PROD &&
    !warnedMissingApiUrl &&
    typeof window !== "undefined"
  ) {
    warnedMissingApiUrl = true;
    console.warn(
      "[ExamInvigilationAI] VITE_API_URL is not set. Production builds have no /api proxy, so " +
        "backend requests will go to this site's own origin. Set VITE_API_URL at build time " +
        "(see frontend/.env.example).",
    );
  }
  return `${API_ORIGIN}${path}`;
}

/** Error thrown for non-2xx backend responses; carries the HTTP status. */
export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function detailMessage(payload: unknown): string | null {
  if (!payload || typeof payload !== "object") return null;
  const { detail, message } = payload as { detail?: unknown; message?: unknown };
  if (typeof detail === "string" && detail) return detail;
  if (typeof message === "string" && message) return message;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) =>
        item && typeof item === "object" ? (item as { msg?: unknown }).msg : undefined,
      )
      .filter((msg): msg is string => typeof msg === "string");
    if (messages.length) return messages.join("; ");
  }
  return null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), {
    ...init,
    headers: { Accept: "application/json", ...init?.headers },
  });
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null);
    throw new ApiError(
      detailMessage(payload) ?? `Backend request failed (${response.status})`,
      response.status,
    );
  }
  return response.json() as Promise<T>;
}

/** Backoff between attempts for polling requests (~7.5 s of tolerance in total). */
const TRANSIENT_RETRY_DELAYS_MS = [500, 1000, 2000, 4000];

/** Network failures and 5xx responses; 4xx (e.g. 404 session gone) are final. */
function isTransientError(error: unknown): boolean {
  if (error instanceof DOMException && error.name === "AbortError") return false;
  if (error instanceof ApiError) return error.status >= 500;
  return error instanceof TypeError; // fetch() network failure
}

/** `request` that retries transient failures, so one blip doesn't end a live analysis. */
async function requestWithRetry<T>(path: string, init?: RequestInit): Promise<T> {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await request<T>(path, init);
    } catch (error) {
      const delay = TRANSIENT_RETRY_DELAYS_MS[attempt];
      if (delay === undefined || init?.signal?.aborted || !isTransientError(error)) throw error;
      await sleep(delay, init?.signal ?? undefined);
    }
  }
}

/** Resolves after `ms`, or immediately when `signal` aborts (the timer is cleared). */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const done = () => {
      window.clearTimeout(timer);
      signal?.removeEventListener("abort", done);
      resolve();
    };
    const timer = window.setTimeout(done, ms);
    signal?.addEventListener("abort", done, { once: true });
  });
}

export async function checkBackendHealth(): Promise<HealthStatus> {
  try {
    const result = await request<{
      data?: { status?: string; service?: string; version?: string; max_upload_mb?: number };
    }>("/api/v1/health");
    return {
      status: result.data?.status === "healthy" ? "healthy" : "unhealthy",
      service: result.data?.service ?? "ExamInvigilatorAI",
      version: result.data?.version ?? "unknown",
      phase: 0,
      maxUploadMb: result.data?.max_upload_mb,
    };
  } catch {
    return { status: "unhealthy", service: "ExamInvigilatorAI", version: "unknown", phase: 0 };
  }
}

export interface SampleVideo {
  id: string;
  name: string;
  path: string;
  size_mb?: number | null;
  exists: boolean;
}

export async function fetchSampleVideos(): Promise<UploadedMedia[]> {
  const videos = await request<SampleVideo[]>("/api/v1/video/samples");
  return videos
    .filter((video) => video.exists)
    .map((video) => ({
      id: video.id,
      name: video.name,
      size: Math.round((video.size_mb ?? 0) * 1_000_000),
      type: "video" as const,
      url: apiUrl(`/api/v1/video/samples/${encodeURIComponent(video.id)}`),
      thumbnail: apiUrl(`/api/v1/video/samples/${encodeURIComponent(video.id)}/thumbnail`),
      sample: true,
      uploaded: video.id.startsWith("upload_"),
    }));
}

export interface ViolationSummary {
  total_violations: number;
  violations_by_rule: Record<string, number>;
  violations_by_session: Record<string, number>;
}

export function fetchViolationSummary(): Promise<ViolationSummary> {
  return request<ViolationSummary>("/api/v1/violations/summary");
}

export async function fetchPersistedViolations(
  limit = 100,
  signal?: AbortSignal,
): Promise<Violation[]> {
  const response = await request<{ violations: RawViolation[] }>(
    `/api/v1/violations?limit=${limit}&offset=0`,
    signal ? { signal } : undefined,
  );
  return response.violations.map((item) => toViolation(item));
}

/** One saved incident, read again (for example to see whether its clip has been written yet). */
export async function fetchViolation(eventId: string, signal?: AbortSignal): Promise<Violation> {
  const item = await request<RawViolation>(
    `/api/v1/violations/${encodeURIComponent(eventId)}`,
    signal ? { signal } : undefined,
  );
  return toViolation(item);
}

export type HistoricalEvidence = {
  event_id: string;
  session_id: string;
  video_exists: boolean;
  metadata_exists: boolean;
  video_url: string | null;
  metadata: Record<string, unknown> | null;
  created_at: string | null;
};

export async function fetchHistoricalEvidence(
  limit = 500,
  offset = 0,
  signal?: AbortSignal,
): Promise<HistoricalEvidence[]> {
  const data = await request<{
    items: HistoricalEvidence[];
    total: number;
    limit: number;
    offset: number;
  }>(`/api/v1/clips/history?limit=${limit}&offset=${offset}`, signal ? { signal } : undefined);

  return Array.isArray(data.items) ? data.items : [];
}

export async function fetchEvidenceMetadata(
  eventId: string,
): Promise<{ student_snapshot?: EvidenceStudentSnapshot }> {
  return request<{ student_snapshot?: EvidenceStudentSnapshot }>(
    `/api/v1/violations/${encodeURIComponent(eventId)}/metadata`,
  );
}

interface RawViolation {
  event_id: string;
  student_id?: number | null;
  rule_id?: string | null;
  event_type?: string | null;
  status?: string | null;
  severity?: string | null;
  start_time?: number | null;
  confidence?: number | null;
  reason?: string | null;
  session_id?: string | null;
  frame_start?: number | null;
  frame_end?: number | null;
  supporting_features?: Record<string, unknown> | null;
  evidence_available?: boolean;
  evidence_video_url?: string | null;
  evidence_metadata_url?: string | null;
}
interface BackendLiveStudent {
  track_id: number;
  state: string;
  head_direction?: string;
  head_yaw?: number | null;
  movement_state?: string;
  left_wrist_status?: string;
  right_wrist_status?: string;
  violation_active?: boolean;
  active_violations?: string[];
}
interface BackendLiveEvent {
  event_id: string;
  student_id: number;
  rule_id?: string;
  event_type?: string;
  severity?: string;
  status?: string;
  confidence?: number;
  start_time?: number;
  timestamp?: number;
  frame_id?: number;
  reason?: string;
  supporting_features?: Record<string, unknown> | null;
  evidence?: Record<string, unknown> | null;
}
interface LiveStatus {
  state: string;
  frame_id: number;
  timestamp?: number;
  fps?: number;
  processing_fps?: number;
  processing_latency_ms?: number;
  frames_processed?: number;
  total_frames?: number | null;
  students: BackendLiveStudent[];
  violations?: BackendLiveEvent[];
}
interface StartResponse {
  session_id: string;
  stream_url: string;
  video_url: string;
  processed_video_url: string;
  total_frames?: number | null;
}

/** True once the incident became a violation: active now, or evidence level RED. */
export function readEscalated(
  status: string | null | undefined,
  ...sources: Array<Record<string, unknown> | null | undefined>
): boolean {
  return (
    status?.toLowerCase() === "active" || sources.some((source) => source?.["level"] === "RED")
  );
}

/** Reads a peeping direction ("LEFT"/"RIGHT") from any of the given evidence objects. */
export function readDirection(
  ...sources: Array<Record<string, unknown> | null | undefined>
): string | undefined {
  for (const source of sources) {
    const value = source?.["direction"];
    if (typeof value === "string" && value.trim()) return value.trim().toUpperCase();
  }
  return undefined;
}

function toViolation(item: RawViolation, origin: ViolationOrigin = "persisted"): Violation {
  const timestampMs =
    item.start_time != null && Number.isFinite(item.start_time) ? item.start_time * 1000 : null;
  const direction = readDirection(item.supporting_features);
  return {
    id: item.event_id,
    type: item.event_type ?? item.rule_id ?? "Unknown event",
    status: item.status ?? "unknown",
    escalated: readEscalated(item.status, item.supporting_features),
    ...(direction ? { direction } : {}),
    studentId: item.student_id == null ? "Not assigned" : String(item.student_id),
    sessionId: item.session_id ?? "Not provided",
    confidence: item.confidence == null ? null : Number(item.confidence) * 100,
    detectionId: item.event_id,
    reason: item.reason ?? "No reason provided by the backend.",
    origin,
    evidence: {
      frameNumber: item.frame_start == null ? "Not provided" : String(item.frame_start),
      ...(item.frame_end == null ? {} : { frameEndNumber: String(item.frame_end) }),
      timestamp: timestampMs == null ? "Not provided" : new Date(timestampMs).toLocaleString(),
      timestampMs,
      videoUrl: item.evidence_video_url ? apiUrl(item.evidence_video_url) : "",
      mediaType: "video",
      available: Boolean(item.evidence_available && item.evidence_video_url),
      ...(item.evidence_metadata_url ? { metadataUrl: apiUrl(item.evidence_metadata_url) } : {}),
    },
  };
}

export interface LiveProgress {
  percent: number;
  stage: string;
  operation: string;
  frameId: number;
  videoFps: number;
  backendProcessingFps: number;
  processingLatencyMs: number;
  students: LiveStudent[];
  events: LiveLogEvent[];
}

export interface LiveCallbacks {
  onUploadProgress: (progress: { percent: number; loaded: number; total: number }) => void;
  onStarted: (session: {
    sessionId: string;
    streamUrl: string;
    videoUrl: string;
    processedVideoUrl: string;
    totalFrames: number | null;
  }) => void;
  onProgress: (progress: LiveProgress) => void;
  onComplete: (result: AnalysisResult) => void;
  onError: (message: string) => void;
}

function uploadVideoFile(
  file: File,
  signal: AbortSignal,
  onProgress: LiveCallbacks["onUploadProgress"],
): Promise<SampleVideo> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    form.append("file", file, file.name);
    xhr.open("POST", apiUrl("/api/v1/video/upload"));
    xhr.setRequestHeader("Accept", "application/json");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable)
        onProgress({
          percent: Math.min(100, Math.round((event.loaded / event.total) * 100)),
          loaded: event.loaded,
          total: event.total,
        });
    };
    xhr.onload = () => {
      let payload: unknown = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch {
        payload = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && payload) {
        resolve(payload as SampleVideo);
        return;
      }
      const fallback =
        xhr.status === 413
          ? "The video is too large to upload."
          : xhr.status === 415
            ? "The file is not a valid MP4 video."
            : xhr.status === 400
              ? "The uploaded file is empty."
              : `Upload failed (${xhr.status})`;
      reject(new ApiError(detailMessage(payload) ?? fallback, xhr.status));
    };
    xhr.onerror = () =>
      reject(new Error("Video upload failed. Check the connection and try again."));
    xhr.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    const abort = () => xhr.abort();
    if (signal.aborted) {
      abort();
      return;
    }
    signal.addEventListener("abort", abort, { once: true });
    xhr.onloadend = () => signal.removeEventListener("abort", abort);
    xhr.send(form);
  });
}

const STOP_RETRY_DELAYS_MS = [0, 250, 500, 1000];
const STOP_CONFIRM_DELAYS_MS = [250, 500, 1000, 1500];

/**
 * Asks the backend to stop a live session. Bounded: a few DELETE retries (the start
 * request may still be registering the ID), then a few status checks to let the
 * worker release the decoder/model. Never throws.
 */
async function requestSessionStop(sessionId: string): Promise<void> {
  const sessionPath = `/api/v1/live/${encodeURIComponent(sessionId)}`;
  let stopped = false;
  for (const delay of STOP_RETRY_DELAYS_MS) {
    if (delay) await sleep(delay);
    try {
      const response = await fetch(apiUrl(sessionPath), { method: "DELETE", keepalive: true });
      if (response.ok) {
        stopped = true;
        break;
      }
      if (response.status !== 404) return;
    } catch {
      // Network hiccup or the session is not registered yet; retry.
    }
  }
  if (!stopped) return;

  for (const delay of STOP_CONFIRM_DELAYS_MS) {
    await sleep(delay);
    try {
      const response = await fetch(apiUrl(`${sessionPath}/status`), {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return;
      const status = (await response.json()) as { state?: string };
      if (["stopped", "completed", "error"].includes((status.state ?? "").toLowerCase())) return;
    } catch {
      return;
    }
  }
}

function toLiveStudent(student: BackendLiveStudent): LiveStudent {
  return {
    trackId: student.track_id,
    state: student.state,
    headDirection: student.head_direction ?? "UNKNOWN",
    headYaw: student.head_yaw ?? null,
    movementState: student.movement_state ?? "unknown",
    leftWristStatus: student.left_wrist_status ?? "UNKNOWN",
    rightWristStatus: student.right_wrist_status ?? "UNKNOWN",
    violationActive: Boolean(student.violation_active),
    activeViolations: student.active_violations ?? [],
  };
}

function toLiveEvent(event: BackendLiveEvent, fallbackFrame: number): LiveLogEvent {
  const direction = readDirection(event.evidence, event.supporting_features);
  return {
    id: event.event_id,
    studentId: event.student_id,
    type: event.event_type ?? event.rule_id ?? "Exam rule event",
    ...(direction ? { direction } : {}),
    severity: event.severity ?? "medium",
    status: event.status ?? "active",
    escalated: readEscalated(event.status, event.evidence, event.supporting_features),
    confidence: event.confidence ?? 0,
    timestamp: event.start_time ?? event.timestamp ?? Date.now() / 1000,
    frameId: event.frame_id ?? fallbackFrame,
    reason: event.reason ?? "No reason provided by the backend.",
  };
}

const TOO_MANY_SESSIONS_MESSAGE =
  "The backend is already running the maximum number of live analysis sessions. " +
  "Wait for a running analysis to finish, then try again.";

/**
 * Uploads (if needed), starts a live session and polls its status until it ends.
 * Returns a stop function that aborts polling and asks the backend to stop.
 */
export function analyzeMediaWithLiveSession(
  media: UploadedMedia,
  callbacks: LiveCallbacks,
): () => Promise<void> {
  let sessionId: string | undefined;
  let cancelled = false;
  const controller = new AbortController();
  const { signal } = controller;

  void (async () => {
    let videoId = media.id;
    if (!media.sample) {
      if (media.type !== "video" || !media.file)
        throw new Error("Choose an MP4 video file to analyze.");
      const uploaded = await uploadVideoFile(media.file, signal, callbacks.onUploadProgress);
      videoId = uploaded.id;
    }
    if (cancelled) return;
    const requestedSessionId = `live_front_${crypto.randomUUID().replaceAll("-", "")}`;
    sessionId = requestedSessionId;
    let started: StartResponse;
    try {
      started = await request<StartResponse>("/api/v1/live/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_id: videoId, session_name: requestedSessionId }),
        signal,
      });
    } catch (error) {
      if (error instanceof ApiError && error.status === 429)
        throw new Error(TOO_MANY_SESSIONS_MESSAGE);
      throw error;
    }
    sessionId = started.session_id;
    const currentSessionId = started.session_id;
    if (cancelled) {
      void requestSessionStop(currentSessionId);
      return;
    }
    const processedVideoUrl = apiUrl(started.processed_video_url);
    callbacks.onStarted({
      sessionId: currentSessionId,
      streamUrl: apiUrl(started.stream_url),
      videoUrl: apiUrl(started.video_url),
      processedVideoUrl,
      totalFrames: started.total_frames ?? null,
    });

    const statusPath = `/api/v1/live/${encodeURIComponent(currentSessionId)}/status`;
    let status: LiveStatus;
    do {
      status = await requestWithRetry<LiveStatus>(statusPath, { signal });
      const framesProcessed = status.frames_processed ?? status.frame_id;
      const totalFrames = status.total_frames ?? started.total_frames ?? null;
      const liveStudents = status.students.map(toLiveStudent);
      const liveEvents = (status.violations ?? []).map((event) =>
        toLiveEvent(event, framesProcessed),
      );
      callbacks.onProgress({
        percent: totalFrames ? Math.min(99, Math.round((framesProcessed / totalFrames) * 100)) : 0,
        stage: status.state.toUpperCase(),
        operation: totalFrames
          ? `${framesProcessed.toLocaleString()} / ${totalFrames.toLocaleString()} frames processed · ${liveStudents.length} students tracked`
          : `${framesProcessed.toLocaleString()} frames processed · ${liveStudents.length} students tracked`,
        frameId: framesProcessed,
        videoFps: status.fps ?? 0,
        backendProcessingFps: status.processing_fps ?? 0,
        processingLatencyMs: status.processing_latency_ms ?? 0,
        students: liveStudents,
        events: liveEvents,
      });
      if (["completed", "error", "stopped"].includes(status.state.toLowerCase())) break;
      await sleep(700, signal);
    } while (!cancelled);
    if (cancelled) return;
    if (status.state.toLowerCase() !== "completed")
      throw new Error(`Live analysis ended with status: ${status.state}`);

    // Evidence clips are written shortly after the session ends; wait briefly for them.
    const violationsPath = `/api/v1/sessions/${encodeURIComponent(currentSessionId)}/violations?limit=1000`;
    let payload = await requestWithRetry<{ violations: RawViolation[] }>(violationsPath, {
      signal,
    });
    for (let attempt = 0; attempt < 7; attempt += 1) {
      if (
        cancelled ||
        payload.violations.length === 0 ||
        payload.violations.every((item) => item.evidence_available)
      )
        break;
      await sleep(500, signal);
      if (cancelled) break;
      payload = await requestWithRetry<{ violations: RawViolation[] }>(violationsPath, { signal });
    }
    if (cancelled) return;
    callbacks.onComplete({
      id: currentSessionId,
      sourceUrl: processedVideoUrl,
      detections: [],
      violations: payload.violations.map((item) => toViolation(item)),
      totalFrames: status.frames_processed ?? status.frame_id,
      videoFps: status.fps ?? 0,
    });
  })().catch((error: unknown) => {
    if (!cancelled)
      callbacks.onError(error instanceof Error ? error.message : "Live analysis failed.");
  });

  return () => {
    cancelled = true;
    controller.abort();
    return sessionId ? requestSessionStop(sessionId) : Promise.resolve();
  };
}

export async function submitViolationReview(
  violationId: string,
  action: ReviewAction,
  reviewer?: string,
  notes?: string,
): Promise<ReviewResponse> {
  return request<ReviewResponse>(`/api/v1/violations/${encodeURIComponent(violationId)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, reviewer: reviewer ?? "unspecified", notes: notes ?? "" }),
  });
}

export async function getViolationReview(violationId: string): Promise<ReviewResponse | null> {
  try {
    return await request<ReviewResponse>(
      `/api/v1/violations/${encodeURIComponent(violationId)}/review`,
    );
  } catch {
    return null;
  }
}
