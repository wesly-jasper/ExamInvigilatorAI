/** Rule identifier reported by the backend (e.g. HANDS_OFF_DESK, PEEPING, ITEM_EXCHANGE). */
export type ExamEventType = string;

/**
 * Incident lifecycle reported by the backend: `candidate` (warning) -> `active`
 * (violation) -> `ended`. Unknown values are displayed as-is.
 */
export type EventLifecycleStatus = string;

export interface UploadedMedia {
  id: string;
  name: string;
  size: number;
  type: "video";
  url: string;
  /** True when the video already lives on the backend (bundled sample or earlier upload). */
  sample?: boolean;
  /** True for videos the backend stored from an earlier upload (`upload_*` ids). */
  uploaded?: boolean;
  /** One JPEG frame of a stored video; stored samples may use codecs the browser cannot play. */
  thumbnail?: string;
  file?: File;
}

export interface Detection {
  id: string;
  label: string;
  kind: "student" | "person" | "event";
  box: { left: number; top: number; width: number; height: number };
}

export interface EvidenceStudentSnapshot {
  student_id?: number | string | null;
  state?: string | null;
  head_direction?: string | null;
  head_yaw?: number | null;
  movement_state?: string | null;
  left_wrist_status?: string | null;
  right_wrist_status?: string | null;
  active_violations?: string[];
}

export interface EvidenceFrame {
  frameNumber: string;
  frameEndNumber?: string;
  /** Human-readable timestamp for display. */
  timestamp: string;
  /** Epoch milliseconds used for sorting; null when unknown. */
  timestampMs: number | null;
  videoUrl: string;
  mediaType: "video";
  available: boolean;
  /** Present only when the backend has a metadata endpoint for this event. */
  metadataUrl?: string;
}

/** Where a violation record came from. */
export type ViolationOrigin = "live" | "persisted" | "historical";

export interface Violation {
  id: string;
  type: ExamEventType;
  status: EventLifecycleStatus;
  /** Whether the incident escalated from a warning to a violation (only those get clips). */
  escalated?: boolean;
  /** Peeping direction ("LEFT" / "RIGHT") when known. */
  direction?: string;
  studentId: string;
  sessionId: string;
  reason: string;
  confidence: number | null;
  detectionId: string;
  origin: ViolationOrigin;
  /** Student snapshot embedded in historical metadata, when available. */
  snapshot?: EvidenceStudentSnapshot;
  evidence: EvidenceFrame;
}

export interface AnalysisResult {
  id: string;
  sourceUrl: string;
  detections: Detection[];
  violations: Violation[];
  totalFrames?: number;
  videoFps?: number;
}

export interface LiveStudent {
  trackId: number;
  state: string;
  headDirection: string;
  headYaw: number | null;
  movementState: string;
  leftWristStatus: string;
  rightWristStatus: string;
  violationActive: boolean;
  activeViolations: string[];
}

export interface LiveLogEvent {
  id: string;
  studentId: number;
  type: string;
  direction?: string;
  severity: string;
  status: EventLifecycleStatus;
  escalated: boolean;
  confidence: number;
  /** Incident start time in epoch seconds. */
  timestamp: number;
  frameId: number;
  reason: string;
}

// ---------------------------------------------------------------------------
// Backend Health & System Info
// ---------------------------------------------------------------------------

export interface HealthStatus {
  status: "healthy" | "unhealthy";
  service: string;
  version: string;
  phase: number;
  /** Backend upload limit in MB (MAX_UPLOAD_MB); absent when the backend is offline. */
  maxUploadMb?: number | undefined;
}

// ---------------------------------------------------------------------------
// Violation Review
// ---------------------------------------------------------------------------

export type ReviewAction = "CONFIRMED" | "REJECTED";

export interface ReviewResponse {
  status: string;
  violation_id: string;
  /** Null when the incident has not been decided yet. */
  review_status: ReviewAction | null;
  review: Record<string, unknown> | null;
}
