/** Pipeline stage display names mapped from backend stage codes. */
export const STAGE_LABELS: Record<string, string> = {
  UPLOADING: "Uploading the video",
  STARTING: "Getting ready",
  RUNNING: "Checking the video",
  COMPLETED: "Finished",
  FAILED: "Stopped with an error",
  QUEUED: "Waiting to start",
  STOPPING: "Stopping",
};

/** Used until /health reports the backend's MAX_UPLOAD_MB (backend default: 2048 MB). */
export const DEFAULT_MAX_UPLOAD_BYTES = 2048 * 1024 * 1024;

export const formatBytes = (size: number) => {
  const units = ["B", "KB", "MB", "GB"];
  let value = size;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
};

export const formatConfidence = (confidence: number | null) =>
  confidence == null ? "—" : `${confidence.toFixed(0)}%`;

const EVENT_TYPE_LABELS: Record<string, string> = {
  HANDS_OFF_DESK: "Hands off desk",
  PEEPING: "Peeping",
  ITEM_EXCHANGE: "Item exchange",
};

/** Human-readable event type; unknown types fall back to the raw id with spaces. */
export function formatEventType(type: string, direction?: string) {
  const label = EVENT_TYPE_LABELS[type.toUpperCase()] ?? type.replaceAll("_", " ");
  return direction ? `${label} (${direction.toLowerCase()})` : label;
}

/** The backend's reason in plain words: rule names instead of ids, warning and violation for orange and red. */
export function formatReason(reason: string) {
  return reason
    .replace(/\b[A-Z]+(?:_[A-Z]+)+\b|\bPEEPING\b/g, (id) => formatEventType(id))
    .replace(/\(max level RED\)/gi, "and reached a violation")
    .replace(/\(max level ORANGE\)/gi, "and stayed a warning")
    .replace(/(\d)s\b/g, "$1 s");
}

/** How far an incident got: a warning (orange) or a violation (red), as on the video. */
export type Level = "warning" | "violation";

/** A live incident's current level; ended or unknown incidents are null. */
export function liveLevel(status: string): Level | null {
  const value = status.toLowerCase();
  return value === "active" ? "violation" : value === "candidate" ? "warning" : null;
}

/** The level a saved incident reached. Only escalated incidents reach a violation. */
export function reachedLevel(incident: { escalated?: boolean; status: string }): Level {
  if (incident.escalated === false || incident.status.toLowerCase() === "candidate") return "warning";
  return "violation";
}

export const LEVEL_LABEL: Record<Level, string> = { warning: "Warning", violation: "Violation" };

/** Seconds into the video as m:ss. */
export function formatVideoTime(seconds: number | null | undefined) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`; // taste-skill-ignore: m:ss clock
}

/** Start of a saved incident in video seconds, from its frame number. */
export function incidentSeconds(frame: string | number | undefined, fps: number | undefined) {
  const value = Number(frame);
  return Number.isFinite(value) && fps && fps > 0 ? value / fps : null;
}

/**
 * The rules the backend checks. Timings mirror the backend defaults
 * (PEEPING_YELLOW/RED etc. in backend/app/config/settings.py); change both together.
 */
export const RULES = [
  {
    id: "PEEPING",
    name: "Peeping",
    meaning: "Head turned towards a neighbour, compared with how the student usually sits",
    warnAfter: 1,
    violationAfter: 3,
  },
  {
    id: "HANDS_OFF_DESK",
    name: "Hands off desk",
    meaning: "A hand reaching sideways past the student's shoulders",
    warnAfter: 1,
    violationAfter: 3,
  },
  {
    id: "ITEM_EXCHANGE",
    name: "Item exchange",
    meaning: "A hand close to a neighbouring student's hand",
    warnAfter: 1,
    violationAfter: 3,
  },
] as const;
