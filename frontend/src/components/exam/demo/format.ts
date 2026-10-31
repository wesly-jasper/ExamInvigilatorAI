/** Pipeline stage display names mapped from backend stage codes. */
export const STAGE_LABELS: Record<string, string> = {
  UPLOADING: "Uploading video",
  STARTING: "Initializing",
  RUNNING: "Analyzing exam video",
  COMPLETED: "Complete",
  FAILED: "Failed",
  QUEUED: "Queued",
};

/** Stage ordering for the progress list. */
export const PIPELINE_STAGES = ["UPLOADING", "STARTING", "RUNNING", "COMPLETED"];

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
  confidence == null ? "Not provided" : `${confidence.toFixed(1)}%`;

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

/** Incident lifecycle: candidate = Warning (yellow), active = Violation (red), ended. */
export function lifecycleLabel(status: string) {
  switch (status.toLowerCase()) {
    case "candidate":
      return "Warning";
    case "active":
      return "Violation";
    case "ended":
      return "Ended";
    default:
      return status ? status.replaceAll("_", " ") : "Unknown";
  }
}

export function lifecycleTone(status: string) {
  switch (status.toLowerCase()) {
    case "candidate":
      return "border-amber-400/50 bg-amber-400/10 text-amber-400";
    case "active":
      return "border-violation/50 bg-violation/10 text-violation";
    default:
      return "border-border bg-background text-muted-foreground";
  }
}
