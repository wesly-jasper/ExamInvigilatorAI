import { apiUrl, readDirection, type HistoricalEvidence } from "@/lib/api";
import type { EvidenceStudentSnapshot, LiveLogEvent, Violation } from "@/types/exam";

export interface SessionFolder {
  sessionId: string;
  events: Violation[];
  latestTimestamp: number;
}

const timestampValue = (event: Violation) => event.evidence.timestampMs ?? 0;
const newestFirst = (a: Violation, b: Violation) => timestampValue(b) - timestampValue(a);

const readString = (value: unknown, fallback: string) =>
  typeof value === "string" || typeof value === "number" ? String(value) : fallback;

function readSnapshot(metadata: Record<string, unknown>): EvidenceStudentSnapshot | undefined {
  const snapshot = metadata["student_snapshot"];
  return snapshot && typeof snapshot === "object" && !Array.isArray(snapshot)
    ? (snapshot as EvidenceStudentSnapshot)
    : undefined;
}

export function liveEventToViolation(event: LiveLogEvent): Violation {
  const timestampMs = Number.isFinite(event.timestamp) ? event.timestamp * 1000 : null;
  return {
    id: event.id,
    type: event.type,
    status: event.status,
    escalated: event.escalated,
    ...(event.direction ? { direction: event.direction } : {}),
    studentId: String(event.studentId),
    sessionId: "Current session",
    reason: event.reason,
    confidence: Number(event.confidence) * 100,
    detectionId: event.id,
    origin: "live",
    evidence: {
      frameNumber: String(event.frameId),
      timestamp: timestampMs == null ? "Just detected" : new Date(timestampMs).toLocaleString(),
      timestampMs,
      videoUrl: "",
      mediaType: "video",
      available: false,
    },
  };
}

/** Disk-only evidence: metadata is optional and embedded; there is no metadata endpoint. */
export function historyToViolation(history: HistoricalEvidence): Violation {
  const metadata = history.metadata ?? {};
  const videoUrl = history.video_url ? apiUrl(history.video_url) : "";
  const parsed = history.created_at ? Date.parse(history.created_at) : NaN;
  const timestampMs = Number.isFinite(parsed) ? parsed : null;
  const direction = readDirection(
    metadata,
    metadata["evidence"] as Record<string, unknown> | undefined,
    metadata["supporting_features"] as Record<string, unknown> | undefined,
  );
  const snapshot = readSnapshot(metadata);
  return {
    id: history.event_id,
    type: readString(metadata["event_type"] ?? metadata["rule_id"], "HISTORICAL_EVIDENCE"),
    status: readString(metadata["status"], "ended"),
    ...(direction ? { direction } : {}),
    studentId: readString(metadata["student_id"], "Unknown"),
    sessionId: history.session_id,
    reason: readString(metadata["reason"], "Previously saved evidence"),
    confidence: null,
    detectionId: history.event_id,
    origin: "historical",
    ...(snapshot ? { snapshot } : {}),
    evidence: {
      frameNumber: readString(metadata["frame_number"], "—"),
      timestamp: timestampMs == null ? "Historical record" : new Date(timestampMs).toLocaleString(),
      timestampMs,
      videoUrl,
      mediaType: "video",
      available: history.video_exists && Boolean(videoUrl),
    },
  };
}

/** Whether the library has anything to show for this event (clip, metadata or snapshot). */
export const canOpenEvidence = (event: Violation) =>
  event.evidence.available || Boolean(event.evidence.metadataUrl) || Boolean(event.snapshot);

export function buildLibrary(
  persisted: Violation[],
  history: HistoricalEvidence[],
  liveEvents: LiveLogEvent[],
) {
  const liveById = new Map(liveEvents.map((event) => [event.id, event]));
  const persistedIds = new Set(persisted.map((event) => event.id));

  // Current session: persisted records (they carry clip URLs) with the fresher live
  // lifecycle status, plus live incidents not persisted yet.
  const currentSessionItems: Violation[] = [
    ...liveEvents.filter((event) => !persistedIds.has(event.id)).map(liveEventToViolation),
    ...persisted.flatMap((event) => {
      const live = liveById.get(event.id);
      return live
        ? [{ ...event, status: live.status, escalated: live.escalated || Boolean(event.escalated) }]
        : [];
    }),
  ].sort(newestFirst);

  const knownIds = new Set([...persistedIds, ...liveById.keys()]);
  const savedEvidenceItems: Violation[] = [
    ...persisted.filter((event) => !liveById.has(event.id)),
    ...history.filter((item) => !knownIds.has(item.event_id)).map(historyToViolation),
  ].sort(newestFirst);

  const folders = new Map<string, Violation[]>();
  for (const event of savedEvidenceItems) {
    const sessionId = event.sessionId || "unknown-session";
    const folder = folders.get(sessionId) ?? [];
    folder.push(event);
    folders.set(sessionId, folder);
  }
  const savedFolders: SessionFolder[] = Array.from(folders, ([sessionId, events]) => ({
    sessionId,
    events,
    latestTimestamp: Math.max(...events.map(timestampValue)),
  })).sort((a, b) => b.latestTimestamp - a.latestTimestamp);

  return { currentSessionItems, savedFolders };
}
