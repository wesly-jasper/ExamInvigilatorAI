import { useRef, useState } from "react";
import { ArrowLeft, ChevronRight, Eye, Folder, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { fetchEvidenceMetadata } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { EvidenceStudentSnapshot, LiveLogEvent, Violation } from "@/types/exam";
import { EvidenceDetailPanel } from "./EvidenceDetailPanel";
import { formatEventType } from "./format";
import { LifecycleBadge } from "./LifecycleBadge";
import { canOpenEvidence } from "./libraryModel";
import { useEvidenceLibrary } from "./useEvidenceLibrary";

type EvidenceSource = "current" | "saved";

const SOURCES: ReadonlyArray<readonly [EvidenceSource, string]> = [
  ["current", "Current Session"],
  ["saved", "Saved Evidence"],
];

// Only incidents that escalated to a violation get a clip; it is written once they end.
const reachedViolation = (event: Violation) => event.escalated !== false;

const clipLabel = (event: Violation) => {
  if (event.evidence.available) return "Clip saved";
  if (!reachedViolation(event)) return "Warning · no clip";
  if (event.status.toLowerCase() === "active") return "Recording";
  return event.origin === "historical" ? "No clip" : "Saving clip";
};

export function EvidenceLibrary({
  liveEvents,
  sessionRunning,
  completedSessionId,
}: {
  liveEvents: LiveLogEvent[];
  sessionRunning: boolean;
  completedSessionId: string | null;
}) {
  const { currentSessionItems, savedFolders, loading, error, refresh, ensureHistory } =
    useEvidenceLibrary({ liveEvents, sessionRunning, completedSessionId });
  const [activeSource, setActiveSource] = useState<EvidenceSource>("current");
  const [selectedSavedSessionId, setSelectedSavedSessionId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [studentSnapshot, setStudentSnapshot] = useState<EvidenceStudentSnapshot | null>(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [detailsError, setDetailsError] = useState("");
  const detailsRequestId = useRef(0);

  const visibleItems =
    activeSource === "current"
      ? currentSessionItems
      : selectedSavedSessionId
        ? (savedFolders.find((folder) => folder.sessionId === selectedSavedSessionId)?.events ?? [])
        : [];
  const selected = visibleItems.find((event) => event.id === selectedId);
  const showSavedFolders = activeSource === "saved" && selectedSavedSessionId === null;

  const resetSelection = () => {
    detailsRequestId.current += 1;
    setSelectedId("");
    setStudentSnapshot(null);
    setDetailsError("");
    setDetailsLoading(false);
  };

  const openEvidence = async (event: Violation) => {
    const requestId = ++detailsRequestId.current;
    setSelectedId(event.id);
    setDetailsError("");
    // Historical records embed their snapshot; records without a metadata endpoint
    // (e.g. disk-only clips) still open so the video can be watched.
    if (event.snapshot || !event.evidence.metadataUrl) {
      setStudentSnapshot(event.snapshot ?? null);
      setDetailsLoading(false);
      return;
    }
    setStudentSnapshot(null);
    setDetailsLoading(true);
    try {
      const metadata = await fetchEvidenceMetadata(event.id);
      if (requestId === detailsRequestId.current)
        setStudentSnapshot(metadata.student_snapshot ?? null);
    } catch (err) {
      if (requestId === detailsRequestId.current)
        setDetailsError(
          err instanceof Error ? err.message : "Could not load saved detection details.",
        );
    } finally {
      if (requestId === detailsRequestId.current) setDetailsLoading(false);
    }
  };

  return (
    <section id="evidence-library" className="mt-16 border border-border bg-surface/60 p-4 md:p-6">
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="eyebrow">Live detections + saved records</p>
          <h3 className="mt-2 text-2xl font-semibold uppercase">Evidence library</h3>
          <p className="mt-2 max-w-2xl text-xs leading-5 text-muted-foreground">
            New detections appear as soon as the backend reports them. Saved records and historical
            evidence remain available across sessions.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => void refresh()} disabled={loading}>
          <RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} />
          Refresh
        </Button>
      </div>
      <div className="mb-4 flex flex-wrap gap-2" role="tablist" aria-label="Evidence source">
        {SOURCES.map(([source, label]) => (
          <Button
            key={source}
            type="button"
            size="sm"
            variant={activeSource === source ? "default" : "outline"}
            role="tab"
            aria-selected={activeSource === source}
            onClick={() => {
              setActiveSource(source);
              setSelectedSavedSessionId(null);
              resetSelection();
              if (source === "saved") ensureHistory();
            }}
          >
            {label}
          </Button>
        ))}
      </div>
      {showSavedFolders && (
        <div className="space-y-2">
          <div className="mb-3 flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wider">Exam session folders</h4>
            <span className="text-xs text-muted-foreground">{savedFolders.length} folders</span>
          </div>
          {savedFolders.length === 0 ? (
            <p className="border border-dashed border-border p-5 text-xs text-muted-foreground">
              {loading ? "Loading saved evidence…" : "No saved evidence folders found yet."}
            </p>
          ) : (
            savedFolders.map((folder) => (
              <button
                key={folder.sessionId}
                type="button"
                onClick={() => {
                  setSelectedSavedSessionId(folder.sessionId);
                  resetSelection();
                }}
                className="flex w-full items-center justify-between gap-4 border border-border bg-background p-4 text-left transition-colors hover:border-primary"
              >
                <span className="flex min-w-0 items-center gap-3">
                  <Folder className="h-4 w-4 shrink-0 text-primary" aria-hidden />
                  <span className="min-w-0">
                    <span className="block truncate text-sm font-semibold">{folder.sessionId}</span>
                    <span className="mt-1 block text-xs text-muted-foreground">
                      {folder.events.length} evidence event(s)
                    </span>
                  </span>
                </span>
                <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                  {folder.latestTimestamp
                    ? new Date(folder.latestTimestamp).toLocaleString()
                    : "Date unavailable"}
                  <ChevronRight className="h-3.5 w-3.5" aria-hidden />
                </span>
              </button>
            ))
          )}
        </div>
      )}
      {activeSource === "saved" && selectedSavedSessionId && (
        <Button
          variant="outline"
          size="sm"
          className="mb-4"
          onClick={() => {
            setSelectedSavedSessionId(null);
            resetSelection();
          }}
        >
          <ArrowLeft className="h-3.5 w-3.5" /> Back to folders
        </Button>
      )}
      {error ? (
        <p className="mt-4 border border-violation/40 bg-violation/5 p-4 text-xs text-violation">
          {error}
        </p>
      ) : showSavedFolders ? null : loading && !visibleItems.length ? (
        <p className="border border-border p-5 text-xs text-muted-foreground">
          Loading saved events and evidence…
        </p>
      ) : !visibleItems.length ? (
        <p className="border border-dashed border-border p-5 text-xs text-muted-foreground">
          No malpractice has been detected or saved yet. New backend detections will appear here
          automatically.
        </p>
      ) : (
        <div className="grid gap-4 lg:grid-cols-[minmax(260px,.75fr)_minmax(0,1.25fr)]">
          <div className="max-h-[440px] space-y-2 overflow-y-auto pr-1">
            {visibleItems.map((event) => (
              <article
                key={event.id}
                className={cn(
                  "border p-3 transition-colors",
                  selected?.id === event.id
                    ? "border-primary bg-primary/5"
                    : "border-border bg-background",
                )}
              >
                <div className="flex items-start justify-between gap-3">
                  <span className="text-xs font-semibold uppercase">
                    Student #{event.studentId}
                  </span>
                  <span
                    className={cn(
                      "shrink-0 text-[9px] uppercase",
                      event.evidence.available ? "text-success" : "text-muted-foreground",
                    )}
                  >
                    {clipLabel(event)}
                  </span>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-2">
                  <LifecycleBadge status={event.status} />
                  <p className="text-[10px] text-muted-foreground">
                    {event.evidence.timestamp} · {formatEventType(event.type, event.direction)}
                  </p>
                </div>
                <Button
                  className="mt-3"
                  size="sm"
                  variant={selected?.id === event.id ? "default" : "outline"}
                  disabled={!canOpenEvidence(event)}
                  onClick={() => void openEvidence(event)}
                >
                  <Eye className="h-3.5 w-3.5" /> View evidence
                </Button>
              </article>
            ))}
          </div>
          {selected && (
            <EvidenceDetailPanel
              selected={selected}
              snapshot={studentSnapshot}
              loading={detailsLoading}
              error={detailsError}
            />
          )}
        </div>
      )}
    </section>
  );
}
