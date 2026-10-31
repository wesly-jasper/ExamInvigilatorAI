import type { EvidenceStudentSnapshot, Violation } from "@/types/exam";
import { formatEventType } from "./format";
import { LifecycleBadge } from "./LifecycleBadge";

const friendly = (value: string | null | undefined, fallback = "UNKNOWN") =>
  value ? value.replaceAll("_", " ").toUpperCase() : fallback;

export function EvidenceDetailPanel({
  selected,
  snapshot,
  loading,
  error,
}: {
  selected: Violation;
  snapshot: EvidenceStudentSnapshot | null;
  loading: boolean;
  error: string;
}) {
  const eventLabel = formatEventType(selected.type, selected.direction);
  return (
    <div className="min-w-0 border border-border bg-background">
      <div className="border-b border-border p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-sm font-semibold uppercase">
            Student #{snapshot?.student_id ?? selected.studentId}{" "}
            {snapshot?.state ? friendly(snapshot.state, "").toLowerCase() : "details"}
          </p>
          <LifecycleBadge status={selected.status} />
        </div>
        <p className="mt-2 text-xs leading-6 text-muted-foreground">
          Head {friendly(snapshot?.head_direction)} (
          {typeof snapshot?.head_yaw === "number" ? snapshot.head_yaw.toFixed(1) : "0.0"}°) ·
          Movement {friendly(snapshot?.movement_state, "UNAVAILABLE").toLowerCase()}
          <br />
          Wrists L {friendly(snapshot?.left_wrist_status)} / R{" "}
          {friendly(snapshot?.right_wrist_status)}
        </p>
        {loading && (
          <p className="mt-2 text-[10px] text-muted-foreground">Loading saved detection details…</p>
        )}
        {error && <p className="mt-2 text-[10px] text-violation">{error}</p>}
        {snapshot && (
          <p className="mt-2 text-[10px] font-semibold uppercase leading-5 text-violation">
            {snapshot.active_violations?.length
              ? snapshot.active_violations.map((type) => formatEventType(type)).join(" · ")
              : eventLabel}
          </p>
        )}
        {!loading && !error && !snapshot && (
          <p className="mt-2 text-[10px] text-muted-foreground">
            Detailed tracking data was not saved for this record. Event: {eventLabel}.
          </p>
        )}
        <p className="mt-2 text-[9px] text-muted-foreground">
          Event {selected.id} · Frame {selected.evidence.frameNumber} ·{" "}
          {selected.evidence.timestamp}
        </p>
      </div>
      <div className="grid min-h-[230px] place-items-center bg-black">
        {selected.evidence.available && selected.evidence.videoUrl ? (
          <video
            key={`${selected.id}:${selected.evidence.videoUrl}`}
            src={selected.evidence.videoUrl}
            controls
            playsInline
            preload="metadata"
            onError={(event) => {
              const video = event.currentTarget;
              console.error("Evidence video failed to load", {
                src: video.currentSrc || video.src,
                errorCode: video.error?.code,
                errorMessage: video.error?.message,
              });
            }}
            className="max-h-[430px] w-full object-contain"
            aria-label={`Evidence clip for ${eventLabel}`}
          />
        ) : (
          <p className="px-6 py-12 text-center text-xs text-muted-foreground">
            This event is saved, but its evidence clip is not available yet.
          </p>
        )}
      </div>
    </div>
  );
}
