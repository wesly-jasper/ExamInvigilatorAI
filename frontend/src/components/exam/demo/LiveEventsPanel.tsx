import { Activity, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { LiveLogEvent, LiveStudent } from "@/types/exam";
import { formatEventType } from "./format";
import { LifecycleBadge } from "./LifecycleBadge";

const eventCardTone = (status: string) => {
  switch (status.toLowerCase()) {
    case "candidate":
      return "border-amber-400/30 bg-amber-400/5";
    case "active":
      return "border-violation/30 bg-violation/5";
    default:
      return "border-border bg-background";
  }
};

export function LiveEventsPanel({
  liveStudents,
  liveEvents,
  onStop,
}: {
  liveStudents: LiveStudent[];
  liveEvents: LiveLogEvent[];
  onStop: () => void;
}) {
  return (
    <div className="mt-5 grid gap-5 xl:grid-cols-2">
      <section className="border border-border bg-background p-5" aria-live="polite">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <p className="eyebrow">Live detections</p>
            <h4 className="mt-2 text-lg font-semibold uppercase">Students in frame</h4>
          </div>
          <span className="border border-primary/40 px-2 py-1 text-[10px] uppercase text-primary">
            {liveStudents.length} tracked
          </span>
        </div>
        {liveStudents.length ? (
          <div className="max-h-64 space-y-2 overflow-y-auto">
            {liveStudents.map((student) => (
              <article
                key={student.trackId}
                className="grid grid-cols-[1fr_auto] gap-3 border border-border px-3 py-3 text-xs"
              >
                <div>
                  <p className="font-semibold uppercase">
                    Student #{student.trackId}{" "}
                    <span className="ml-2 text-[9px] font-normal text-muted-foreground">
                      {student.state}
                    </span>
                  </p>
                  <p className="mt-2 text-[10px] leading-5 text-muted-foreground">
                    Head {student.headDirection}
                    {student.headYaw !== null ? ` (${student.headYaw.toFixed(1)}°)` : ""} · Movement{" "}
                    {student.movementState}
                    <br />
                    Wrists L {student.leftWristStatus} / R {student.rightWristStatus}
                  </p>
                  {student.activeViolations.length > 0 && (
                    <p className="mt-2 text-[10px] font-semibold uppercase text-violation">
                      {student.activeViolations.map((type) => formatEventType(type)).join(" · ")}
                    </p>
                  )}
                </div>
                <span
                  className={cn(
                    "self-start border px-2 py-1 text-[9px] uppercase",
                    student.violationActive
                      ? "border-violation/50 text-violation"
                      : "border-success/40 text-success",
                  )}
                >
                  {student.violationActive ? "Review" : "Clear"}
                </span>
              </article>
            ))}
          </div>
        ) : (
          <div className="grid min-h-28 place-items-center border border-dashed border-border text-xs text-muted-foreground">
            Waiting for student tracks from the detector…
          </div>
        )}
        <p className="mt-3 text-[9px] leading-4 text-muted-foreground">
          Bounding boxes, head direction, wrist markers, and rule banners are drawn into the live
          annotated stream.
        </p>
      </section>
      <section className="border border-border bg-background p-5" aria-live="polite">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <p className="eyebrow">Live rule log</p>
            <h4 className="mt-2 text-lg font-semibold uppercase">Detection events</h4>
          </div>
          <Activity className="h-4 w-4 text-primary" />
        </div>
        {liveEvents.length ? (
          <div className="max-h-64 space-y-2 overflow-y-auto">
            {liveEvents.map((event) => (
              <article
                key={event.id}
                className={cn("border px-3 py-3", eventCardTone(event.status))}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="text-xs font-semibold uppercase">
                        {formatEventType(event.type, event.direction)}
                      </p>
                      <LifecycleBadge status={event.status} />
                    </div>
                    <p className="mt-1 text-[10px] text-muted-foreground">
                      Student #{event.studentId} · Frame {event.frameId.toLocaleString()}
                    </p>
                  </div>
                  <span className="shrink-0 text-[9px] text-muted-foreground">
                    {new Date(event.timestamp * 1000).toLocaleTimeString()}
                  </span>
                </div>
                <p className="mt-2 text-[10px] leading-4 text-muted-foreground">{event.reason}</p>
              </article>
            ))}
          </div>
        ) : (
          <div className="grid min-h-28 place-items-center border border-dashed border-border text-xs text-muted-foreground">
            No rule events reported yet. New backend events will appear here.
          </div>
        )}
        <div className="mt-4 flex justify-end">
          <Button size="sm" variant="outline" onClick={onStop}>
            <RotateCcw className="h-3 w-3" /> Stop analysis
          </Button>
        </div>
      </section>
    </div>
  );
}
