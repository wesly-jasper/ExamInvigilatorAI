import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { AnalysisResult, Violation } from "@/types/exam";
import { EvidenceMedia } from "./EvidenceMedia";
import { formatConfidence, formatEventType } from "./format";
import { LifecycleBadge } from "./LifecycleBadge";

const eventStartSeconds = (violation: Violation, fps: number | undefined) => {
  const frame = Number(violation.evidence.frameNumber);
  return Number.isFinite(frame) && fps && fps > 0 ? frame / fps : null;
};

/** Processed session video with an event timeline and the list of exam-rule events. */
export function ResultsView({
  result,
  selected,
  onSelect,
  onEventReached,
  onReset,
}: {
  result: AnalysisResult;
  selected: Violation;
  onSelect: (id: string) => void;
  onEventReached: (id: string) => void;
  onReset: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const lastTriggeredEvent = useRef("");
  const [playhead, setPlayhead] = useState(0);
  const [duration, setDuration] = useState(0);
  const eventSeconds = useCallback(
    (violation: Violation) => eventStartSeconds(violation, result.videoFps),
    [result.videoFps],
  );

  useEffect(() => {
    const activeEvent = result.violations.find((violation) => {
      const start = eventSeconds(violation);
      if (start == null) return false;
      const endFrame = Number(violation.evidence.frameEndNumber);
      const end =
        Number.isFinite(endFrame) && result.videoFps ? endFrame / result.videoFps : start + 2;
      return playhead >= start && playhead <= Math.max(start + 0.5, end);
    });
    if (!activeEvent) {
      lastTriggeredEvent.current = "";
      return;
    }
    if (activeEvent.id !== lastTriggeredEvent.current) {
      lastTriggeredEvent.current = activeEvent.id;
      onSelect(activeEvent.id);
      if (activeEvent.evidence.available) {
        videoRef.current?.pause();
        onEventReached(activeEvent.id);
      }
    }
  }, [eventSeconds, onEventReached, onSelect, playhead, result.violations, result.videoFps]);

  const seekToEvent = (violation: Violation) => {
    const time = eventSeconds(violation);
    onSelect(violation.id);
    if (time != null && videoRef.current) {
      videoRef.current.currentTime = time;
      void videoRef.current.play();
    }
  };

  return (
    <div className="animate-fade-in">
      <div className="mb-6 grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4">
        <div>
          <p className="eyebrow">Analysis complete</p>
          <h3 className="mt-2 text-2xl font-semibold uppercase md:text-4xl">Exam event results</h3>
          {result.totalFrames !== undefined && (
            <p className="mt-1 text-[10px] text-muted-foreground">
              {result.totalFrames} frames processed · {result.violations.length} persisted events
            </p>
          )}
        </div>
        <Button variant="outline" size="sm" onClick={onReset}>
          <RotateCcw /> New analysis
        </Button>
      </div>
      <div className="mb-5 inline-flex items-center gap-2 border border-violation/50 bg-violation/10 px-3 py-2 text-[10px] font-semibold uppercase text-violation">
        <AlertTriangle className="h-4 w-4" />
        {result.violations.length} exam-rule events
      </div>
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.55fr)_minmax(300px,.65fr)]">
        <div>
          <SessionVideo
            result={result}
            selected={selected}
            videoRef={videoRef}
            playhead={playhead}
            duration={duration}
            onPlayheadChange={setPlayhead}
            onDurationChange={setDuration}
            onSeekToEvent={seekToEvent}
          />
          {result.violations.length > 1 && (
            <div className="mt-3 grid grid-cols-4 gap-2">
              {result.violations.map((violation, index) => (
                <button
                  key={violation.id}
                  onClick={() => onSelect(violation.id)}
                  className={cn(
                    "relative aspect-video overflow-hidden border",
                    selected.id === violation.id
                      ? "border-primary"
                      : "border-border opacity-60 hover:opacity-100",
                  )}
                >
                  <EvidenceMedia violation={violation} preview />
                  <span className="absolute bottom-1 right-1 bg-background/80 px-1 text-[8px]">
                    0{index + 1}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="border border-border bg-background p-4">
          <p className="mb-4 text-[10px] font-semibold uppercase tracking-[.14em] text-muted-foreground">
            Exam-rule events
          </p>
          <div className="space-y-2">
            {result.violations.map((violation) => (
              <button
                key={violation.id}
                onClick={() => seekToEvent(violation)}
                className={cn(
                  "w-full border p-4 text-left transition-colors",
                  selected.id === violation.id
                    ? "border-violation bg-violation/5"
                    : "border-border hover:border-muted-foreground",
                )}
              >
                <div className="flex items-start gap-3">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-violation" />
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="text-xs font-semibold uppercase">
                        {formatEventType(violation.type, violation.direction)}
                      </p>
                      <LifecycleBadge status={violation.status} />
                    </div>
                    <p className="mt-2 text-[10px] leading-5 text-muted-foreground">
                      Student #{violation.studentId} · Confidence{" "}
                      {formatConfidence(violation.confidence)}
                      <br />
                      Frame {violation.evidence.frameNumber} · {violation.evidence.timestamp}
                    </p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function SessionVideo({
  result,
  selected,
  videoRef,
  playhead,
  duration,
  onPlayheadChange,
  onDurationChange,
  onSeekToEvent,
}: {
  result: AnalysisResult;
  selected: Violation;
  videoRef: RefObject<HTMLVideoElement | null>;
  playhead: number;
  duration: number;
  onPlayheadChange: (time: number) => void;
  onDurationChange: (duration: number) => void;
  onSeekToEvent: (violation: Violation) => void;
}) {
  return (
    <div>
      <div className="relative aspect-[16/10] overflow-hidden border border-border bg-background">
        <video
          ref={videoRef}
          src={result.sourceUrl}
          controls
          autoPlay
          muted
          playsInline
          preload="metadata"
          onTimeUpdate={(event) => onPlayheadChange(event.currentTarget.currentTime)}
          onLoadedMetadata={(event) => onDurationChange(event.currentTarget.duration)}
          className="h-full w-full object-contain"
          aria-label="Backend-processed annotated exam video"
        />
        {result.detections.map((detection) => (
          <div
            key={detection.id}
            style={{
              left: `${detection.box.left}%`,
              top: `${detection.box.top}%`,
              width: `${detection.box.width}%`,
              height: `${detection.box.height}%`,
            }}
            className={cn(
              "absolute border transition-all duration-300",
              detection.kind === "event" ? "border-violation" : "border-primary",
              detection.id === selected.detectionId
                ? "z-20 border-2 shadow-[0_0_18px_color-mix(in_oklab,var(--violation)_55%,transparent)]"
                : "opacity-70",
            )}
          >
            <span
              className={cn(
                "absolute -top-5 left-[-1px] whitespace-nowrap px-1.5 py-1 text-[8px] font-bold uppercase",
                detection.kind === "event"
                  ? "bg-violation text-violation-foreground"
                  : "bg-primary text-primary-foreground",
              )}
            >
              {detection.label}
            </span>
          </div>
        ))}
        <div className="absolute bottom-3 left-3 border border-border bg-background/70 px-3 py-2 backdrop-blur-md">
          <p className="text-[8px] uppercase text-muted-foreground">
            Report {result.id} / Frame {selected.evidence.frameNumber} · {playhead.toFixed(1)}s
          </p>
        </div>
      </div>
      <div
        className="relative mt-2 h-8 border-y border-border bg-background"
        aria-label="Malpractice event timeline"
      >
        <div className="absolute inset-x-2 top-1/2 h-px -translate-y-1/2 bg-muted-foreground/40" />
        {result.violations.map((violation) => {
          const time = eventStartSeconds(violation, result.videoFps);
          if (time == null) return null;
          const position = duration > 0 ? Math.min(100, Math.max(0, (time / duration) * 100)) : 0;
          const label = formatEventType(violation.type, violation.direction);
          return (
            <button
              key={violation.id}
              type="button"
              title={`${label} · ${time.toFixed(1)}s`}
              onClick={() => onSeekToEvent(violation)}
              style={{ left: `${position}%` }}
              className="absolute top-1/2 z-10 h-4 w-2 -translate-x-1/2 -translate-y-1/2 rounded-sm bg-violation ring-2 ring-background"
              aria-label={`Seek to ${label} at ${time.toFixed(1)} seconds`}
            />
          );
        })}
        {duration > 0 && (
          <div className="absolute inset-x-2 -bottom-5 flex justify-between text-[8px] text-muted-foreground">
            <span>{playhead.toFixed(1)}s</span>
            <span>{duration.toFixed(1)}s</span>
          </div>
        )}
      </div>
      {result.violations.length > 0 && (
        <p className="mt-6 text-[9px] uppercase tracking-wide text-muted-foreground">
          Red timeline markers are malpractice events. Playback opens the matching evidence clip
          when it reaches an event.
        </p>
      )}
    </div>
  );
}
