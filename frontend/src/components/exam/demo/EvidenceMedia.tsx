import { cn } from "@/lib/utils";
import type { Violation } from "@/types/exam";
import { formatEventType } from "./format";

export function EvidenceMedia({
  violation,
  preview = false,
}: {
  violation: Violation;
  preview?: boolean;
}) {
  return violation.evidence.available && violation.evidence.videoUrl ? (
    <video
      src={violation.evidence.videoUrl}
      controls={!preview}
      muted={preview}
      autoPlay={!preview}
      loop={!preview}
      playsInline
      className="h-full w-full object-contain"
      aria-label={`Evidence for ${formatEventType(violation.type, violation.direction)}`}
    />
  ) : (
    <div className="grid h-full w-full place-items-center bg-background p-4 text-center text-xs text-muted-foreground">
      Evidence video is not available for this event.
    </div>
  );
}

export function EvidenceVideo({
  violation,
  className,
}: {
  violation: Violation;
  className?: string;
}) {
  return (
    <div className={cn("relative aspect-[4/3] overflow-hidden bg-background", className)}>
      <EvidenceMedia violation={violation} />
      <div className="absolute bottom-3 left-3 bg-background/80 px-3 py-2 text-[8px] uppercase backdrop-blur-md">
        Frame {violation.evidence.frameNumber} / {violation.evidence.timestamp}
      </div>
    </div>
  );
}
