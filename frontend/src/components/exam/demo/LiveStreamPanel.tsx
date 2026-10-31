import { useEffect, useState } from "react";
import { Loader2, Maximize2 } from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { UploadedMedia } from "@/types/exam";
import { STAGE_LABELS } from "./format";

/**
 * Live annotated MJPEG stream. Exactly one <img> is mounted at a time (inline or in
 * the full-view dialog), so the backend serves a single stream connection.
 */
export function LiveStreamPanel({
  media,
  streamUrl,
  currentStage,
  onConnectedChange,
}: {
  media: UploadedMedia | null;
  streamUrl: string;
  currentStage: string;
  onConnectedChange: (connected: boolean) => void;
}) {
  const [streamConnected, setStreamConnected] = useState(false);
  const [videoExpanded, setVideoExpanded] = useState(false);

  useEffect(() => {
    setStreamConnected(false);
    setVideoExpanded(false);
  }, [streamUrl]);

  useEffect(() => {
    onConnectedChange(streamConnected);
  }, [onConnectedChange, streamConnected]);

  const streamImage = (className: string, alt: string) => (
    <img
      src={streamUrl}
      alt={alt}
      onLoad={() => setStreamConnected(true)}
      onError={() => setStreamConnected(false)}
      className={className}
    />
  );

  return (
    <div className="relative overflow-hidden border border-border bg-black">
      <button
        type="button"
        className="group relative block aspect-video w-full cursor-zoom-in bg-black focus:outline-none focus:ring-2 focus:ring-primary focus:ring-inset"
        onClick={() => streamUrl && setVideoExpanded(true)}
        disabled={!streamUrl}
        aria-label={streamUrl ? "Open live exam video in full view" : "Waiting for live exam video"}
      >
        {streamUrl ? (
          videoExpanded ? (
            <span className="grid h-full w-full place-items-center text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
              Showing in full view
            </span>
          ) : (
            streamImage("h-full w-full object-contain", "Live backend annotated exam stream")
          )
        ) : (
          <video
            src={media?.url}
            autoPlay
            muted
            loop
            playsInline
            className="h-full w-full object-contain"
          />
        )}
        {streamUrl && !videoExpanded && (
          <div className="pointer-events-none absolute inset-0 flex items-end justify-end bg-gradient-to-t from-black/50 via-transparent to-transparent p-3 opacity-100 transition-opacity md:opacity-0 md:group-hover:opacity-100">
            <span className="flex items-center gap-2 border border-white/20 bg-black/70 px-3 py-2 text-[9px] font-semibold uppercase tracking-[0.12em] text-white backdrop-blur-md">
              <Maximize2 className="h-3.5 w-3.5" />
              Touch / click to enlarge
            </span>
          </div>
        )}
        <div className="absolute bottom-3 left-3 flex items-center gap-2 border border-border bg-background/80 px-3 py-2 backdrop-blur-md">
          <Loader2 className="h-3 w-3 animate-spin text-primary" />
          <span className="text-[9px] uppercase tracking-[0.1em] text-muted-foreground">
            {STAGE_LABELS[currentStage] ?? currentStage}
          </span>
        </div>
      </button>
      <div className="flex items-center justify-between gap-3 border-t border-border bg-background px-3 py-2">
        <p className="truncate text-[9px] uppercase tracking-[0.1em] text-muted-foreground">
          {streamConnected
            ? "Live annotated video"
            : streamUrl
              ? "Connecting to live video…"
              : "Preparing video…"}
        </p>
        {streamUrl && (
          <button
            type="button"
            onClick={() => setVideoExpanded(true)}
            className="shrink-0 text-[9px] font-semibold uppercase tracking-[0.1em] text-primary hover:underline"
          >
            Full view
          </button>
        )}
      </div>
      <Dialog open={videoExpanded} onOpenChange={setVideoExpanded}>
        <DialogContent className="h-[92vh] w-[96vw] max-w-[1600px] border-border bg-black p-2 sm:p-3">
          <DialogHeader className="sr-only">
            <DialogTitle>Live exam video</DialogTitle>
            <DialogDescription>
              Full-size live annotated exam video from the backend.
            </DialogDescription>
          </DialogHeader>
          <div className="flex h-full min-h-0 items-center justify-center overflow-hidden bg-black">
            {streamUrl &&
              streamImage(
                "max-h-full max-w-full object-contain",
                "Full-size live backend annotated exam stream",
              )}
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
