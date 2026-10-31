import { useState } from "react";
import { Play, RotateCcw, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { LiveLogEvent, LiveStudent, UploadedMedia } from "@/types/exam";
import { LiveEventsPanel } from "./LiveEventsPanel";
import { LiveStreamPanel } from "./LiveStreamPanel";
import { PipelineStatusPanel } from "./PipelineStatusPanel";
import type { ProcessingStats } from "./useLiveSession";

/** Live exam session state while the backend analyzes the video. */
export function ProcessingView({
  media,
  progress,
  currentStage,
  currentOperation,
  stats,
  streamUrl,
  liveStudents,
  liveEvents,
  error,
  onRetry,
  onCancel,
}: {
  media: UploadedMedia | null;
  progress: number;
  currentStage: string;
  currentOperation: string;
  stats: ProcessingStats;
  streamUrl: string;
  liveStudents: LiveStudent[];
  liveEvents: LiveLogEvent[];
  error: string;
  onRetry: () => void;
  onCancel: () => void;
}) {
  const [streamConnected, setStreamConnected] = useState(false);
  return (
    <div className="animate-fade-in">
      <div className="mb-8 text-center">
        <p className="eyebrow justify-center">Processing / Live</p>
        <h3 className="mt-3 text-3xl font-semibold uppercase">
          {error ? "Analysis failed" : "Analyzing media"}
        </h3>
        <p className="mt-2 text-xs text-muted-foreground">{error ? error : currentOperation}</p>
      </div>
      {error ? (
        <div className="flex flex-col items-center gap-5 py-12">
          <XCircle className="h-16 w-16 text-violation" />
          <p className="max-w-md text-center text-sm text-muted-foreground">{error}</p>
          <div className="flex gap-3">
            <Button variant="outline" onClick={onCancel}>
              <RotateCcw className="h-4 w-4" /> Start over
            </Button>
            <Button onClick={onRetry}>
              <Play className="h-4 w-4" /> Retry
            </Button>
          </div>
        </div>
      ) : (
        <>
          <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
            <LiveStreamPanel
              media={media}
              streamUrl={streamUrl}
              currentStage={currentStage}
              onConnectedChange={setStreamConnected}
            />
            <PipelineStatusPanel
              progress={progress}
              currentStage={currentStage}
              currentOperation={currentOperation}
              stats={stats}
              streamUrl={streamUrl}
              streamConnected={streamConnected}
            />
          </div>
          <LiveEventsPanel liveStudents={liveStudents} liveEvents={liveEvents} onStop={onCancel} />
        </>
      )}
    </div>
  );
}
