import { Check, Circle } from "lucide-react";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import { PIPELINE_STAGES, STAGE_LABELS } from "./format";
import type { ProcessingStats } from "./useLiveSession";

export function PipelineStatusPanel({
  progress,
  currentStage,
  currentOperation,
  stats,
  streamUrl,
  streamConnected,
}: {
  progress: number;
  currentStage: string;
  currentOperation: string;
  stats: ProcessingStats;
  streamUrl: string;
  streamConnected: boolean;
}) {
  const stageIndex = PIPELINE_STAGES.indexOf(currentStage);
  const metrics = [
    ["Video FPS", stats.videoFps ? stats.videoFps.toFixed(1) : "—"],
    ["Processing FPS", stats.backendProcessingFps ? stats.backendProcessingFps.toFixed(1) : "—"],
    ["Latency", stats.processingLatencyMs ? `${Math.round(stats.processingLatencyMs)} ms` : "—"],
  ] as const;
  return (
    <div className="border border-border bg-background p-5">
      <div className="space-y-4">
        {PIPELINE_STAGES.map((stage, index) => {
          const isActive = stage === currentStage;
          const isComplete = stageIndex > index || currentStage === "COMPLETED" || progress >= 100;
          return (
            <div key={stage} className="flex items-center justify-between text-xs">
              <span
                className={cn(isComplete || isActive ? "text-foreground" : "text-muted-foreground")}
              >
                {STAGE_LABELS[stage] ?? stage}
              </span>
              {isComplete ? (
                <Check className="h-4 w-4 text-success" />
              ) : (
                <Circle
                  className={cn("h-3 w-3", isActive ? "animate-pulse text-primary" : "text-border")}
                />
              )}
            </div>
          );
        })}
      </div>
      <Progress value={progress} className="mt-8" />
      <div className="mt-3 flex justify-between text-[10px] uppercase tracking-[0.1em]">
        <span className="max-w-[180px] truncate text-muted-foreground">
          {currentOperation.length > 50 ? currentOperation.slice(0, 48) + "…" : currentOperation}
        </span>
        <span className="text-primary">{progress}%</span>
      </div>
      <dl className="mt-5 grid grid-cols-3 gap-2 border-t border-border pt-4">
        {metrics.map(([label, value]) => (
          <div key={label}>
            <dt className="text-[9px] uppercase tracking-[0.1em] text-muted-foreground">{label}</dt>
            <dd className="mt-1 text-xs font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      {streamUrl && (
        <div className="mt-5 flex items-center gap-2 border-t border-border pt-4 text-[10px] text-muted-foreground">
          <span
            className={cn(
              "h-2 w-2 rounded-full",
              streamConnected ? "animate-pulse bg-success" : "animate-pulse bg-primary",
            )}
          />
          <span className="uppercase tracking-[0.1em]">
            {streamConnected
              ? "Backend annotated stream connected"
              : "Connecting to annotated stream…"}
          </span>
        </div>
      )}
    </div>
  );
}
