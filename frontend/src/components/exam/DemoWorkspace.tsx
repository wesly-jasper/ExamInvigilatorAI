import { useCallback, useState } from "react";
import { CheckCircle2, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useBackendStatus } from "@/hooks/use-backend-status";
import { useExamSamples } from "@/hooks/use-exam-samples";
import { cn } from "@/lib/utils";
import { EvidenceLibrary } from "./demo/EvidenceLibrary";
import { EvidenceVideo } from "./demo/EvidenceMedia";
import { EvidenceReviewPanel } from "./demo/EvidenceReviewPanel";
import { MediaPicker } from "./demo/MediaPicker";
import { ProcessingView } from "./demo/ProcessingView";
import { ResultsView } from "./demo/ResultsView";
import { useLiveSession } from "./demo/useLiveSession";
import { ViolationReport } from "./demo/ViolationReport";

export function DemoWorkspace() {
  const { state: backendState } = useBackendStatus();
  const { samples, loading: samplesLoading, error: samplesError } = useExamSamples();
  const session = useLiveSession();
  const { result, phase, liveEvents, clear } = session;
  const [selectedId, setSelectedId] = useState("");
  const [modalOpen, setModalOpen] = useState(false);
  const selected =
    result?.violations.find((item) => item.id === selectedId) ?? result?.violations[0];
  const isBackendAvailable = backendState === "online";

  const selectEvent = useCallback((id: string) => setSelectedId(id), []);
  const openEvent = useCallback((id: string) => {
    setSelectedId(id);
    setModalOpen(true);
  }, []);
  const reset = useCallback(() => {
    setSelectedId("");
    void clear();
  }, [clear]);

  const library = (
    <EvidenceLibrary
      liveEvents={liveEvents}
      sessionRunning={session.sessionRunning}
      completedSessionId={result?.id ?? null}
    />
  );

  if (result && !selected && phase === "results") {
    // Report completed but no violations found.
    return (
      <section id="demo" className="section-shell">
        <div data-reveal className="section-heading">
          <p className="eyebrow">Interactive prototype 04</p>
          <h2>Try the demo.</h2>
        </div>
        <div className="mt-12 flex flex-col items-center gap-6 border border-border bg-surface/70 p-12 text-center">
          <CheckCircle2 className="h-16 w-16 text-success" />
          <h3 className="text-2xl font-semibold uppercase">No events detected</h3>
          <p className="max-w-md text-sm text-muted-foreground">
            The analysis completed and the backend returned no exam-rule events for this video.
          </p>
          <video
            src={result.sourceUrl}
            controls
            autoPlay
            muted
            playsInline
            preload="metadata"
            className="mt-2 aspect-video w-full max-w-4xl border border-border bg-black object-contain"
            aria-label="Backend-processed exam video"
          />
          <Button variant="outline" onClick={reset}>
            <RotateCcw className="h-4 w-4" /> New analysis
          </Button>
        </div>
        {library}
      </section>
    );
  }

  const downloadEvidence = () => {
    if (!selected?.evidence.available || !selected.evidence.videoUrl) return;
    const anchor = document.createElement("a");
    anchor.href = selected.evidence.videoUrl;
    anchor.download = `exam-evidence-${selected.id}.mp4`;
    anchor.click();
  };

  return (
    <section id="demo" className="section-shell">
      <div data-reveal className="section-heading">
        <p className="eyebrow">Interactive prototype 04</p>
        <h2>Try the demo.</h2>
        <p>
          Choose an exam video to run the connected student tracking and exam-rule analysis
          pipeline.
        </p>
      </div>
      <div className="mt-12 min-h-[620px] border border-border bg-surface/70 p-4 shadow-2xl md:p-7">
        <div className="mb-6 flex items-center justify-between border-b border-border pb-4">
          <div className="flex items-center gap-3">
            <span
              className={cn(
                "h-2 w-2",
                isBackendAvailable ? "bg-success" : "animate-pulse bg-violation",
              )}
            />
            <span className="text-[10px] uppercase tracking-[0.15em]">
              Exam Invigilation / Analysis console
            </span>
          </div>
          <span className="text-[9px] uppercase text-muted-foreground">
            {isBackendAvailable ? "Backend connected" : "Backend offline"}
          </span>
        </div>
        {phase === "upload" && (
          <MediaPicker
            media={session.media}
            error={session.mediaError}
            samples={samples}
            samplesLoading={samplesLoading}
            samplesError={samplesError}
            backendAvailable={isBackendAvailable}
            maxUploadBytes={session.maxUploadBytes}
            onSelectFile={session.selectFile}
            onSelectSample={session.selectSample}
            onClear={reset}
            onStart={session.start}
          />
        )}
        {phase === "processing" && (
          <ProcessingView
            media={session.media}
            progress={session.progress}
            currentStage={session.currentStage}
            currentOperation={session.currentOperation}
            stats={session.stats}
            streamUrl={session.streamUrl}
            liveStudents={session.liveStudents}
            liveEvents={liveEvents}
            error={session.pipelineError}
            onRetry={session.retry}
            onCancel={reset}
          />
        )}
        {phase === "results" && result && selected && (
          <ResultsView
            result={result}
            selected={selected}
            onSelect={selectEvent}
            onEventReached={openEvent}
            onReset={reset}
          />
        )}
      </div>
      {library}
      {phase === "results" && result && selected && (
        <>
          <EvidenceReviewPanel
            selected={selected}
            onOpen={() => setModalOpen(true)}
            onDownload={downloadEvidence}
          />
          <ViolationReport result={result} selected={selected} />
        </>
      )}
      <Dialog open={modalOpen} onOpenChange={setModalOpen}>
        <DialogContent className="max-h-[92vh] max-w-6xl border-border bg-background p-3 sm:p-4">
          <DialogHeader className="sr-only">
            <DialogTitle>Full evidence video</DialogTitle>
            <DialogDescription>Full-size exam-rule evidence video</DialogDescription>
          </DialogHeader>
          {selected && <EvidenceVideo violation={selected} className="max-h-[82vh]" />}
        </DialogContent>
      </Dialog>
    </section>
  );
}
