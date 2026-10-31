import { useRef, useState } from "react";
import { Play, Trash2, UploadCloud, Video, WifiOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { UploadedMedia } from "@/types/exam";
import { formatBytes } from "./format";

interface MediaPickerProps {
  media: UploadedMedia | null;
  error: string;
  samples: UploadedMedia[];
  samplesLoading: boolean;
  samplesError: string;
  backendAvailable: boolean;
  maxUploadBytes: number;
  onSelectFile: (file?: File) => void;
  onSelectSample: (sample: UploadedMedia) => void;
  onClear: () => void;
  onStart: () => void;
}

/** Upload drop zone plus the list of videos already stored on the backend. */
export function MediaPicker(props: MediaPickerProps) {
  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_310px]">
      <UploadDropZone {...props} />
      <SampleList
        media={props.media}
        samples={props.samples}
        loading={props.samplesLoading}
        error={props.samplesError}
        onSelect={props.onSelectSample}
      />
    </div>
  );
}

function UploadDropZone({
  media,
  error,
  backendAvailable,
  maxUploadBytes,
  onSelectFile,
  onClear,
  onStart,
}: MediaPickerProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  return (
    <div
      onDragEnter={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragOver={(e) => e.preventDefault()}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        onSelectFile(e.dataTransfer.files[0]);
      }}
      className={cn(
        "grid min-h-[430px] place-items-center border border-dashed p-6 transition-colors",
        dragging ? "border-primary bg-primary/5" : "border-border bg-background/40",
      )}
    >
      {!media ? (
        <div className="text-center">
          <UploadCloud className="mx-auto h-10 w-10 text-primary" />
          <h3 className="mt-5 text-lg font-semibold uppercase">Drag & drop an MP4 here</h3>
          <p className="my-4 text-xs text-muted-foreground">or</p>
          <Button onClick={() => inputRef.current?.click()}>Select video</Button>
          <p className="mt-5 text-[10px] uppercase leading-5 text-muted-foreground">
            MP4 video · Maximum {formatBytes(maxUploadBytes)} · Full video analysis
          </p>
          {error && <p className="mt-3 text-xs text-violation">{error}</p>}
        </div>
      ) : (
        <div className="w-full max-w-xl">
          <div className="relative aspect-video overflow-hidden border border-border bg-background">
            <video src={media.url} controls className="h-full w-full object-cover" />
          </div>
          <div className="mt-4 grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 border border-border bg-background p-4">
            <div className="flex min-w-0 items-center gap-3">
              <Video className="h-5 w-5 shrink-0 text-primary" />
              <div className="min-w-0">
                <p className="truncate text-sm">{media.name}</p>
                <p className="text-[10px] text-muted-foreground">{formatBytes(media.size)}</p>
              </div>
            </div>
            <Button variant="ghost" size="icon" onClick={onClear} aria-label="Remove video">
              <Trash2 />
            </Button>
          </div>
          {!backendAvailable && (
            <div className="mt-4 flex items-center gap-2 border border-violation/40 bg-violation/5 px-4 py-3 text-[10px] text-violation">
              <WifiOff className="h-4 w-4 shrink-0" /> Backend is offline. Start FastAPI from the
              project root with{" "}
              <code className="mx-1 font-mono text-violation/80">
                uvicorn backend.app.main:app --reload --port 8000
              </code>
            </div>
          )}
          <Button size="lg" className="mt-5 w-full" onClick={onStart} disabled={!backendAvailable}>
            {backendAvailable ? (
              <>
                Start analysis <Play className="h-4 w-4" />
              </>
            ) : (
              <>
                Backend offline <WifiOff className="h-4 w-4" />
              </>
            )}
          </Button>
        </div>
      )}
      <input
        ref={inputRef}
        type="file"
        accept="video/mp4,.mp4"
        className="sr-only"
        onChange={(e) => onSelectFile(e.target.files?.[0])}
      />
    </div>
  );
}

function SampleList({
  media,
  samples,
  loading,
  error,
  onSelect,
}: {
  media: UploadedMedia | null;
  samples: UploadedMedia[];
  loading: boolean;
  error: string;
  onSelect: (sample: UploadedMedia) => void;
}) {
  // Backend-stored videos: bundled samples first, then earlier uploads (`upload_*`).
  const ordered = [...samples.filter((s) => !s.uploaded), ...samples.filter((s) => s.uploaded)];
  let sampleIndex = 0;
  let uploadIndex = 0;
  return (
    <div>
      <p className="mb-3 text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
        Backend video samples
      </p>
      <div className="space-y-3">
        {ordered.length ? (
          ordered.map((sample) => {
            const label = sample.uploaded
              ? `Uploaded ${String(++uploadIndex).padStart(2, "0")}`
              : `Sample ${String(++sampleIndex).padStart(2, "0")}`;
            return (
              <button
                key={sample.id}
                onClick={() => onSelect(sample)}
                className={cn(
                  "group grid w-full grid-cols-[96px_1fr] overflow-hidden border text-left transition-colors",
                  media?.id === sample.id
                    ? "border-primary bg-primary/5"
                    : "border-border bg-background hover:border-primary/50",
                )}
              >
                <video
                  src={sample.url}
                  className="h-24 w-24 object-cover"
                  muted
                  preload="metadata"
                />
                <span className="self-center px-4">
                  <span className="block text-[9px] uppercase text-primary">{label}</span>
                  <span className="mt-1 block truncate text-xs uppercase leading-5">
                    {sample.name}
                  </span>
                </span>
              </button>
            );
          })
        ) : (
          <p className="border border-border bg-background p-4 text-xs text-muted-foreground">
            {loading
              ? "Loading sample videos…"
              : error || "No sample videos are currently available."}
          </p>
        )}
      </div>
      <p className="mt-5 border-t border-border pt-5 text-[10px] leading-5 text-muted-foreground">
        MP4 video is analyzed by the FastAPI exam-monitoring pipeline. Progress and saved evidence
        come from the running backend.
      </p>
    </div>
  );
}
