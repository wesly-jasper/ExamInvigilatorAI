import { useEffect, useState } from "react";
import { Download, FileText, Maximize2, ShieldCheck, ShieldX } from "lucide-react";
import { Button } from "@/components/ui/button";
import { getViolationReview, submitViolationReview } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { ReviewAction, Violation } from "@/types/exam";
import { EvidenceVideo } from "./EvidenceMedia";
import { formatConfidence, formatEventType, lifecycleLabel } from "./format";

type ReviewState = ReviewAction | "pending";

/** Evidence video, event details and the officer confirm/reject controls. */
export function EvidenceReviewPanel({
  selected,
  onOpen,
  onDownload,
}: {
  selected: Violation;
  onOpen: () => void;
  onDownload: () => void;
}) {
  const [reviewState, setReviewState] = useState<Record<string, ReviewState>>({});
  const [reviewError, setReviewError] = useState("");

  useEffect(() => setReviewError(""), [selected.id]);

  useEffect(() => {
    let active = true;
    setReviewState((state) => ({ ...state, [selected.id]: "pending" }));
    void getViolationReview(selected.id).then((review) => {
      if (active)
        setReviewState((state) => {
          const next = { ...state };
          if (review) next[selected.id] = review.review_status;
          else delete next[selected.id];
          return next;
        });
    });
    return () => {
      active = false;
    };
  }, [selected.id]);

  const handleReview = async (action: ReviewAction) => {
    const eventId = selected.id;
    const previous = reviewState[eventId];
    setReviewError("");
    try {
      setReviewState((s) => ({ ...s, [eventId]: "pending" }));
      await submitViolationReview(eventId, action);
      setReviewState((s) => ({ ...s, [eventId]: action }));
    } catch (error) {
      setReviewState((s) => {
        const next = { ...s };
        if (previous && previous !== "pending") next[eventId] = previous;
        else delete next[eventId];
        return next;
      });
      const reason = error instanceof Error ? error.message : "";
      setReviewError(`Review was not saved${reason ? `: ${reason}` : ""}. Try again.`);
    }
  };

  const currentReview = reviewState[selected.id];
  const rows = [
    ["Violation", formatEventType(selected.type, selected.direction)],
    ["Student track", selected.studentId],
    ["Confidence", formatConfidence(selected.confidence)],
    ["Reason", selected.reason],
    ["Session", selected.sessionId],
    ["Frame number", selected.evidence.frameNumber],
    ["Timestamp", selected.evidence.timestamp],
    [
      "Status",
      currentReview === "CONFIRMED" || currentReview === "REJECTED"
        ? currentReview
        : lifecycleLabel(selected.status),
    ],
  ];

  return (
    <section data-reveal className="mt-24">
      <div className="section-heading">
        <p className="eyebrow">Evidence review 07</p>
        <h2>Evidence video.</h2>
        <p>Evidence saved by the backend when available for the selected event.</p>
      </div>
      <div className="mt-10 grid border border-border bg-surface lg:grid-cols-[1.3fr_.7fr]">
        <EvidenceVideo violation={selected} />
        <div className="border-t border-border p-6 lg:border-l lg:border-t-0">
          {rows.map(([label, value]) => (
            <div key={label} className="grid grid-cols-2 border-b border-border py-3 text-xs">
              <span className="text-muted-foreground">{label}</span>
              <span
                className={
                  label === "Status"
                    ? value === "CONFIRMED"
                      ? "text-success"
                      : value === "REJECTED"
                        ? "text-violation"
                        : "text-muted-foreground"
                    : "text-foreground"
                }
              >
                {value}
              </span>
            </div>
          ))}
          <div className="mt-5 border-t border-border pt-4">
            <p className="mb-3 text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
              Officer review
            </p>
            <div className="flex gap-2">
              <Button
                size="sm"
                variant={currentReview === "CONFIRMED" ? "default" : "outline"}
                className={cn(
                  "flex-1",
                  currentReview === "CONFIRMED" && "bg-success text-black hover:bg-success/90",
                )}
                onClick={() => void handleReview("CONFIRMED")}
                disabled={currentReview === "pending"}
              >
                <ShieldCheck className="h-3 w-3" /> Confirm
              </Button>
              <Button
                size="sm"
                variant={currentReview === "REJECTED" ? "destructive" : "outline"}
                className="flex-1"
                onClick={() => void handleReview("REJECTED")}
                disabled={currentReview === "pending"}
              >
                <ShieldX className="h-3 w-3" /> Reject
              </Button>
            </div>
            {reviewError && (
              <p role="alert" className="mt-3 text-xs text-violation">
                {reviewError}
              </p>
            )}
          </div>
          <div className="mt-5 flex flex-col gap-3 sm:flex-row lg:flex-col">
            <Button onClick={onOpen} disabled={!selected.evidence.available}>
              <Maximize2 /> View evidence
            </Button>
            <Button variant="outline" onClick={onDownload} disabled={!selected.evidence.available}>
              <Download /> Download evidence
            </Button>
            {selected.evidence.metadataUrl && (
              <Button variant="ghost" asChild>
                <a href={selected.evidence.metadataUrl} target="_blank" rel="noreferrer">
                  <FileText /> View evidence metadata
                </a>
              </Button>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
