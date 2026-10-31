import { FileText, Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AnalysisResult, Violation } from "@/types/exam";
import { EvidenceVideo } from "./EvidenceMedia";
import { formatConfidence, formatEventType, lifecycleLabel } from "./format";

/** Printable / exportable report for the selected event. */
export function ViolationReport({
  result,
  selected,
}: {
  result: AnalysisResult;
  selected: Violation;
}) {
  const rows = [
    ["Exam-rule event", formatEventType(selected.type, selected.direction)],
    ["Student track", selected.studentId],
    ["Session", selected.sessionId],
    ["Reason", selected.reason],
    ["Confidence", formatConfidence(selected.confidence)],
    ["Frame number", selected.evidence.frameNumber],
    ["Timestamp", selected.evidence.timestamp],
    ["Status", lifecycleLabel(selected.status)],
  ];

  const exportTextReport = () => {
    const content = `EXAM INVIGILATION — EVENT REPORT\n\nSession: ${result.id}\n${rows
      .map(([a, b]) => `${a}: ${b}`)
      .join("\n")}\n\nValues shown are returned by the exam-monitoring backend.`;
    const blob = new Blob([content], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `exam-event-${selected.id}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section data-reveal className="mt-24">
      <div className="section-heading">
        <p className="eyebrow">Report 08</p>
        <h2>Event report.</h2>
        <p>Structured event details returned by the exam-monitoring backend.</p>
      </div>
      <article
        id="print-report"
        className="mt-10 border border-border bg-report text-report-foreground"
      >
        <header className="flex flex-col justify-between gap-6 border-b border-report-border p-6 sm:flex-row sm:items-end">
          <div>
            <p className="text-xs font-bold uppercase tracking-[.16em]">
              Exam <span className="text-primary">AI</span>
            </p>
            <h3 className="mt-3 text-3xl font-semibold uppercase">Event report</h3>
          </div>
          <div className="text-left text-[9px] uppercase leading-5 text-report-muted sm:text-right">
            Session ID / {result.id}
            <br />
            Backend event data
          </div>
        </header>
        <div className="grid lg:grid-cols-[1fr_1fr]">
          <div className="p-5">
            <EvidenceVideo violation={selected} />
          </div>
          <div className="border-t border-report-border p-6 lg:border-l lg:border-t-0">
            {rows.map(([label, value]) => (
              <div
                key={label}
                className="grid grid-cols-2 border-b border-report-border py-3 text-xs"
              >
                <span className="text-report-muted">{label}</span>
                <span className={label === "Status" ? "font-semibold text-success" : "font-medium"}>
                  {value}
                </span>
              </div>
            ))}
          </div>
        </div>
        <footer className="flex flex-col justify-between gap-5 border-t border-report-border p-6 sm:flex-row sm:items-center">
          <p className="max-w-xl text-[9px] leading-4 text-report-muted">
            This report contains event data returned by the exam-monitoring backend and may be
            reviewed by an authorized officer.
          </p>
          <div className="no-print flex gap-3">
            <Button variant="outline" onClick={exportTextReport}>
              <FileText className="h-4 w-4" /> Export report
            </Button>
            <Button onClick={() => window.print()}>
              <Printer /> Print report
            </Button>
          </div>
        </footer>
      </article>
    </section>
  );
}
