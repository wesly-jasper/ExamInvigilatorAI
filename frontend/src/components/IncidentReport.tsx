import { Fragment, useEffect, useRef } from "react";
import { Printer } from "lucide-react";
import { formatConfidence, formatEventType, formatReason, LEVEL_LABEL, reachedLevel } from "@/lib/format";
import type { ReviewAction, Violation } from "@/lib/types";

/** The incident as the paper report an invigilator files, ready to print and sign. */
export function IncidentReport({
  incident,
  decision,
  open,
  onClose,
}: {
  incident: Violation;
  decision: ReviewAction | null;
  open: boolean;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  const rows = (
    [
    ["Student", `Student ${incident.studentId} (tracking number on the video)`],
    ["Behaviour", formatEventType(incident.type, incident.direction)],
    ["Level reached", LEVEL_LABEL[reachedLevel(incident)]],
    ["Recorded at", incident.evidence.timestamp],
    ["Video frame", incident.evidence.frameNumber],
    ["Detection confidence", formatConfidence(incident.confidence)],
    ["What was seen", formatReason(incident.reason)],
    ["Exam session", incident.sessionId],
    ["Incident reference", incident.id],
  ] satisfies Array<[string, string]>
  ).filter(([, value]) => value && value !== "—");

  return (
    <dialog ref={ref} className="report" onClose={onClose} aria-label="Incident report">
      <article className="paper">
        <h2>Examination malpractice: incident report</h2>
        <dl className="facts" style={{ marginTop: 20 }}>
          {rows.map(([label, value]) => (
            <Fragment key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </Fragment>
          ))}
          <dt>Invigilator's decision</dt>
          <dd>
            {decision === "CONFIRMED"
              ? "Confirmed as malpractice after watching the evidence clip"
              : decision === "REJECTED"
                ? "Rejected: the clip does not show malpractice"
                : "Not decided yet"}
          </dd>
        </dl>
        <div className="paper-sign">
          <p>Invigilator's name and signature</p>
          <p>Date</p>
        </div>
      </article>
      <div className="dialog-bar">
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
        <button type="button" className="btn primary" onClick={() => window.print()}>
          <Printer aria-hidden /> Print report
        </button>
      </div>
    </dialog>
  );
}
