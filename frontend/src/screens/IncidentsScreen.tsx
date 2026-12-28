import { MonitorPlay } from "lucide-react";
import { IncidentDesk } from "@/components/IncidentDesk";
import { reachedLevel } from "@/lib/format";
import type { Violation } from "@/lib/types";

/** Which incident needs my decision next? */
export function IncidentsScreen({
  incidents,
  sourceName,
  sessionStarted,
  selectedId,
  onSelect,
  onGoMonitor,
}: {
  incidents: Violation[];
  sourceName: string;
  sessionStarted: boolean;
  selectedId: string;
  onSelect: (id: string) => void;
  onGoMonitor: () => void;
}) {
  const violations = incidents.filter((i) => reachedLevel(i) === "violation").length;
  return (
    <>
      <div className="title-row">
        <div>
          <h1>Incidents</h1>
          <p className="finding">
            {incidents.length
              ? `${sourceName || "This session"}: ${violations} violations and ${incidents.length - violations} warnings to review.`
              : sessionStarted
                ? "No incidents yet in this session."
                : "Nothing to review yet."}
          </p>
        </div>
      </div>
      {incidents.length ? (
        <IncidentDesk incidents={incidents} selectedId={selectedId} onSelect={onSelect} />
      ) : (
        <div className="empty">
          <p>
            {sessionStarted
              ? "Incidents appear here as students are flagged."
              : "Start monitoring a video and its incidents will queue here for your decision."}
          </p>
          {!sessionStarted && (
            <button type="button" className="btn primary" style={{ marginTop: 16 }} onClick={onGoMonitor}>
              <MonitorPlay aria-hidden /> Go to Monitor
            </button>
          )}
        </div>
      )}
    </>
  );
}
