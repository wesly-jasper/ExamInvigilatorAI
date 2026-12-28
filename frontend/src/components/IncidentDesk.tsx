import { Fragment, useEffect, useMemo, useState } from "react";
import { Check, Download, FileText, X } from "lucide-react";
import { IncidentReport } from "@/components/IncidentReport";
import { LevelPill } from "@/components/LevelPill";
import { fetchEvidenceMetadata, fetchViolation, getViolationReview, submitViolationReview } from "@/lib/api";
import { formatConfidence, formatEventType, formatReason, reachedLevel } from "@/lib/format";
import type { EvidenceStudentSnapshot, ReviewAction, Violation } from "@/lib/types";

type Filter = "all" | "violation" | "warning";

/** Look for a clip that is still being written every 5 s, for up to 15 minutes. */
const CLIP_CHECK_MS = 5000;
const CLIP_CHECKS = (15 * 60 * 1000) / CLIP_CHECK_MS;

/**
 * The review desk: the incident queue on the left, the chosen incident on the right.
 * Deciding on one moves on to the next undecided incident.
 */
export function IncidentDesk({
  incidents,
  selectedId,
  onSelect,
}: {
  incidents: Violation[];
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  const [filter, setFilter] = useState<Filter>("all");
  const [decisions, setDecisions] = useState<Record<string, ReviewAction>>({});

  const counts = useMemo(() => {
    const violation = incidents.filter((i) => reachedLevel(i) === "violation").length;
    return { all: incidents.length, violation, warning: incidents.length - violation };
  }, [incidents]);
  const shown = useMemo(
    () => (filter === "all" ? incidents : incidents.filter((i) => reachedLevel(i) === filter)),
    [incidents, filter],
  );
  const selected = incidents.find((i) => i.id === selectedId) ?? shown[0] ?? null;

  const next = (after: Violation) => {
    const at = shown.findIndex((i) => i.id === after.id);
    const rest = [...shown.slice(at + 1), ...shown.slice(0, at)];
    const target = rest.find((i) => !decisions[i.id] && i.id !== after.id);
    if (target) onSelect(target.id);
  };

  const tabs: Array<[Filter, string]> = [
    ["all", "All"],
    ["violation", "Violations"],
    ["warning", "Warnings"],
  ];

  return (
    <div className="grid">
      <section className="panel span-5" aria-labelledby="queue">
        <div className="panel-head">
          <h2 id="queue">Queue</h2>
          <span className="meta">
            {Object.keys(decisions).length} of {incidents.length} decided
          </span>
        </div>
        <div className="tabs" role="tablist" aria-label="Show">
          {tabs.map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={filter === id}
              onClick={() => setFilter(id)}
            >
              {label} <span className="dim">{counts[id]}</span>
            </button>
          ))}
        </div>
        {shown.length ? (
          <div style={{ maxHeight: 640, overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>Student</th>
                  <th>Behaviour</th>
                  <th className="n">Level</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((incident) => {
                  const decided = decisions[incident.id];
                  return (
                    <tr
                      key={incident.id}
                      className="pick"
                      aria-selected={selected?.id === incident.id}
                      tabIndex={0}
                      onClick={() => onSelect(incident.id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onSelect(incident.id);
                        }
                      }}
                    >
                      <td className="nowrap">
                        Student {incident.studentId}
                        <span className="sub">{incident.evidence.timestamp}</span>
                      </td>
                      <td>
                        {formatEventType(incident.type, incident.direction)}
                        {decided && (
                          <span className="sub">{decided === "CONFIRMED" ? "Confirmed" : "Rejected"}</span>
                        )}
                      </td>
                      <td className="n">
                        <LevelPill level={reachedLevel(incident)} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="empty">No {filter === "warning" ? "warnings" : "violations"} in this session.</p>
        )}
      </section>
      {selected ? (
        <IncidentDetail
          key={selected.id}
          incident={selected}
          decision={decisions[selected.id] ?? null}
          onDecided={(action) => {
            setDecisions((d) => ({ ...d, [selected.id]: action }));
            next(selected);
          }}
          onLoadedDecision={(action) => setDecisions((d) => ({ ...d, [selected.id]: action }))}
        />
      ) : (
        <section className="panel span-7">
          <p className="empty">Choose an incident from the queue.</p>
        </section>
      )}
    </div>
  );
}

function describeSnapshot(s: EvidenceStudentSnapshot | undefined): Array<[string, string]> {
  if (!s) return [];
  const rows: Array<[string, string]> = [];
  if (s.head_direction) rows.push(["Head", s.head_direction.toLowerCase()]);
  if (s.movement_state) rows.push(["Movement", s.movement_state.toLowerCase()]);
  const wrists = [s.left_wrist_status, s.right_wrist_status].filter(Boolean);
  if (wrists.length) rows.push(["Hands", wrists.join(", ").toLowerCase()]);
  return rows;
}

function IncidentDetail({
  incident,
  decision,
  onDecided,
  onLoadedDecision,
}: {
  incident: Violation;
  decision: ReviewAction | null;
  onDecided: (action: ReviewAction) => void;
  onLoadedDecision: (action: ReviewAction) => void;
}) {
  const [snapshot, setSnapshot] = useState(incident.snapshot);
  const [saving, setSaving] = useState<ReviewAction | null>(null);
  const [error, setError] = useState("");
  const [reportOpen, setReportOpen] = useState(false);
  const level = reachedLevel(incident);
  const [savedClip, setSavedClip] = useState("");
  const clip = incident.evidence.available ? incident.evidence.videoUrl : savedClip;

  // A violation's clip is written after the incident ends; after a long session is stopped the
  // backend can take minutes to encode the queue. Check again until it is there.
  useEffect(() => {
    if (clip || level !== "violation" || incident.origin === "live") return;
    const controller = new AbortController();
    let tries = 0;
    const timer = window.setInterval(() => {
      tries += 1;
      if (tries > CLIP_CHECKS) window.clearInterval(timer);
      fetchViolation(incident.id, controller.signal)
        .then((fresh) => {
          if (fresh.evidence.available) {
            window.clearInterval(timer);
            setSavedClip(fresh.evidence.videoUrl);
          }
        })
        .catch(() => undefined);
    }, CLIP_CHECK_MS);
    return () => {
      window.clearInterval(timer);
      controller.abort();
    };
  }, [clip, level, incident.id, incident.origin]);

  useEffect(() => {
    let cancelled = false;
    if (!incident.snapshot && incident.evidence.metadataUrl) {
      fetchEvidenceMetadata(incident.id)
        .then((m) => !cancelled && setSnapshot(m.student_snapshot))
        .catch(() => undefined);
    }
    if (!decision) {
      void getViolationReview(incident.id).then((r) => {
        if (!cancelled && r?.review_status) onLoadedDecision(r.review_status);
      });
    }
    return () => {
      cancelled = true;
    };
    // Load once per incident; the parent remounts this panel when the incident changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const decide = async (action: ReviewAction) => {
    setSaving(action);
    setError("");
    try {
      await submitViolationReview(incident.id, action);
      onDecided(action);
    } catch {
      setError("The decision was not saved. Check the backend is running and try again.");
    } finally {
      setSaving(null);
    }
  };

  const facts = (
    [
      ["What was seen", formatReason(incident.reason)],
      ["Recorded at", incident.evidence.timestamp],
      ["Video frame", incident.evidence.frameNumber],
      ["Confidence", formatConfidence(incident.confidence)],
      ...describeSnapshot(snapshot),
    ] satisfies Array<[string, string]>
  ).filter(([, value]) => value && value !== "—");

  return (
    <section className="panel span-7" aria-labelledby="incident-title">
      <div className="panel-head">
        <h2 id="incident-title">
          Student {incident.studentId}, {formatEventType(incident.type, incident.direction).toLowerCase()}
        </h2>
        <LevelPill level={level} />
      </div>
      <div className="screen">
        {clip ? (
          <video key={clip} src={clip} controls autoPlay muted playsInline loop />
        ) : (
          <p className="screen-note">
            {level === "warning"
              ? "Warnings are not recorded. Only incidents that reach a violation keep a clip."
              : "The clip is still being saved. It appears once the session ends."}
          </p>
        )}
      </div>
      <div className="panel-body">
        <div className="actions" style={{ justifyContent: "space-between" }}>
          <span className="actions">
            <button
              type="button"
              className="btn confirm"
              aria-pressed={decision === "CONFIRMED"}
              disabled={saving !== null}
              onClick={() => void decide("CONFIRMED")}
            >
              <Check aria-hidden /> {saving === "CONFIRMED" ? "Saving…" : "Confirm malpractice"}
            </button>
            <button
              type="button"
              className="btn reject"
              aria-pressed={decision === "REJECTED"}
              disabled={saving !== null}
              onClick={() => void decide("REJECTED")}
            >
              <X aria-hidden /> {saving === "REJECTED" ? "Saving…" : "Reject"}
            </button>
          </span>
          <span className="actions">
            {clip && (
              <a className="btn ghost" href={clip} download>
                <Download aria-hidden /> Clip
              </a>
            )}
            <button type="button" className="btn" onClick={() => setReportOpen(true)}>
              <FileText aria-hidden /> Report
            </button>
          </span>
        </div>
        {error && (
          <p role="alert" className="error" style={{ marginTop: 12 }}>
            {error}
          </p>
        )}
      </div>
      <div className="panel-body" style={{ paddingTop: 0 }}>
        <dl className="facts">
          {facts.map(([label, value]) => (
            <Fragment key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </Fragment>
          ))}
        </dl>
      </div>
      <IncidentReport
        incident={incident}
        decision={decision}
        open={reportOpen}
        onClose={() => setReportOpen(false)}
      />
    </section>
  );
}
