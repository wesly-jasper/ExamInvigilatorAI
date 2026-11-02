import { useCallback, useEffect, useState } from "react";
import { Archive, ListChecks, MonitorPlay } from "lucide-react";
import { useBackendStatus, type BackendState } from "@/hooks/use-backend-status";
import { useEvidenceLibrary } from "@/hooks/useEvidenceLibrary";
import { useExamSamples } from "@/hooks/use-exam-samples";
import { useLiveSession } from "@/hooks/useLiveSession";
import { IncidentsScreen } from "@/screens/IncidentsScreen";
import { MonitorScreen } from "@/screens/MonitorScreen";
import { RecordsScreen } from "@/screens/RecordsScreen";

type View = "monitor" | "incidents" | "records";
const VIEWS: View[] = ["monitor", "incidents", "records"];

/** Each rail item is its own view, addressed by the URL hash. */
function useView(): [View, (view: View) => void] {
  const read = () => {
    const hash = window.location.hash.replace("#/", "") as View;
    return VIEWS.includes(hash) ? hash : "monitor";
  };
  const [view, setView] = useState<View>(read);
  useEffect(() => {
    const onHash = () => setView(read());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const go = useCallback((next: View) => {
    window.location.hash = `/${next}`;
  }, []);
  return [view, go];
}

export function App() {
  const [view, go] = useView();
  const { state: backend } = useBackendStatus();
  const samples = useExamSamples();
  const session = useLiveSession();
  const library = useEvidenceLibrary({
    liveEvents: session.liveEvents,
    sessionRunning: session.sessionRunning,
    completedSessionId: session.result?.id ?? null,
  });
  const [incidentId, setIncidentId] = useState("");

  // A finished session's saved records carry the evidence clips; while it runs, use the live list.
  const incidents = session.result?.violations.length
    ? session.result.violations
    : library.currentSessionItems;

  const review = (id?: string) => {
    if (id) setIncidentId(id);
    go("incidents");
  };

  const startOver = useCallback(() => {
    setIncidentId("");
    void session.clear();
  }, [session]);

  return (
    <div className="app">
      <Rail view={view} onGo={go} backend={backend} incidentCount={incidents.length} />
      <main className="canvas">
        {view === "monitor" && (
          <MonitorScreen
            session={session}
            samples={samples}
            backendOnline={backend === "online"}
            onReview={review}
            onStartOver={startOver}
          />
        )}
        {view === "incidents" && (
          <IncidentsScreen
            incidents={incidents}
            sourceName={session.media?.name ?? ""}
            sessionStarted={session.phase !== "upload"}
            selectedId={incidentId}
            onSelect={setIncidentId}
            onGoMonitor={() => go("monitor")}
          />
        )}
        {view === "records" && (
          <RecordsScreen
            folders={library.savedFolders}
            loading={library.loading}
            error={library.error}
            onLoad={library.ensureHistory}
            onRefresh={() => void library.refresh()}
          />
        )}
      </main>
    </div>
  );
}

const BACKEND_LABEL: Record<BackendState, string> = {
  online: "Backend connected",
  offline: "Backend not reachable",
  checking: "Connecting to the backend",
};

function Rail({
  view,
  onGo,
  backend,
  incidentCount,
}: {
  view: View;
  onGo: (view: View) => void;
  backend: BackendState;
  incidentCount: number;
}) {
  const items: Array<[View, string, typeof MonitorPlay]> = [
    ["monitor", "Monitor", MonitorPlay],
    ["incidents", "Incidents", ListChecks],
    ["records", "Records", Archive],
  ];
  return (
    <nav className="rail" aria-label="Exam Invigilation">
      <div className="rail-mark" title="Exam Invigilation">
        <DeskMark />
      </div>
      <div className="rail-nav">
        {items.map(([id, label, Icon]) => {
          const count = id === "incidents" ? incidentCount : 0;
          const name = count ? `${label}, ${count} in this session` : label;
          return (
            <button
              key={id}
              type="button"
              className="rail-item"
              aria-current={view === id ? "page" : undefined}
              aria-label={name}
              title={name}
              onClick={() => onGo(id)}
            >
              <Icon aria-hidden />
              <span className="rail-label">{label}</span>
              {count > 0 && <span className="rail-count">{count > 99 ? "99+" : count}</span>}
            </button>
          );
        })}
      </div>
      <div className="rail-status" role="status" title={BACKEND_LABEL[backend]}>
        <span
          className={`dot ${backend === "online" ? "on" : backend === "offline" ? "off" : ""}`}
        />
        <span className="sr-only">{BACKEND_LABEL[backend]}</span>
      </div>
    </nav>
  );
}

/** The product's mark: an exam desk seen from above, with the student behind it. */
function DeskMark() {
  return (
    <svg viewBox="0 0 24 24" width="26" height="26" aria-hidden>
      <rect x="4" y="10" width="16" height="9" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.8" />
      <circle cx="12" cy="6" r="2.2" fill="currentColor" />
      <path d="M8 14.5h8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}
