import { useEffect, useState } from "react";
import { ArrowLeft, RefreshCw } from "lucide-react";
import { IncidentDesk } from "@/components/IncidentDesk";
import { reachedLevel } from "@/lib/format";
import type { SessionFolder } from "@/lib/libraryModel";

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

/** Past sessions and their saved incidents. */
export function RecordsScreen({
  folders,
  loading,
  error,
  onLoad,
  onRefresh,
}: {
  folders: SessionFolder[];
  loading: boolean;
  error: string;
  onLoad: () => void;
  onRefresh: () => void;
}) {
  const [openId, setOpenId] = useState("");
  const [incidentId, setIncidentId] = useState("");
  useEffect(onLoad, [onLoad]);

  const open = folders.find((f) => f.sessionId === openId);
  if (open) {
    return (
      <>
        <div className="title-row">
          <div>
            <h1>Session of {open.latestTimestamp ? dateFormat.format(open.latestTimestamp) : "unknown date"}</h1>
            <p className="finding">
              {open.events.length} saved incidents. Reference {open.sessionId}.
            </p>
          </div>
          <div className="actions">
            <button type="button" className="btn" onClick={() => setOpenId("")}>
              <ArrowLeft aria-hidden /> All sessions
            </button>
          </div>
        </div>
        <IncidentDesk incidents={open.events} selectedId={incidentId} onSelect={setIncidentId} />
      </>
    );
  }

  const total = folders.reduce((n, f) => n + f.events.length, 0);
  return (
    <>
      <div className="title-row">
        <div>
          <h1>Records</h1>
          <p className="finding">
            {folders.length
              ? `${folders.length} past sessions with ${total} saved incidents.`
              : "Every monitored session is saved here with its evidence."}
          </p>
        </div>
        <div className="actions">
          <button type="button" className="btn" onClick={onRefresh} disabled={loading}>
            <RefreshCw aria-hidden /> {loading ? "Loading…" : "Refresh"}
          </button>
        </div>
      </div>
      {error && <p role="alert" className="error" style={{ marginBottom: 16 }}>{error}</p>}
      <section className="panel" aria-labelledby="sessions">
        <div className="panel-head">
          <h2 id="sessions">Sessions</h2>
          <span className="meta">Newest first</span>
        </div>
        {folders.length ? (
          <table>
            <thead>
              <tr>
                <th>Session</th>
                <th>Last incident</th>
                <th className="n">Incidents</th>
                <th className="n">Violations</th>
              </tr>
            </thead>
            <tbody>
              {folders.map((folder) => (
                <tr
                  key={folder.sessionId}
                  className="pick"
                  tabIndex={0}
                  onClick={() => {
                    setIncidentId("");
                    setOpenId(folder.sessionId);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") setOpenId(folder.sessionId);
                  }}
                >
                  <td className="truncate" style={{ maxWidth: 0, width: "40%" }}>
                    {folder.sessionId}
                  </td>
                  <td className="dim nowrap">
                    {folder.latestTimestamp ? dateFormat.format(folder.latestTimestamp) : "—"}
                  </td>
                  <td className="n">{folder.events.length}</td>
                  <td className="n">{folder.events.filter((e) => reachedLevel(e) === "violation").length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="empty">{loading ? "Loading past sessions…" : "No sessions saved yet."}</p>
        )}
      </section>
    </>
  );
}
