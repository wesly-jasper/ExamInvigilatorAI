import { useEffect, useMemo, useRef, useState } from "react";

/**
 * A frame of the hall. Stored recordings are shown as the backend's still, because they may use
 * codecs the browser cannot play; a fresh upload plays from the local file.
 */
function Still({ media, controls = false }: { media: UploadedMedia; controls?: boolean }) {
  if (media.file || !media.thumbnail) {
    return <video key={media.url} src={`${media.url}#t=1`} controls={controls} muted playsInline preload="metadata" />;
  }
  return <img src={media.thumbnail} alt={controls ? `First frame of ${media.name}` : ""} loading="lazy" />;
}
import { ClipboardCheck, Maximize2, Play, RotateCcw, Square, Upload } from "lucide-react";
import { LevelPill } from "@/components/LevelPill";
import { Timeline, TimelineLegend, type TimelineItem } from "@/components/Timeline";
import type { useExamSamples } from "@/hooks/use-exam-samples";
import type { useLiveSession } from "@/hooks/useLiveSession";
import {
  RULES,
  STAGE_LABELS,
  formatBytes,
  formatEventType,
  formatVideoTime,
  incidentSeconds,
  liveLevel,
  reachedLevel,
  type Level,
} from "@/lib/format";
import type { AnalysisResult, LiveLogEvent, LiveStudent, UploadedMedia } from "@/lib/types";

type Session = ReturnType<typeof useLiveSession>;
type Samples = ReturnType<typeof useExamSamples>;

/** Choose a recording, watch it being checked, then replay it with every incident marked. */
export function MonitorScreen({
  session,
  samples,
  backendOnline,
  onReview,
  onStartOver,
}: {
  session: Session;
  samples: Samples;
  backendOnline: boolean;
  onReview: (incidentId?: string) => void;
  onStartOver: () => void;
}) {
  if (session.phase === "results" && session.result) {
    return (
      <Replay
        result={session.result}
        name={session.media?.name ?? "Exam video"}
        onReview={onReview}
        onStartOver={onStartOver}
      />
    );
  }
  if (session.phase === "processing") {
    return <Live session={session} onStop={onStartOver} />;
  }
  return <Setup session={session} samples={samples} backendOnline={backendOnline} onClear={onStartOver} />;
}

/* ------------------------------------------------------------------ setup */

function Setup({
  session,
  samples,
  backendOnline,
  onClear,
}: {
  session: Session;
  samples: Samples;
  backendOnline: boolean;
  onClear: () => void;
}) {
  const { media, start, selectSample } = session;
  // Show the first recording until one is chosen, so the screen opens on real footage.
  const shown = media ?? samples.samples[0] ?? null;
  // Starting is one click: choose the shown video if needed, then start once it is set.
  const [queued, setQueued] = useState(false);
  useEffect(() => {
    if (queued && media) {
      setQueued(false);
      void start();
    }
  }, [queued, media, start]);
  return (
    <>
      <div className="title-row">
        <div>
          <h1>Monitor</h1>
          <p className="finding">
            {media
              ? `${media.name} is ready. Students are flagged after 1 s and marked as a violation after 3 s.`
              : `${shown?.name ?? "A recording"} is shown. Start monitoring it, or choose another from the list.`}
          </p>
        </div>
        <div className="actions">
          <button
            type="button"
            className="btn primary"
            onClick={() => {
              if (!media && shown) selectSample(shown);
              setQueued(true);
            }}
            disabled={!backendOnline || !shown || queued}
          >
            <Play aria-hidden /> Start monitoring
          </button>
        </div>
      </div>
      <div className="grid">
        <div className="stack span-8">
          <section className="panel" aria-label="Chosen video">
            <div className="screen">
              {shown ? (
                <Still media={shown} controls />
              ) : (
                <p className="screen-note">
                  {samples.loading ? "Loading recordings…" : "Upload a recording to begin."}
                </p>
              )}
            </div>
            <div className="screen-foot">
              <div className="grow">
                <p className="truncate">{shown?.name ?? "No video"}</p>
                <p className="meta">
                  {media?.file
                    ? `New upload, ${formatBytes(media.size)}`
                    : media
                      ? "Chosen, stored on the backend"
                      : "Not chosen yet. Start monitoring uses this video."}
                </p>
              </div>
              {media && (
                <button type="button" className="btn ghost small" onClick={onClear}>
                  Clear
                </button>
              )}
            </div>
            {!backendOnline && (
              <p className="notice">The backend is not reachable. Start it on port 8000, then try again.</p>
            )}
          </section>
          <RuleTable />
        </div>
        <VideoChoices session={session} samples={samples} />
      </div>
    </>
  );
}

function VideoChoices({ session, samples }: { session: Session; samples: Samples }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const ordered = [
    ...samples.samples.filter((s) => !s.uploaded),
    ...samples.samples.filter((s) => s.uploaded),
  ];
  return (
    <section className="panel span-4" aria-labelledby="recordings">
      <div className="panel-head">
        <h2 id="recordings">Recordings</h2>
        <span className="meta">{ordered.length} stored</span>
      </div>
      {ordered.length ? (
        <ul className="choices">
          {ordered.map((video) => (
            <li key={video.id}>
              <button
                type="button"
                className="choice"
                aria-pressed={session.media?.id === video.id}
                onClick={() => session.selectSample(video)}
              >
                <Still media={video} />
                <span>
                  <span className="truncate" style={{ display: "block" }}>
                    {video.name}
                  </span>
                  <span className="meta">{video.uploaded ? "Uploaded earlier" : "Sample recording"}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="empty">{samples.loading ? "Loading recordings…" : samples.error || "No recordings stored yet."}</p>
      )}
      <div className="panel-body">
        <button
          type="button"
          className={`drop${over ? " over" : ""}`}
          aria-describedby="upload-limit"
          onClick={() => input.current?.click()}
          onDragEnter={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            session.selectFile(e.dataTransfer.files[0]);
          }}
        >
          <Upload aria-hidden />
          <span>
            <span style={{ display: "block", fontWeight: 500 }}>Upload a recording</span>
            <span id="upload-limit" className="meta">
              MP4, up to {formatBytes(session.maxUploadBytes)}. Drop it here or browse.
            </span>
          </span>
        </button>
        {session.mediaError && (
          <p role="alert" className="error" style={{ marginTop: 8 }}>
            {session.mediaError}
          </p>
        )}
        <input
          ref={input}
          type="file"
          accept="video/mp4,.mp4"
          hidden
          onChange={(e) => session.selectFile(e.target.files?.[0])}
        />
      </div>
    </section>
  );
}

function RuleTable() {
  return (
    <section className="panel" aria-labelledby="rules">
      <div className="panel-head">
        <h2 id="rules">What gets flagged</h2>
        <span className="meta">Held continuously for</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Behaviour</th>
            <th className="n">Warning</th>
            <th className="n">Violation</th>
          </tr>
        </thead>
        <tbody>
          {RULES.map((rule) => (
            <tr key={rule.id}>
              <td style={{ height: 56 }}>
                {rule.name}
                <span className="sub">{rule.meaning}</span>
              </td>
              <td className="n nowrap">
                <span className="pill warning">{rule.warnAfter} s</span>
              </td>
              <td className="n nowrap">
                <span className="pill violation">{rule.violationAfter} s</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

/* ------------------------------------------------------------------- live */

/** Each student's worst open incident; ended incidents leave the student clear. */
function openLevels(students: LiveStudent[], events: LiveLogEvent[]) {
  const levels = new Map<number, { level: Level; label: string }>();
  for (const event of events) {
    const level = liveLevel(event.status);
    if (!level) continue;
    const current = levels.get(event.studentId);
    if (!current || (level === "violation" && current.level === "warning")) {
      levels.set(event.studentId, { level, label: formatEventType(event.type, event.direction) });
    }
  }
  for (const student of students) {
    if (student.violationActive && !levels.has(student.trackId)) {
      const type = student.activeViolations[0];
      levels.set(student.trackId, { level: "violation", label: type ? formatEventType(type) : "Flagged" });
    }
  }
  return levels;
}

/** The live timeline follows the video, showing this many seconds behind the newest frame. */
const LIVE_WINDOW = 90;

function Live({ session, onStop }: { session: Session; onStop: () => void }) {
  const { media, stats, liveStudents: students, liveEvents: events, pipelineError: error } = session;
  const fps = stats.videoFps;
  const levels = openLevels(students, events);
  const flagged = [...levels.entries()].sort(
    ([a, x], [b, y]) => (x.level === y.level ? a - b : x.level === "violation" ? -1 : 1),
  );

  // Video time now, and the estimated length, from the newest frame and the share checked.
  const newestFrame = events.reduce((max, e) => Math.max(max, e.frameId), 0);
  const nowSeconds = fps > 0 ? newestFrame / fps : 0;

  const items: TimelineItem[] =
    fps > 0
      ? events.map((event) => {
          const level = liveLevel(event.status);
          const start = event.frameId / fps;
          return {
            id: event.id,
            studentId: String(event.studentId),
            start,
            end: level ? Math.max(start, nowSeconds) : null,
            level: level ?? (event.escalated ? "violation" : "warning"),
            label: formatEventType(event.type, event.direction).toLowerCase(),
          };
        })
      : [];

  const lead = flagged[0];
  const finding = error
    ? "Monitoring stopped with an error."
    : lead
      ? `Student ${lead[0]}: ${lead[1].label.toLowerCase()}, ${lead[1].level === "violation" ? "a violation" : "a warning"} now.`
      : students.length
        ? `${students.length} students in view. No one is flagged right now.`
        : (STAGE_LABELS[session.currentStage] ?? "Getting ready") + "…";

  return (
    <>
      <div className="title-row">
        <div>
          <h1>{media?.name ?? "Exam video"}</h1>
          <p className="finding">{finding}</p>
        </div>
        <div className="actions">
          {error ? (
            <>
              <button type="button" className="btn" onClick={onStop}>
                Choose another video
              </button>
              <button type="button" className="btn primary" onClick={session.retry}>
                <Play aria-hidden /> Try again
              </button>
            </>
          ) : (
            <button type="button" className="btn" onClick={onStop}>
              <Square aria-hidden /> Stop monitoring
            </button>
          )}
        </div>
      </div>
      <div className="grid">
        <section className="panel span-8" aria-label="Live video">
          {error ? (
            <p className="empty error" style={{ marginTop: 20 }}>
              {error}
            </p>
          ) : (
            <LiveStream media={media} streamUrl={session.streamUrl} />
          )}
          <div className="panel-body" style={{ paddingTop: 0 }}>
            <div
              className="progress"
              role="progressbar"
              aria-label="Share of the video checked"
              aria-valuenow={session.progress}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <span style={{ width: `${Math.min(100, session.progress)}%` }} />
            </div>
            <div className="progress-ends">
              <span>{session.currentOperation}</span>
              <span className="nowrap">
                {Math.round(session.progress)}% checked
                {stats.backendProcessingFps > 0 && `, ${stats.backendProcessingFps.toFixed(0)} frames/s`}
              </span>
            </div>
          </div>
        </section>
        <div className="stack span-4">
          <section className="panel" aria-labelledby="flagged" aria-live="polite">
            <div className="panel-head">
              <h2 id="flagged">Flagged now</h2>
              <span className="meta">{flagged.length} of {students.length}</span>
            </div>
            {flagged.length ? (
              <table>
                <tbody>
                  {flagged.slice(0, 5).map(([id, state]) => (
                    <tr key={id}>
                      <td>
                        Student {id}
                        <span className="sub">{state.label}</span>
                      </td>
                      <td className="n">
                        <LevelPill level={state.level} />
                      </td>
                    </tr>
                  ))}
                  {flagged.length > 5 && (
                    <tr>
                      <td colSpan={2} className="dim">
                        and {flagged.length - 5} more, marked on the seats below
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            ) : (
              <p className="empty">No one is flagged right now.</p>
            )}
          </section>
          <section className="panel" aria-labelledby="in-view">
            <div className="panel-head">
              <h2 id="in-view">Students in view</h2>
              <span className="meta">By tracking number</span>
            </div>
            <div className="panel-body">
              {students.length ? (
                <ul className="seats">
                  {[...students]
                    .sort((a, b) => a.trackId - b.trackId)
                    .map((s) => {
                      const state = levels.get(s.trackId);
                      return (
                        <li
                          key={s.trackId}
                          className={`seat ${state?.level ?? ""}`}
                          title={`Student ${s.trackId}: ${state ? state.label : "no issue"}`}
                        >
                          {s.trackId}
                        </li>
                      );
                    })}
                </ul>
              ) : (
                <p className="empty" style={{ margin: 0 }}>
                  Students appear once the video starts.
                </p>
              )}
            </div>
          </section>
        </div>
        <section className="panel span-12" aria-labelledby="live-timeline">
          <div className="panel-head">
            <h2 id="live-timeline">Last {LIVE_WINDOW} seconds</h2>
            <TimelineLegend />
          </div>
          {items.length && nowSeconds > 0 ? (
            <Timeline
              items={items}
              from={Math.max(0, nowSeconds - LIVE_WINDOW)}
              duration={Math.max(nowSeconds, LIVE_WINDOW) + 5}
              playhead={nowSeconds}
            />
          ) : (
            <p className="empty">Incidents appear here, by student and time, as they happen.</p>
          )}
        </section>
      </div>
    </>
  );
}

/**
 * The backend's annotated stream. Only one <img> is mounted at a time (inline or enlarged)
 * so the backend serves a single stream connection.
 */
function LiveStream({ media, streamUrl }: { media: UploadedMedia | null; streamUrl: string }) {
  const [connected, setConnected] = useState(false);
  const [enlarged, setEnlarged] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);

  useEffect(() => setConnected(false), [streamUrl]);
  useEffect(() => {
    if (enlarged) dialog.current?.showModal();
    else if (dialog.current?.open) dialog.current.close();
  }, [enlarged]);

  const image = (
    <img
      src={streamUrl}
      alt="Exam hall video with each student boxed; orange and red boxes are flagged students"
      onLoad={() => setConnected(true)}
      onError={() => setConnected(false)}
    />
  );

  return (
    <>
      <div className="screen">
        {streamUrl ? (
          enlarged ? (
            <p className="screen-note">Showing in the enlarged view</p>
          ) : (
            image
          )
        ) : (
          media && (
            <div className="waiting">
              <Still media={media} />
            </div>
          )
        )}
      </div>
      <div className="screen-foot">
        <span className="live-tag grow">
          <span className={`dot ${connected ? "live" : ""}`} />
          {connected ? "Live" : streamUrl ? "Connecting to the stream" : "Preparing the video"}
        </span>
        {streamUrl && (
          <button type="button" className="btn small" onClick={() => setEnlarged(true)}>
            <Maximize2 aria-hidden /> Enlarge
          </button>
        )}
      </div>
      <dialog ref={dialog} className="big-screen" onClose={() => setEnlarged(false)} aria-label="Enlarged live video">
        {enlarged && image}
        <div className="dialog-bar">
          <button type="button" className="btn" onClick={() => setEnlarged(false)}>
            Close
          </button>
        </div>
      </dialog>
    </>
  );
}

/* ----------------------------------------------------------------- replay */

function Replay({
  result,
  name,
  onReview,
  onStartOver,
}: {
  result: AnalysisResult;
  name: string;
  onReview: (incidentId?: string) => void;
  onStartOver: () => void;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const [playhead, setPlayhead] = useState(0);
  const [duration, setDuration] = useState(0);
  const incidents = result.violations;
  const fps = result.videoFps;

  const items = useMemo<TimelineItem[]>(
    () =>
      incidents.flatMap((incident) => {
        const start = incidentSeconds(incident.evidence.frameNumber, fps);
        if (start == null) return [];
        return [
          {
            id: incident.id,
            studentId: incident.studentId,
            start,
            end: incidentSeconds(incident.evidence.frameEndNumber, fps),
            level: reachedLevel(incident),
            label: formatEventType(incident.type, incident.direction).toLowerCase(),
          },
        ];
      }),
    [incidents, fps],
  );
  const violations = items.filter((i) => i.level === "violation");
  const students = new Set(incidents.map((i) => i.studentId));
  const busiest = [...students]
    .map((id) => [id, violations.filter((v) => v.studentId === id).length] as const)
    .sort((a, b) => b[1] - a[1])[0];

  const seek = (item: TimelineItem) => {
    if (!video.current) return;
    video.current.currentTime = Math.max(0, item.start - 1);
    void video.current.play();
  };

  return (
    <>
      <div className="title-row">
        <div>
          <h1>{name}</h1>
          <p className="finding">
            {incidents.length ? (
              <>
                Finished. <strong>{violations.length} violations</strong> by {students.size} students
                {items.length > violations.length ? `, and ${items.length - violations.length} warnings` : ""}
                {busiest && busiest[1] > 1 ? `; student ${busiest[0]} has the most (${busiest[1]}).` : "."}
              </>
            ) : (
              "Finished. Nothing in this video met the warning or violation timings."
            )}
          </p>
        </div>
        <div className="actions">
          <button type="button" className="btn" onClick={onStartOver}>
            <RotateCcw aria-hidden /> Monitor another video
          </button>
          {incidents.length > 0 && (
            <button type="button" className="btn primary" onClick={() => onReview()}>
              <ClipboardCheck aria-hidden /> Review incidents
            </button>
          )}
        </div>
      </div>
      <div className="grid">
        <section className="panel span-8" aria-label="Recording with incidents marked">
          <div className="screen">
            <video
              ref={video}
              src={result.sourceUrl}
              controls
              muted
              playsInline
              preload="metadata"
              onTimeUpdate={(e) => setPlayhead(e.currentTarget.currentTime)}
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
            />
          </div>
          <div className="figures">
            <div className="figure">
              <p className="figure-label">Violations</p>
              <p className="figure-value violation">{violations.length}</p>
            </div>
            <div className="figure">
              <p className="figure-label">Most by one student</p>
              <p className="figure-value">{busiest?.[1] ?? 0}</p>
            </div>
            <div className="figure">
              <p className="figure-label">Students flagged</p>
              <p className="figure-value">{students.size}</p>
            </div>
            <div className="figure">
              <p className="figure-label">Length</p>
              <p className="figure-value">{formatVideoTime(duration || null)}</p>
            </div>
          </div>
        </section>
        <section className="panel span-4" aria-labelledby="replay-list">
          <div className="panel-head">
            <h2 id="replay-list">Incidents</h2>
            <span className="meta">Click one to play it</span>
          </div>
          {incidents.length ? (
            <div style={{ maxHeight: 520, overflowY: "auto" }}>
              <table>
                <tbody>
                  {[...items]
                    .sort((a, b) => a.start - b.start)
                    .map((item) => (
                      <tr key={item.id} className="pick" onClick={() => seek(item)} title="Play from here">
                        <td className="dim nowrap" style={{ width: 64 }}>
                          <i className={`swatch ${item.level}`} role="img" aria-label={item.level} /> {formatVideoTime(item.start)}
                        </td>
                        <td className="truncate" style={{ maxWidth: 0 }}>
                          Student {item.studentId}
                          <span className="sub truncate">{item.label}</span>
                        </td>
                        <td className="n" style={{ width: 1 }}>
                          <button
                            type="button"
                            className="btn ghost small"
                            onClick={(e) => {
                              e.stopPropagation();
                              onReview(item.id);
                            }}
                          >
                            Review
                          </button>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="empty">No incidents.</p>
          )}
        </section>
        {items.length > 0 && (
          <section className="panel span-12" aria-labelledby="replay-timeline">
            <div className="panel-head">
              <h2 id="replay-timeline">Session timeline</h2>
              <span className="legend">
                <TimelineLegend />
                <span className="hide-phone">Click a mark to play from it</span>
              </span>
            </div>
            <Timeline
              items={items}
              duration={duration || Math.max(...items.map((i) => i.end ?? i.start)) + 1}
              playhead={playhead}
              onPick={seek}
            />
          </section>
        )}
      </div>
    </>
  );
}
