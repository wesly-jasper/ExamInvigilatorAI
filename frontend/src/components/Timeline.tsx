import type { Level } from "@/lib/format";
import { formatVideoTime } from "@/lib/format";

export interface TimelineItem {
  id: string;
  studentId: string;
  /** Seconds into the video. */
  start: number;
  /** Seconds into the video; null draws a short tick at the start. */
  end: number | null;
  level: Level;
  label: string;
}

const STEPS = [5, 10, 15, 30, 60, 120, 300, 600];

/** A step that gives 4-8 labels; labels sit only on whole steps, so no gap is short. */
function ticksFor(from: number, to: number) {
  const step = STEPS.find((s) => (to - from) / s <= 7) ?? 600;
  const ticks: number[] = [];
  for (let t = Math.ceil(from / step) * step; t <= to + 1e-6; t += step) ticks.push(t);
  return ticks;
}

/**
 * The session as a timeline: one row per student, video time across, each incident a mark.
 * A warning is an outlined mark and a violation a filled one, the same orange and red as the video.
 */
export function Timeline({
  items,
  from = 0,
  duration,
  playhead,
  onPick,
}: {
  items: TimelineItem[];
  /** Seconds where the drawn window starts; marks before it are clipped. */
  from?: number;
  /** Seconds where the drawn window ends. */
  duration: number;
  playhead?: number | undefined;
  onPick?: ((item: TimelineItem) => void) | undefined;
}) {
  const span = duration - from;
  if (!items.length || span <= 0) return null;
  const share = (seconds: number) => Math.min(100, Math.max(0, ((seconds - from) / span) * 100));
  const pct = (seconds: number) => `${share(seconds)}%`;

  const byStudent = new Map<string, TimelineItem[]>();
  for (const item of items) {
    const row = byStudent.get(item.studentId) ?? [];
    row.push(item);
    byStudent.set(item.studentId, row);
  }
  const rows = [...byStudent.entries()].sort(
    ([a], [b]) => Number(a) - Number(b) || a.localeCompare(b),
  );

  return (
    <div className="timeline">
      <div className="tl-rows">
        {rows.map(([studentId, marks]) => (
          <div key={studentId} className="tl-row">
            <span className="tl-name">Student {studentId}</span>
            <div className="tl-track">
              {marks.map((mark) => {
                if ((mark.end ?? mark.start) < from) return null;
                const width =
                  mark.end != null && mark.end > mark.start
                    ? `${share(mark.end) - share(mark.start)}%`
                    : undefined;
                const text = `Student ${studentId}, ${mark.label}, ${mark.level} at ${formatVideoTime(mark.start)}`;
                return (
                  <button
                    key={mark.id}
                    type="button"
                    className={`tl-mark ${mark.level}`}
                    style={{ left: pct(mark.start), width }}
                    title={text}
                    aria-label={onPick ? `Play from ${text}` : text}
                    onClick={onPick ? () => onPick(mark) : undefined}
                    disabled={!onPick}
                  />
                );
              })}
              {playhead != null && <span className="tl-playhead" style={{ left: pct(playhead) }} />}
            </div>
          </div>
        ))}
      </div>
      <div className="tl-axis" aria-hidden>
        <span />
        <div className="tl-ticks">
          {ticksFor(from, duration).map((t) => (
            <span key={t} style={{ left: pct(t) }}>
              {formatVideoTime(t)}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export function TimelineLegend() {
  return (
    <span className="legend">
      <span>
        <i className="swatch warning" /> Warning
      </span>
      <span>
        <i className="swatch violation" /> Violation
      </span>
    </span>
  );
}
