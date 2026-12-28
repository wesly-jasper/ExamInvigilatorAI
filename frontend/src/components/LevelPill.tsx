import { LEVEL_LABEL, type Level } from "@/lib/format";

/** Warning (orange) or violation (red); "Ended" when a live incident has closed. */
export function LevelPill({ level }: { level: Level | null }) {
  return level ? (
    <span className={`pill ${level}`}>{LEVEL_LABEL[level]}</span>
  ) : (
    <span className="pill">Ended</span>
  );
}
