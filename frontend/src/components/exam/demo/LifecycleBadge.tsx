import { cn } from "@/lib/utils";
import { lifecycleLabel, lifecycleTone } from "./format";

/** Warning (candidate) / Violation (active) / Ended badge for an incident. */
export function LifecycleBadge({ status, className }: { status: string; className?: string }) {
  return (
    <span
      className={cn(
        "shrink-0 border px-2 py-0.5 text-[9px] font-semibold uppercase tracking-[0.08em]",
        lifecycleTone(status),
        className,
      )}
    >
      {lifecycleLabel(status)}
    </span>
  );
}
