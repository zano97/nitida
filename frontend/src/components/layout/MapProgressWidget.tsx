import { useEffect, useRef } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useLocation, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { useMapJob } from "@/hooks/useMapJob";
import { useUiStore } from "@/store/uiStore";
import type { DataInfoResponse, FitResultResponse } from "@/types/api";

/**
 * The progress of a map analysis, in the corner of every page but the one that shows it anyway.
 * A click opens that page. Always mounted, it also announces the end of an analysis.
 */
export function MapProgressWidget() {
  const { job, running, progress } = useMapJob();
  const start = useUiStore((s) => s.start);     // its cube shows the progress there
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const qc = useQueryClient();

  // Its tab shows the progress too.
  useEffect(() => void qc.invalidateQueries({ queryKey: ["workspaces"] }), [running, qc]);

  // The last analysis whose end is known; undefined until the first answer.
  const ended = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    if (!job) return;
    const first = ended.current === undefined;
    if (job.status === "running") {
      if (first) ended.current = null;
      return;
    }
    if (ended.current === job.job_id) return;
    ended.current = job.job_id;
    // The first answer is no news, unless the map ended after the page had asked what there is.
    const missed = job.status === "completed" && qc.getQueryData<DataInfoResponse>(["data", "info"])?.has_map_results === false;
    if (job.status === "idle" || (first && !missed)) return;
    if (job.status === "completed") {
      qc.invalidateQueries({ queryKey: ["map"], predicate: (q) => q.queryKey[1] !== "job" });
      qc.removeQueries({ queryKey: ["viz", "heatmap-plot"], type: "inactive" });
      qc.removeQueries({ queryKey: ["viz", "surface-plot"], type: "inactive" });
      // The figures on screen follow by themselves: the version of the map is in their key. Asked for
      // again here, they would want parameters of the map before.
      qc.invalidateQueries({ queryKey: ["data", "info"] });
      // Without a fit of the user, the Fit page has the one that this map began with.
      const fit = qc.getQueryData<FitResultResponse | null>(["fitting", "results"]);
      if (!fit || fit.fit_context.of_map) {
        qc.invalidateQueries({ queryKey: ["fitting"] });
        qc.invalidateQueries({ queryKey: ["viz", "fit-plot"] });
      }
    }
    if (start) return;      // WorkspaceTabs says it there, with the name
    if (job.status === "completed") toast.success("Map analysis completed");
    else if (job.status === "cancelled") toast.info("Map analysis cancelled");
    else toast.error(job.message ?? "The map analysis failed");
  }, [job, qc, start]);

  if (!running || start || pathname === "/map") return null;

  const pct = Math.round(progress * 100);
  const radius = 22;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference * (1 - progress);

  return (
    <button
      onClick={() => navigate("/map")}
      className="slide-up flex items-center gap-3 rounded-full cursor-pointer"
      style={{
        position: "fixed",
        bottom: 24,
        right: 24,
        zIndex: 50,
        background: "var(--bg-elev)",
        border: "1px solid var(--line-strong)",
        padding: "8px 14px 8px 8px",
        boxShadow: "var(--shadow-lg)",
      }}
      title="Map analysis in progress — click to view"
    >
      {/* Circular progress ring with accent + aurora glow */}
      <div className="relative flex items-center justify-center">
        <svg width="52" height="52" className="-rotate-90">
          <circle
            cx="26" cy="26" r={radius}
            fill="none"
            stroke="var(--line-strong)"
            strokeWidth="3.5"
          />
          <circle
            cx="26" cy="26" r={radius}
            fill="none"
            stroke="var(--accent)"
            strokeWidth="3.5"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            style={{ transition: "stroke-dashoffset 500ms var(--ease)" }}
          />
        </svg>
        <span
          className="num"
          style={{ position: "absolute", fontSize: 11, fontWeight: 600, color: "var(--accent-ink)" }}
        >
          {pct}%
        </span>
      </div>
      <div className="pr-1 text-left">
        <p style={{ fontSize: 13, fontWeight: 600, lineHeight: 1, margin: 0, color: "var(--ink)" }}>Map analysis</p>
        <p className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 3, letterSpacing: "0.08em", textTransform: "uppercase" }}>
          {pct < 100 ? "Processing…" : "Finishing…"}
        </p>
      </div>
    </button>
  );
}
