import { useUiStore } from "@/store/uiStore";
import { useNavigate } from "react-router-dom";

/**
 * Floating circular progress indicator for map analysis.
 * Visible from any page, anchored to bottom-right corner.
 * Click to navigate to the map page.
 */
export function MapProgressWidget() {
  const running = useUiStore((s) => s.mapRunning);
  const progress = useUiStore((s) => s.mapProgress);
  const navigate = useNavigate();

  if (!running) return null;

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
