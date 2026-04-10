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
      className="z-50 flex items-center gap-3 rounded-full bg-card border border-border shadow-lg px-4 py-2.5 hover:shadow-xl transition-shadow cursor-pointer animate-slide-in"
      style={{ position: "fixed", bottom: 24, right: 24 }}
      title="Map analysis in progress — click to view"
    >
      {/* Circular progress ring */}
      <div className="relative flex items-center justify-center">
        <svg width="52" height="52" className="-rotate-90">
          {/* Background circle */}
          <circle
            cx="26" cy="26" r={radius}
            fill="none"
            stroke="hsl(var(--muted))"
            strokeWidth="4"
          />
          {/* Progress arc */}
          <circle
            cx="26" cy="26" r={radius}
            fill="none"
            stroke="hsl(var(--primary))"
            strokeWidth="4"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            className="transition-all duration-500 ease-out"
          />
        </svg>
        <span className="absolute text-xs font-bold text-primary">
          {pct}%
        </span>
      </div>
      <div className="pr-1">
        <p className="text-sm font-semibold leading-none">Map analysis</p>
        <p className="text-xs text-muted-foreground mt-0.5">
          {pct < 100 ? "Processing…" : "Finishing…"}
        </p>
      </div>
    </button>
  );
}
