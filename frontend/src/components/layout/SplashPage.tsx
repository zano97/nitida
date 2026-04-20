import { useEffect, useState, useMemo } from "react";
import { ChevronRight } from "lucide-react";
import { Logo } from "@/components/brand/Logo";

/* Generate a cosmetic spectrum path for the splash ghost curve. */
function makeSplashPath(width = 1200, height = 200) {
  const xmin = 400, xmax = 3000, n = 380;
  const peaks = [
    { pos: 1350, amp: 1, w: 30 },
    { pos: 1585, amp: 1.4, w: 16 },
    { pos: 2680, amp: 0.7, w: 35 },
  ];
  const pts: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = xmin + ((xmax - xmin) * i) / (n - 1);
    let y = 0.04 * Math.sin((x - xmin) / 160);
    for (const p of peaks) {
      y += (p.amp * p.w * p.w) / ((x - p.pos) * (x - p.pos) + p.w * p.w);
    }
    const px = (i / (n - 1)) * width;
    const py = height - y * (height / 2.5);
    pts.push([px, py]);
  }
  return pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
}

export function SplashPage({ onEnter }: { onEnter: () => void }) {
  const [progress, setProgress] = useState(0);
  const path = useMemo(() => makeSplashPath(1200, 200), []);

  useEffect(() => {
    const id = setInterval(() => setProgress((p) => Math.min(100, p + 3)), 60);
    return () => clearInterval(id);
  }, []);

  return (
    <div
      style={{
        position: "relative",
        minHeight: "100vh",
        overflow: "hidden",
        background: "var(--bg)",
        color: "var(--ink)",
      }}
    >
      <div className="aurora" />
      <div className="grid-bg-fine" style={{ position: "absolute", inset: 0, opacity: 0.7 }} />

      {/* big spectrum ghost */}
      <svg
        viewBox="0 0 1200 400"
        style={{
          position: "absolute",
          left: "50%",
          top: "50%",
          transform: "translate(-50%, -30%)",
          width: "120%",
          opacity: 0.35,
          pointerEvents: "none",
        }}
      >
        <path
          d={path}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2"
          style={{ filter: "drop-shadow(0 0 14px var(--glow-a))" }}
        />
      </svg>

      <div
        style={{
          position: "absolute",
          top: 24,
          left: 28,
          right: 28,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          zIndex: 2,
        }}
      >
        <Logo variant="d" size={24} withWordmark showTag />
        <div className="chip muted">v{import.meta.env.VITE_APP_VERSION ?? "4.2.0"} · BUILD 2601</div>
      </div>

      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          flexDirection: "column",
          textAlign: "center",
          padding: "0 24px",
          zIndex: 2,
        }}
      >
        <div className="eyebrow" style={{ marginBottom: 16, letterSpacing: "0.3em" }}>
          RAMAN SPECTROSCOPY · ANALYSIS SUITE
        </div>
        <h1
          style={{
            fontFamily: "var(--font-serif)",
            fontWeight: 300,
            fontSize: "clamp(48px, 8vw, 96px)",
            margin: 0,
            letterSpacing: "-0.03em",
            lineHeight: 0.95,
          }}
        >
          Spectra<span style={{ color: "var(--accent)" }}>.</span>
        </h1>
        <p
          style={{
            maxWidth: 560,
            margin: "24px 0 40px",
            color: "var(--ink-muted)",
            fontSize: 16,
            lineHeight: 1.6,
          }}
        >
          Multi-peak deconvolution, spatial mapping and a local AI research assistant — for scientists who need reproducible answers, not guesses.
        </p>
        <div style={{ width: 360, position: "relative" }}>
          <div
            style={{
              height: 2,
              background: "var(--line)",
              borderRadius: 2,
              overflow: "hidden",
              position: "relative",
            }}
          >
            <div
              style={{
                width: `${progress}%`,
                height: "100%",
                background: "var(--accent)",
                boxShadow: "0 0 12px var(--glow-a)",
                transition: "width 60ms linear",
              }}
            />
          </div>
          <div
            className="mono"
            style={{
              marginTop: 10,
              display: "flex",
              justifyContent: "space-between",
              fontSize: 11,
              color: "var(--ink-muted)",
              letterSpacing: "0.1em",
            }}
          >
            <span>INITIALIZING · LMFIT · OLLAMA</span>
            <span>{String(progress).padStart(3, "0")}%</span>
          </div>
        </div>
        <button className="btn accent" style={{ marginTop: 48 }} onClick={onEnter} type="button">
          Enter workspace <ChevronRight size={14} />
        </button>
      </div>

      <div
        style={{
          position: "absolute",
          bottom: 18,
          left: 28,
          right: 28,
          display: "flex",
          justifyContent: "space-between",
          fontFamily: "var(--font-mono)",
          fontSize: 10,
          color: "var(--ink-dim)",
          letterSpacing: "0.12em",
          textTransform: "uppercase",
          zIndex: 2,
        }}
      >
        <span>© 2026 · Spectra Analysis Suite</span>
        <span>Local-first · No telemetry</span>
      </div>
    </div>
  );
}
