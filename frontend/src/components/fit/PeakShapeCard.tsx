import type { PeakShape } from "@/types/api";

type Option = {
  value: PeakShape;
  name: React.ReactNode;
  hint: string;
};

const OPTIONS: Option[] = [
  {
    value: "lorentzian",
    name: "Lorentzian",
    hint: "Sharp natural-linewidth profile — standard for most Raman peaks.",
  },
  {
    value: "gaussian",
    name: "Gaussian",
    hint: "Faster drop in the wings — good for instrumentally broadened peaks.",
  },
  {
    value: "voigt",
    name: (
      <>
        Pseudo-Voigt <span style={{ color: "var(--ink-muted)", fontWeight: 400 }}>(η·L + (1−η)·G)</span>
      </>
    ),
    hint: "Mix of Lorentzian and Gaussian with a fitted mixing η ∈ [0,1].",
  },
];

/**
 * Peak-lineshape picker rendered as Spectra radio-cards, matching the
 * Background Method panel. Same component is used on FitPage and MapPage so
 * changing it in one place propagates automatically via `appStore.peakShape`.
 */
export function PeakShapeCard({
  value,
  onChange,
}: {
  value: PeakShape;
  onChange: (s: PeakShape) => void;
}) {
  return (
    <section className="panel">
      <header>
        <h3>Peak shape</h3>
        <span className="panel-sub">Lineshape</span>
      </header>
      <div className="panel-body space-y-2">
        <p className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.04em", marginTop: -2, marginBottom: 6 }}>
          Used by both single-fit and map fit.
        </p>
        {OPTIONS.map((opt) => {
          const active = value === opt.value;
          return (
            <button
              key={opt.value}
              type="button"
              onClick={() => onChange(opt.value)}
              className="w-full text-left cursor-pointer transition-all"
              style={{
                padding: "10px 12px",
                borderRadius: "var(--radius-sm)",
                border: `1px solid ${active ? "var(--accent)" : "var(--line)"}`,
                background: active ? "color-mix(in oklch, var(--accent) 10%, var(--panel-bg))" : "var(--panel-bg)",
                display: "flex",
                alignItems: "flex-start",
                gap: 10,
              }}
            >
              <span
                style={{
                  width: 14,
                  height: 14,
                  borderRadius: "50%",
                  border: `2px solid ${active ? "var(--accent)" : "var(--line-strong)"}`,
                  position: "relative",
                  flexShrink: 0,
                  marginTop: 2,
                }}
              >
                {active && (
                  <span
                    style={{
                      position: "absolute",
                      inset: 2,
                      background: "var(--accent)",
                      borderRadius: "50%",
                    }}
                  />
                )}
              </span>
              <span className="flex-1">
                <span style={{ display: "block", fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>
                  {opt.name}
                </span>
                <span style={{ display: "block", fontSize: 11, color: "var(--ink-muted)", lineHeight: 1.5, marginTop: 2 }}>
                  {opt.hint}
                </span>
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
