import { Palette, Paintbrush } from "lucide-react";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { peakColor } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

/* Preset palettes. Each entry provides 8 colors — enough for most Raman fits
 * (D + G + 2D + a few shoulders). Extras loop back via modulo.  */
export const PEAK_PALETTES: Record<string, { label: string; hint: string; colors: string[] }> = {
  spectra: {
    label: "Spectra",
    hint: "brand · aurora palette",
    // Hues + chroma tuned to the --viz-1..6 design tokens + splash aurora dot.
    // Slightly desaturated so fills stay readable on both light and dark
    // backgrounds.
    colors: ["#5EBFAE", "#EA8966", "#B383D1", "#D9B155", "#7BB28A", "#7EA3E5", "#D06E68", "#A27A4E"],
  },
  publication: {
    label: "Publication",
    hint: "colour-blind safe · Okabe-Ito",
    colors: ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"],
  },
  viridis: {
    label: "Viridis",
    hint: "perceptually uniform",
    colors: ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58"],
  },
  tableau: {
    label: "Tableau",
    hint: "classic Tableau 10",
    colors: ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7"],
  },
};

interface PeakColorPickerProps {
  /** Names of the fitted peaks, one swatch each; empty = "Peak N". */
  names: string[];
}

export function PeakColorPicker({ names }: PeakColorPickerProps) {
  const peakColors = useAppStore((s) => s.peakColors);
  const setPeakColor = useAppStore((s) => s.setPeakColor);
  const applyPalette = useAppStore((s) => s.applyPeakPalette);
  const fillOpacity = useAppStore((s) => s.peakFillOpacity);
  const setFillOpacity = useAppStore((s) => s.setPeakFillOpacity);

  // Every peak gets a colour of the palette, also past its last one.
  const spread = (colors: string[]) =>
    Array.from({ length: Math.max(names.length, colors.length) }, (_, i) => colors[i % colors.length]);

  return (
    <details className="rounded-md border bg-muted/10 p-3">
      <summary className="cursor-pointer text-sm font-medium flex items-center gap-2">
        <Palette className="h-3.5 w-3.5" />
        Peak colours and fill
      </summary>

      <div className="mt-3 space-y-4">
        {/* Palette presets */}
        <div>
          <Label className="text-xs">Palette preset</Label>
          <div className="grid gap-2 mt-2" style={{ gridTemplateColumns: "repeat(2, 1fr)" }}>
            {Object.entries(PEAK_PALETTES).map(([key, p]) => (
              <button
                key={key}
                type="button"
                onClick={() => applyPalette(spread(p.colors))}
                className="panel text-left cursor-pointer transition-colors hover:border-accent-ink"
                style={{ padding: "8px 10px" }}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span style={{ fontSize: 12, fontWeight: 500, color: "var(--ink)" }}>
                    {p.label}
                  </span>
                  <span className="mono" style={{ fontSize: 9, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
                    {p.hint}
                  </span>
                </div>
                <div className="flex gap-1">
                  {p.colors.slice(0, 6).map((c, i) => (
                    <span
                      key={i}
                      style={{
                        display: "inline-block",
                        width: 14,
                        height: 14,
                        borderRadius: 3,
                        background: c,
                        border: "1px solid var(--line)",
                      }}
                    />
                  ))}
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Per-peak color pickers */}
        {names.length > 0 && (
          <div>
            <Label className="text-xs flex items-center gap-1.5">
              <Paintbrush className="h-3 w-3" /> Colour of each peak, by its number in the peak table
            </Label>
            <div className="grid gap-2 mt-2" style={{ gridTemplateColumns: "repeat(4, 1fr)" }}>
              {names.map((name, i) => (
                <div key={i} className="flex items-center gap-2">
                  <input
                    type="color"
                    value={peakColor(i, peakColors)}
                    onChange={(e) => setPeakColor(i, e.target.value)}
                    className="cursor-pointer"
                    style={{
                      width: 32,
                      height: 26,
                      borderRadius: "var(--radius-sm)",
                      border: "1px solid var(--line-strong)",
                      padding: 0,
                      background: "transparent",
                    }}
                    aria-label={`Colour of peak ${i + 1}${name ? ` (${name})` : ""}`}
                  />
                  <span className="mono truncate" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                    {i + 1}{name && ` · ${name}`}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Fill opacity — how intense the translucent area under each peak is.
            Plotly doesn't support true vertical gradients for scatter fills,
            so we give the user a direct knob instead of faking one. */}
        <div>
          <SliderWithValue
            label="Fill opacity"
            value={fillOpacity}
            onChange={setFillOpacity}
            min={0}
            max={1}
            step={0.01}
            precision={2}
          />
          <p className="mono mt-1" style={{ fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
            0 = no fill · 1 = fully opaque
          </p>
        </div>

        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => applyPalette([])}
        >
          Back to the standard colours
        </Button>
      </div>
    </details>
  );
}
