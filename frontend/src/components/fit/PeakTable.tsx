import { useEffect, useRef, useState } from "react";
import {
  ArrowDownUp, Loader2, MousePointerClick, Plus, Trash2, Undo2, Wand2, X,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Panel } from "@/components/ui/Panel";
import { Segmented } from "@/components/ui/Segmented";
import { Switch } from "@/components/ui/switch";
import { DENSE_INPUT, NumberInput, OptionalNumberInput } from "@/components/common/NumberInput";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { useAppStore } from "@/store/appStore";
import {
  enabledPeaks, inkOn, invalidLimits, MAX_PEAKS, peakColor, rigidLimits, typicalWidth, type PeakRow,
} from "@/lib/peakModel";
import type { LimitName, LimitPair } from "@/types/api";
import { OutsidePeaks } from "./OutsidePeaks";

const LIMIT_LABELS: Record<LimitName, string> = { position: "position", width: "FWHM", amplitude: "height" };
const LIMIT_ORDER = ["position", "width", "amplitude"] as const;
const COLUMNS = "16px 24px minmax(0,1fr) 72px 60px 22px";
// Positions have the most digits, e.g. 1582.25.
const LIMIT_COLUMNS = "1.4fr 1fr 1fr";
const HEAD = { fontSize: "var(--fs-xxs)", color: "var(--ink-muted)" };

interface PeakTableProps {
  /** The part of the spectrum that is fitted: a new row starts in it, and a peak outside it cannot be fitted. */
  shiftRange?: [number, number];
  /** The table is also for the pixels of a map. */
  forMap: boolean;
  detecting: boolean;
  /** Clicks on the spectrum add peaks. */
  adding: boolean;
  onAddingChange: (adding: boolean) => void;
  onDetect: () => void;
  /** The sensitivity or the number of peaks changed. */
  onDetectionChange: () => void;
  onActivePeak: (id: string | null) => void;
}

/** The peaks to fit: found, typed or clicked, with their limits. */
export function PeakTable({
  shiftRange, forMap, detecting, adding, onAddingChange, onDetect, onDetectionChange, onActivePeak,
}: PeakTableProps) {
  const peaks = useAppStore((s) => s.peaks);
  const canUndo = useAppStore((s) => s.peakHistory.length > 0);
  const rigid = useAppStore((s) => s.useRigidConstraints);
  const maxShift = useAppStore((s) => s.maxShift);
  const custom = useAppStore((s) => s.peakColors);
  const { setPeaks, addPeak, undoPeaks, setUseRigidConstraints, setMaxShift } = useAppStore.getState();

  // A row added by hand is typed straight away: its position gets the focus.
  const [typing, setTyping] = useState<string | null>(null);
  const addRow = () => {
    const [low, high] = shiftRange ?? [0, 1000];
    addPeak({ position: (low + high) / 2, width: typicalWidth(peaks) });
    setTyping(useAppStore.getState().peaks[peaks.length].id);
  };

  const active = enabledPeaks(peaks);
  const wrong = rigid ? active.filter((p) => invalidLimits(p).length) : [];
  const full = peaks.length >= MAX_PEAKS;
  const sorted = peaks.every((p, i) => i === 0 || peaks[i - 1].position <= p.position);

  return (
    <Panel
      title="Peaks"
      sub={peaks.length ? `${active.length} of ${peaks.length} in the fit` : "Start values"}
      right={
        <>
          <Button size="sm" variant="ghost" disabled={!canUndo} onClick={undoPeaks}
            title="Undo the last change of the table (Ctrl/Cmd+Z)" aria-label="Undo">
            <Undo2 className="h-3.5 w-3.5" />
          </Button>
          <Button size="sm" variant="ghost" disabled={sorted} title="Order by position" aria-label="Order by position"
            onClick={() => setPeaks([...peaks].sort((a, b) => a.position - b.position))}>
            <ArrowDownUp className="h-3.5 w-3.5" />
          </Button>
          <Button size="sm" variant="ghost" disabled={!peaks.length} onClick={() => setPeaks([])}
            title="Remove every peak" aria-label="Remove every peak">
            <Trash2 className="h-3.5 w-3.5" />
          </Button>
        </>
      }
      bodyClassName="space-y-3"
    >
      <div className="grid grid-cols-3 gap-2">
        <Button size="sm" variant="outline" onClick={onDetect} disabled={detecting}
          title="Find the peaks of this spectrum and put them in the table">
          {detecting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Wand2 className="h-3.5 w-3.5" />}
          Auto-detect
        </Button>
        <Button size="sm" variant={adding ? "accent" : "outline"} aria-pressed={adding} disabled={full}
          onClick={() => onAddingChange(!adding)}
          title={full ? `The table holds at most ${MAX_PEAKS} peaks` : "Then click on the spectrum where the peaks are"}>
          <MousePointerClick className="h-3.5 w-3.5" />
          {adding ? "Done" : "Click to add"}
        </Button>
        <Button size="sm" variant="outline" onClick={addRow} disabled={full}
          title={full ? `The table holds at most ${MAX_PEAKS} peaks` : "Add a row and type its position"}>
          <Plus className="h-3.5 w-3.5" /> Type one
        </Button>
      </div>

      <DetectionOptions onChange={onDetectionChange} />

      <OutsidePeaks range={shiftRange} />

      {peaks.length === 0 ? (
        <p className="rounded-md border border-dashed px-3 py-6 text-center text-sm text-muted-foreground">
          No peaks yet. Auto-detect them, click them on the spectrum, or type their positions.
        </p>
      ) : (
        <div>
          <div className="mono border-b pb-1.5 pr-2" style={HEAD}>
            <div className="grid items-center gap-2" style={{ gridTemplateColumns: COLUMNS }}>
              <span />
              <span className="text-center">#</span>
              <span>Name</span>
              <span>Position</span>
              <span>FWHM</span>
              <span />
            </div>
            {rigid && (
              <div className="mt-1 grid gap-1.5 pl-6" style={{ gridTemplateColumns: LIMIT_COLUMNS }}>
                {LIMIT_ORDER.map((limit) => <span key={limit} className="truncate first-letter:uppercase">{LIMIT_LABELS[limit]} min–max</span>)}
              </div>
            )}
          </div>
          <div className="overflow-y-auto pr-2" style={{ maxHeight: `max(260px, calc(100vh - ${rigid ? 330 : 565}px))` }}
            onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) onActivePeak(null); }}>
            {peaks.map((peak) => {
              const index = active.indexOf(peak);
              return (
                <Row key={peak.id} peak={peak} rigid={rigid}
                  number={index < 0 ? null : index + 1}
                  color={index < 0 ? null : peakColor(index, custom)}
                  focusPosition={typing === peak.id}
                  onFocus={() => { onActivePeak(peak.id); setTyping(null); }}
                />
              );
            })}
          </div>
        </div>
      )}

      <div className="space-y-3 border-t pt-3">
        <div className="flex items-center justify-between gap-3">
          <label htmlFor="rigid-limits" className="cursor-pointer">
            <span className="block text-sm font-medium">Rigid limits</span>
            <span className="block text-xs text-muted-foreground">
              {!rigid ? "Set a minimum and a maximum for each peak."
                : forMap ? "No fit, on any map pixel, goes outside them." : "The fit never goes outside them."}
            </span>
          </label>
          <Switch id="rigid-limits" checked={rigid} onCheckedChange={setUseRigidConstraints} />
        </div>
        {rigid ? (
          <LimitsForAll />
        ) : (
          <div className="flex items-center justify-between gap-3">
            <label htmlFor="max-shift" className="text-xs text-muted-foreground">
              Peaks may move from their start by at most ± (cm⁻¹)
            </label>
            <OptionalNumberInput id="max-shift" value={maxShift} onChange={setMaxShift} min={0}
              placeholder="auto" dense className="w-20 shrink-0" />
          </div>
        )}
      </div>

      {wrong.length > 0 && (
        <p className="text-xs" style={{ color: "var(--viz-err)" }} role="alert">
          {wrong.map((p) => `Peak ${active.indexOf(p) + 1}: the minimum ${invalidLimits(p)
            .map((name) => LIMIT_LABELS[name]).join(" and ")} is above the maximum.`).join(" ")}
        </p>
      )}
    </Panel>
  );
}

function DetectionOptions({ onChange }: { onChange: () => void }) {
  const sensitivity = useAppStore((s) => s.peakSensitivity);
  const minWidth = useAppStore((s) => s.minPeakWidth);
  const count = useAppStore((s) => s.detectCount);
  const setDetection = useAppStore((s) => s.setDetection);
  const set = (change: Parameters<typeof setDetection>[0]) => {
    setDetection(change);
    onChange();
  };
  return (
    <details className="rounded-md border bg-muted/10 px-3 py-2">
      <summary className="cursor-pointer text-xs text-muted-foreground">
        Auto-detect looks for {count === null ? `peaks above ${Math.round(sensitivity * 100)}% of the tallest`
          : count === 1 ? "exactly 1 peak" : `exactly ${count} peaks`}
        {minWidth > 0 && `, at least ${minWidth} cm⁻¹ wide`}
      </summary>
      <div className="mt-3 space-y-3">
        <Segmented fullWidth value={count === null ? "height" : "count"}
          options={[{ value: "height", label: "By height" }, { value: "count", label: "Exact number" }]}
          onChange={(v) => set({ detectCount: v === "height" ? null : useAppStore.getState().peaks.length || 2 })} />
        {count === null ? (
          <SliderWithValue label="Smallest peak" value={Math.round(sensitivity * 100)}
            onChange={(v) => set({ peakSensitivity: v / 100 })} min={1} max={100} suffix="% of the tallest" />
        ) : (
          <div className="flex items-center justify-between gap-3">
            <label htmlFor="detect-count" className="text-sm">Number of peaks</label>
            <NumberInput id="detect-count" value={count} min={1} max={MAX_PEAKS} dense className="w-20"
              onChange={(v) => set({ detectCount: Math.round(v) })} />
          </div>
        )}
        <div className="flex items-center justify-between gap-3">
          <label htmlFor="detect-width" className="text-sm">Smallest FWHM (cm⁻¹)</label>
          <NumberInput id="detect-width" value={minWidth} min={0} dense className="w-20"
            onChange={(v) => set({ minPeakWidth: v })} />
        </div>
      </div>
    </details>
  );
}

interface RowProps {
  peak: PeakRow;
  /** Number and colour in the fit; null = left out of it. */
  number: number | null;
  color: string | null;
  rigid: boolean;
  focusPosition: boolean;
  onFocus: () => void;
}

function Row({ peak, number, color, rigid, focusPosition, onFocus }: RowProps) {
  const updatePeak = useAppStore((s) => s.updatePeak);
  const removePeak = useAppStore((s) => s.removePeak);
  const row = useRef<HTMLDivElement>(null);
  const positionId = `peak-${peak.id}`;
  useEffect(() => {
    if (!focusPosition) return;
    row.current?.scrollIntoView?.({ block: "nearest" });
    const input = row.current?.querySelector<HTMLInputElement>(`#${positionId}`);
    input?.focus();
    input?.select();
  }, [focusPosition, positionId]);

  const name = peak.label || (number ? `peak ${number}` : `the peak at ${peak.position}`);
  const automatic = rigidLimits(peak);
  const wrong = invalidLimits(peak);
  const setLimit = (limit: LimitName, end: 0 | 1, value: number | null) => {
    const pair: LimitPair = [...peak.limits[limit]];
    pair[end] = value;
    updatePeak(peak.id, { limits: { ...peak.limits, [limit]: pair } });
  };

  return (
    <div ref={row} onFocus={onFocus} className="border-b py-1.5 last:border-b-0" style={{ opacity: peak.enabled ? 1 : 0.5 }}>
      <div className="grid items-center gap-2" style={{ gridTemplateColumns: COLUMNS }}>
        <Checkbox checked={peak.enabled} aria-label={`Fit ${name}`} title="Untick to leave this peak out of the fit"
          onCheckedChange={(v) => updatePeak(peak.id, { enabled: v === true })} />
        <span className="mono inline-flex h-5 items-center justify-center rounded text-xs font-medium"
          style={color ? { background: color, color: inkOn(color) }
            : { background: "var(--bg-sunken)", color: "var(--ink-muted)" }}>
          {number ?? "–"}
        </span>
        <LabelInput value={peak.label} aria-label={`Name of ${name}`}
          onCommit={(label) => updatePeak(peak.id, { label })} />
        <NumberInput id={positionId} value={peak.position} dense aria-label={`Position of ${name}`}
          onChange={(position) => updatePeak(peak.id, { position })} />
        <NumberInput value={peak.width} min={0.01} step={0.5} dense aria-label={`FWHM of ${name}`}
          onChange={(width) => updatePeak(peak.id, { width })} />
        <Button size="icon" className="xs" variant="ghost" onClick={() => removePeak(peak.id)} title={`Remove ${name}`} aria-label={`Remove ${name}`}>
          <X className="h-3.5 w-3.5" />
        </Button>
      </div>
      {rigid && (
        <div className="mt-1 grid gap-1.5 pl-6" style={{ gridTemplateColumns: LIMIT_COLUMNS }}>
          {LIMIT_ORDER.map((limit) => (
            <div key={limit} className="grid grid-cols-2 gap-0.5">
              {([0, 1] as const).map((end) => (
                <OptionalNumberInput key={end} value={peak.limits[limit][end]} dense className="[&_input]:px-1"
                  onChange={(v) => setLimit(limit, end, v)}
                  placeholder={automatic[limit][end]?.toString() ?? "free"}
                  min={limit === "position" ? undefined : 0}
                  aria-label={`${end ? "Maximum" : "Minimum"} ${LIMIT_LABELS[limit]} of ${name}`}
                  aria-invalid={wrong.includes(limit)}
                  style={wrong.includes(limit) ? { borderColor: "var(--viz-err)" } : undefined}
                />
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** One undo step per name, not one per letter. */
function LabelInput({ value, onCommit, ...props }: {
  value: string; onCommit: (value: string) => void; "aria-label": string;
}) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <Input {...props} value={text} className={DENSE_INPUT} placeholder="name" maxLength={60} autoComplete="off"
      onChange={(e) => setText(e.target.value)}
      onBlur={() => text !== value && onCommit(text)}
      onKeyDown={(e) => {
        if (e.key === "Enter" && text !== value) onCommit(text);
        else if (e.key === "Escape") setText(value);
      }}
    />
  );
}

/** The same limits for every peak, one quantity at a time. */
function LimitsForAll() {
  const setPeaks = useAppStore((s) => s.setPeaks);
  const [shift, setShift] = useState<number | null>(10);
  const [width, setWidth] = useState<LimitPair>([null, null]);
  const [height, setHeight] = useState<LimitPair>([null, null]);

  const setAll = (limit: LimitName, pairFor: (peak: PeakRow) => LimitPair) =>
    setPeaks(useAppStore.getState().peaks.map((p) => ({ ...p, limits: { ...p.limits, [limit]: pairFor(p) } })));
  const cents = (v: number) => Math.round(v * 100) / 100;

  const pair = (what: string, value: LimitPair, onChange: (v: LimitPair) => void) => (
    <div className="grid grid-cols-2 gap-1">
      <OptionalNumberInput value={value[0]} min={0} dense placeholder="min" aria-label={`Minimum ${what} for every peak`}
        onChange={(v) => onChange([v, value[1]])} />
      <OptionalNumberInput value={value[1]} min={0} dense placeholder="max" aria-label={`Maximum ${what} for every peak`}
        onChange={(v) => onChange([value[0], v])} />
    </div>
  );
  const line = (label: string, field: React.ReactNode, apply: () => void, invalid = false) => (
    <>
      <span className="text-xs">{label}</span>
      {field}
      <Button size="xs" variant="outline" onClick={apply} disabled={invalid}>Set all</Button>
    </>
  );

  return (
    <details className="rounded-md border bg-muted/10 px-3 py-2">
      <summary className="cursor-pointer text-xs font-medium">Limits for all peaks at once</summary>
      <div className="mt-3 grid items-center gap-2" style={{ gridTemplateColumns: "auto minmax(0,1fr) auto" }}>
        {line("Position ± cm⁻¹",
          <OptionalNumberInput value={shift} min={0} dense placeholder="auto" aria-label="Position limit for every peak, plus or minus"
            onChange={setShift} />,
          () => setAll("position", (p) => (shift === null ? [null, null] : [cents(p.position - shift), cents(p.position + shift)])))}
        {line("FWHM", pair("FWHM", width, setWidth), () => setAll("width", () => width),
          width[0] !== null && width[1] !== null && width[0] > width[1])}
        {line("Height", pair("height", height, setHeight), () => setAll("amplitude", () => height),
          height[0] !== null && height[1] !== null && height[0] > height[1])}
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        Leave a field empty for the automatic limit: position ± 10 cm⁻¹, FWHM from half to twice
        the start, height free.
      </p>
    </details>
  );
}
