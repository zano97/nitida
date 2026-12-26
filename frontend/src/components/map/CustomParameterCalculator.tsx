import { useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Calculator, Loader2, X } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { parameterLabel, peakName } from "@/components/map/parameterNames";
import { refreshMap, useMapResults } from "@/components/map/useMapResults";
import { calculateCustomParameter, removeCustomParameter } from "@/api/map";
import type { PeakShape } from "@/types/api";

type Formula = [label: string, expression: string];

/** Formulas for the peaks of this map. The area under a peak depends on its shape. */
export function quickFormulas(shape: PeakShape, count: number, names: string[]): Formula[] {
  const gaussian = "sqrt(pi / log(2)) / 2";
  const area = (n: number) => {
    const size = `peak${n}_amp * peak${n}_fwhm`;
    if (shape === "lorentzian") return `pi / 2 * ${size}`;
    if (shape === "gaussian") return `${gaussian} * ${size}`;
    return `${size} * (peak${n}_eta * pi / 2 + (1 - peak${n}_eta) * ${gaussian})`;
  };
  const peaks = Array.from({ length: count }, (_, i) => i + 1);
  const name = (n: number) => peakName(n - 1, names);
  const pairs: Formula[] = [
    [`${name(1)} / ${name(2)} · height ratio`, "peak1_amp / peak2_amp"],
    [`${name(2)} − ${name(1)} · distance`, "peak2_pos - peak1_pos"],
    ["Sum of the heights", peaks.map((n) => `peak${n}_amp`).join(" + ")],
  ];
  return [...(count > 1 ? pairs : []), ...peaks.map((n): Formula => [`Area of ${name(n)}`, area(n)])];
}

/** A button that opens into a calculator for new parameters made from the ones of the map. */
export function CustomParameterCalculator({ onCalculated }: {
  /** The new parameter is in the map. */
  onCalculated: (parameter: string) => void;
}) {
  const qc = useQueryClient();
  const { run, parameters, formulaNames, ownFormulas, peakNames } = useMapResults();
  const [expanded, setExpanded] = useState(false);
  const [name, setName] = useState("");
  const [expression, setExpression] = useState("");
  const field = useRef<HTMLTextAreaElement>(null);

  const calculate = useMutation({
    mutationFn: () => calculateCustomParameter({ expression, name: name || undefined }),
    onSuccess: async (result) => {
      await refreshMap(qc, result.map_results_version);
      setName("");
      setExpression("");
      setExpanded(false);
      onCalculated(result.parameter);
    },
  });
  const restore = useMutation({
    mutationFn: (removed: { name: string; expression: string }) => calculateCustomParameter(removed),
    onSuccess: (result) => refreshMap(qc, result.map_results_version),
  });
  const remove = useMutation({
    mutationFn: (own: { name: string; expression: string }) => removeCustomParameter(own.name),
    onSuccess: (result, removed) => {
      toast(`“${removed.name}” removed`, { duration: 10_000, action: { label: "Undo", onClick: () => restore.mutate(removed) } });
      return refreshMap(qc, result.map_results_version, removed.name);
    },
  });

  /** Puts `snippet` where the caret is: the field remembers it when a button takes the focus. */
  const insert = (snippet: string) => {
    const { selectionStart, selectionEnd } = field.current!;
    const before = expression.slice(0, selectionStart);
    const after = expression.slice(selectionEnd);
    const padded = (/\S$/.test(before) ? " " : "") + snippet + (/^\S/.test(after) ? " " : "");
    setExpression(before + padded + after);
    const caret = before.length + padded.length;
    requestAnimationFrame(() => {
      field.current?.focus();
      field.current?.setSelectionRange(caret, caret);
    });
  };
  const chips = (items: Formula[]) => (
    <div className="flex max-h-32 flex-wrap gap-1 overflow-y-auto">
      {items.map(([label, snippet]) => (
        <button key={label + snippet} type="button" onClick={() => insert(snippet)} title={`Insert ${snippet}`}
          className="rounded border bg-muted/50 px-2 py-0.5 text-[11px] hover:border-primary/30 hover:bg-primary/10">
          {label}
        </button>
      ))}
    </div>
  );

  const ready = !!expression.trim() && !calculate.isPending;

  if (!expanded) {
    return (
      <Button size="sm" variant="outline" className="w-full" onClick={() => setExpanded(true)}>
        <Calculator className="h-3.5 w-3.5" /> Add custom parameter
      </Button>
    );
  }
  return (
    <div className="space-y-3 rounded-lg border border-primary/30 p-3 shadow-lg">
      <Button size="sm" variant="ghost" className="w-full" onClick={() => setExpanded(false)}>
        <Calculator className="h-3.5 w-3.5" /> Custom parameter calculator
      </Button>
      {Object.keys(ownFormulas).length > 0 && (
        <div className="space-y-1">
          <p className="text-xs font-medium">
            Yours <span className="font-normal text-muted-foreground">(calculated again on every new map)</span>
          </p>
          <ul className="max-h-32 overflow-y-auto">
            {Object.entries(ownFormulas).map(([own, formula]) => (
              <li key={own} className="flex items-center gap-1 text-xs">
                <button type="button" title={`Change ${own}`} onClick={() => { setName(own); setExpression(formula); }}
                  className="min-w-0 flex-1 truncate rounded px-1 py-0.5 text-left hover:bg-primary/10">
                  {own} <span className="font-mono text-[11px] text-muted-foreground">= {formula}</span>
                </button>
                <Button size="xs" variant="ghost" aria-label={`Remove ${own}`} title={`Remove ${own}`}
                  onClick={() => remove.mutate({ name: own, expression: formula })} disabled={remove.isPending}>
                  <X className="h-3 w-3" />
                </Button>
              </li>
            ))}
          </ul>
        </div>
      )}
      {run && (
        <div className="space-y-1.5">
          <p className="text-xs font-medium">Formulas <span className="font-normal text-muted-foreground">(click to insert)</span></p>
          {chips(quickFormulas(run.spec.peak_shape, run.spec.num_peaks, peakNames))}
        </div>
      )}
      <div className="space-y-1.5">
        <p className="text-xs font-medium">Parameters <span className="font-normal text-muted-foreground">(click to insert)</span></p>
        {chips(parameters.map((p, i): Formula => [parameterLabel(p, peakNames), formulaNames[i] ?? p]))}
      </div>
      <div>
        <Label className="text-xs" htmlFor="custom-expression">Formula</Label>
        <Textarea id="custom-expression" ref={field} value={expression} onChange={(e) => setExpression(e.target.value)}
          rows={2} placeholder="peak1_amp / peak2_amp" className="mt-0.5 font-mono text-xs" />
        <p className="mt-1 text-xs text-muted-foreground">
          Use + - * / ^ and sqrt, log (natural), log10, exp, sin, cos, pi, e. The height is called amp.
        </p>
      </div>
      <div className="flex items-end gap-2">
        <div className="flex-1">
          <Label className="text-xs" htmlFor="custom-name">Name (optional)</Label>
          <Input id="custom-name" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. area_ratio"
            onKeyDown={(e) => { if (e.key === "Enter" && ready) calculate.mutate(); }} className="mt-0.5 h-8 text-xs" />
        </div>
        <Button size="sm" onClick={() => calculate.mutate()} disabled={!ready}>
          {calculate.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Calculator className="h-3.5 w-3.5" />}
          Calculate
        </Button>
      </div>
    </div>
  );
}
