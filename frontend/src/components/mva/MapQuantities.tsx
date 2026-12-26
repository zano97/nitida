import { useState } from "react";
import { Plus, Trash2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { parameterLabel } from "@/components/map/parameterNames";
import { useMapResults } from "@/components/map/useMapResults";
import type { Quantities } from "./state";

/** Takes parameters of the map, and formulas made of them. */
export function MapQuantities({ value: { selected, derived }, onChange }: {
  value: Quantities;
  onChange: (changed: Partial<Quantities>) => void;
}) {
  const { parameters, formulaNames, peakNames } = useMapResults();
  const [name, setName] = useState("");
  const [expression, setExpression] = useState("");
  const toggle = (parameter: string) =>
    onChange({ selected: parameters.filter((p) => selected.includes(p) !== (p === parameter)) });
  const add = () => {
    onChange({ derived: [...derived, { name: name.trim(), expression }] });
    setName("");
    setExpression("");
  };
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1">
        {parameters.map((p) => (
          <button key={p} type="button" aria-pressed={selected.includes(p)} onClick={() => toggle(p)}
            className={"rounded border px-2 py-0.5 text-[11px] transition " +
              (selected.includes(p) ? "border-primary bg-primary text-primary-foreground" : "bg-background hover:bg-muted")}>
            {parameterLabel(p, peakNames)}
          </button>
        ))}
        <Button size="sm" variant="ghost" onClick={() => onChange({ selected: parameters })}>All</Button>
        <Button size="sm" variant="ghost" onClick={() => onChange({ selected: [] })}>None</Button>
      </div>
      <details className="rounded-md border bg-muted/20 px-3 py-2" open={derived.length > 0}>
        <summary className="cursor-pointer text-xs font-semibold">Formulas (optional)</summary>
        <div className="mt-2 space-y-2">
          <div className="flex flex-wrap gap-1">
            {parameters.map((p, i) => (
              <button key={p} type="button" title={`Insert ${formulaNames[i] ?? p}`}
                onClick={() => setExpression((e) => `${e.trimEnd()} ${formulaNames[i] ?? p}`.trimStart())}
                className="rounded border bg-muted/50 px-2 py-0.5 text-[11px] hover:border-primary/30 hover:bg-primary/10">
                {parameterLabel(p, peakNames)}
              </button>
            ))}
          </div>
          <div className="flex gap-2">
            <Input aria-label="Name of the formula" placeholder="Name, e.g. height ratio" className="h-8 w-44 text-xs"
              value={name} onChange={(e) => setName(e.target.value)} />
            <Input aria-label="Formula" placeholder="peak1_amp / peak2_amp" className="h-8 flex-1 font-mono text-xs"
              value={expression} onChange={(e) => setExpression(e.target.value)} />
            <Button size="sm" onClick={add} disabled={!name.trim() || !expression.trim()}>
              <Plus className="h-3.5 w-3.5" /> Add
            </Button>
          </div>
          <ul className="space-y-1">
            {derived.map((formula, i) => (
              <li key={i} className="flex items-center justify-between rounded bg-background px-2 py-1 text-xs">
                <span><b>{formula.name}</b> <span className="font-mono text-muted-foreground">= {formula.expression}</span></span>
                <button type="button" aria-label={`Remove ${formula.name}`} className="p-0.5 hover:text-destructive"
                  onClick={() => onChange({ derived: derived.filter((_, other) => other !== i) })}>
                  <Trash2 className="h-3 w-3" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      </details>
    </div>
  );
}
