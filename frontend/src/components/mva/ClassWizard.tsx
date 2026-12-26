import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Plus, Trash2, Wand2 } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NumberInput } from "@/components/common/NumberInput";
import { Notices } from "@/components/map/Notices";
import { ParameterSelect } from "@/components/map/ParameterSelect";
import { pixelCount } from "@/components/map/modelText";
import { parameterLabel } from "@/components/map/parameterNames";
import { useMapResults } from "@/components/map/useMapResults";
import { getDataInfo } from "@/api/data";
import { getValues } from "@/api/mva";
import { useAppStore } from "@/store/appStore";
import { ButtonChoice, WholeNumberInput } from "./controls";
import { classColor } from "./methods";
import type { SpectraClass } from "./state";

const spectra = (n: number) => (n === 1 ? "1 spectrum" : `${n} spectra`);
const WAYS: ["split" | "parameter" | "manual", string][] = [["split", "Split evenly"], ["parameter", "By parameter"], ["manual", "Manual ranges"]];
/** So many names can be shown to be clicked. */
const MOST_NAMES = 60;

/** Which spectra belong to which class. They are counted from 0, in the order of the file. */
export function ClassWizard({ count }: { count: number }) {
  const classes = useAppStore((s) => s.mva.supervised.classes);
  const setMva = useAppStore((s) => s.setMva);
  const setClasses = (changed: SpectraClass[]) => setMva({ supervised: { classes: changed } });
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  // The parameters are those of a map: a collection of spectra never has them.
  const ways = info?.data_mode === "collection" ? WAYS.filter(([way]) => way !== "parameter") : WAYS;
  const names = info?.spectrum_names ?? [];
  const [way, setWay] = useState<(typeof WAYS)[number][0]>("manual");
  return (
    <div className="space-y-3 rounded-md border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1 text-xs font-semibold">
          <Wand2 className="h-3.5 w-3.5 text-primary" /> Classes
        </span>
        <ButtonChoice value={way} onChange={setWay} choices={ways} />
      </div>
      {way === "split" && <SplitEvenly count={count} onSplit={setClasses} />}
      {way === "parameter" && <ByParameter onSplit={setClasses} />}
      {way === "manual" && (
        <ManualRanges count={count} names={names.length <= MOST_NAMES ? names : []} classes={classes}
          onAdd={(added) => setClasses([...classes, added])} />
      )}
      <Notices lines={useOtherMap(classes)} />
      <ul className="space-y-1">
        {classes.map(({ name, row_ids }, i) => (
          <li key={i} className="flex items-center justify-between rounded bg-background px-2 py-1 text-xs">
            <span className="flex min-w-0 items-center gap-2">
              <span className="h-3 w-3 shrink-0 rounded" style={{ background: classColor(i) }} />
              <span className="truncate font-semibold">{name}</span>
              <span className="shrink-0 text-muted-foreground">{spectra(row_ids.length)}</span>
            </span>
            <button type="button" aria-label={`Remove ${name}`} className="p-0.5 hover:text-destructive"
              onClick={() => setClasses(classes.filter((_, other) => other !== i))}>
              <Trash2 className="h-3 w-3" />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** The values of a parameter of the map on screen, by pixel number. */
function useValues(parameter: string) {
  const { parameters, version } = useMapResults();
  const { data } = useQuery({
    queryKey: ["mva", "values", parameter, version],
    queryFn: () => getValues(parameter),
    enabled: parameters.includes(parameter),
  });
  return data?.values;
}

/** Classes made by a parameter stay as they are when the map is calculated again. This says so when they would be others. */
function useOtherMap(classes: SpectraClass[]): string[] {
  const ruled = useMemo(() => classes.filter(({ made_by }) => made_by), [classes]);
  const parameter = ruled[0]?.made_by!.parameter ?? "";
  const { parameters, isLoading } = useMapResults();
  const values = useValues(parameter);
  const changed = useMemo(
    () => !!values && ruled.some(({ row_ids, made_by }) => `${spectraWithin(values, made_by!)}` !== `${row_ids}`),
    [values, ruled],
  );
  if (!ruled.length || isLoading) return [];
  if (!parameters.includes(parameter)) return ["These classes were made from a parameter that the map no longer has."];
  return changed ? [
    "The map has changed since these classes were made from it: with its values of now they would have other spectra. Make them again by parameter to renew them.",
  ] : [];
}

function SplitEvenly({ count, onSplit }: { count: number; onSplit: (classes: SpectraClass[]) => void }) {
  const [parts, setParts] = useState(2);
  const [names, setNames] = useState("A, B, C, D, E, F");
  const split = () => {
    const given = names.split(",").map((name) => name.trim());
    const start = (part: number) => Math.ceil((part * count) / parts);
    onSplit(Array.from({ length: parts }, (_, part) => ({
      name: given[part] || `Class ${part + 1}`,
      row_ids: Array.from({ length: start(part + 1) - start(part) }, (_, i) => start(part) + i),
    })));
  };
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-end gap-3">
        <div className="w-36">
          <Label className="text-xs">Number of classes</Label>
          <WholeNumberInput aria-label="Number of classes" className="mt-1" value={parts} min={2} max={Math.min(count, 20)}
            onChange={(n) => n !== null && setParts(n)} />
        </div>
        <div className="min-w-[220px] flex-1">
          <Label className="text-xs">Names, separated by commas</Label>
          <Input aria-label="Names of the classes" className="mt-1" value={names} onChange={(e) => setNames(e.target.value)} />
        </div>
        <Button size="sm" onClick={split}>Split {spectra(count)}</Button>
      </div>
      <p className="text-xs text-muted-foreground">
        In the order of the file: the first spectra are the first class. This replaces the classes below.
      </p>
    </div>
  );
}

/** Enough digits to tell the values of a map apart, without the ones that only come from the computer. */
const short = (value: number) => Number(value.toPrecision(6));

function ByParameter({ onSplit }: { onSplit: (classes: SpectraClass[]) => void }) {
  const { parameters, peakNames, stale } = useMapResults();
  const [parameter, setParameter] = useState("");
  const values = useValues(parameter);
  const sorted = useMemo(
    () => (values ?? []).filter((v): v is number => v !== null).sort((a, b) => a - b),
    [values],
  );
  // Half of the spectra on each side, until the user types something else.
  const [typed, setTyped] = useState<number[]>();
  const limits = typed ?? (sorted.length ? [short(sorted[sorted.length >> 1])] : []);
  const range = sorted.length ? `The values go from ${short(sorted[0])} to ${short(sorted[sorted.length - 1])}.` : "";
  const withoutValue = values ? values.length - sorted.length : 0;

  const split = () => {
    const groups = classesBetween(values!, limits, parameter);
    const empty = groups.find((group) => !group.row_ids.length);
    if (empty) {
      toast.error(`No spectrum has a value ${empty.name}. ${range}`);
      return;
    }
    const label = parameterLabel(parameter, peakNames);
    onSplit(groups.map((group) => ({ ...group, name: `${label} ${group.name}` })));
  };

  if (!parameters.length) {
    return <p className="text-xs text-muted-foreground">The parameters are the result of the map analysis, and there is none yet.</p>;
  }
  return (
    <div className="space-y-2">
      <Notices lines={stale ? [
        "The background, the crop or the cosmic ray removal changed after the map analysis: its parameters are those of the spectra before. Run it again to renew them.",
      ] : []} />
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-[220px]">
          <Label className="text-xs">Parameter</Label>
          <ParameterSelect value={parameter} onChange={(chosen) => { setParameter(chosen); setTyped(undefined); }} />
        </div>
        {limits.map((limit, i) => (
          <div key={i} className="w-32">
            <Label className="text-xs">Limit {i + 1}</Label>
            <div className="flex items-center gap-1">
              <NumberInput aria-label={`Limit ${i + 1}`} value={limit}
                onChange={(value) => setTyped(limits.map((old, other) => (other === i ? value : old)))} />
              {limits.length > 1 && (
                <button type="button" aria-label={`Remove limit ${i + 1}`} className="p-0.5 hover:text-destructive"
                  onClick={() => setTyped(limits.filter((_, other) => other !== i))}>
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>
        ))}
        {limits.length > 0 && (
          <>
            <Button size="sm" variant="outline" onClick={() => setTyped([...limits, short(sorted[sorted.length - 1])])}>
              <Plus className="h-3.5 w-3.5" /> Limit
            </Button>
            <Button size="sm" onClick={split}>Make the classes</Button>
          </>
        )}
      </div>
      <p className="text-xs text-muted-foreground">
        One limit makes two classes: below it, and from it on. This replaces the classes below. {range}
        {withoutValue > 0 && ` ${pixelCount(withoutValue)} without a value will be in no class.`}
      </p>
    </div>
  );
}

/** The numbers of the spectra from one limit to below the next. A value that is equal to a limit is above it. */
const spectraWithin = (values: (number | null)[], { from = -Infinity, below = Infinity }: { from?: number; below?: number }) =>
  values.flatMap((value, pixel) => (value !== null && value >= from && value < below ? [pixel] : []));

/** The spectra on each side of the limits. */
export function classesBetween(values: (number | null)[], limits: number[], parameter: string): SpectraClass[] {
  const edges = [...new Set(limits)].sort((a, b) => a - b);
  return [undefined, ...edges].map((from, k) => {
    const below = edges[k];
    return {
      name: from === undefined ? `below ${below}` : below === undefined ? `from ${from} on` : `from ${from} to ${below}`,
      row_ids: spectraWithin(values, { from, below }),
      made_by: { parameter, from, below },
    };
  });
}

function ManualRanges({ count, names, classes, onAdd }: {
  count: number;
  /** What the spectra are called, if the file says it. */
  names: string[];
  classes: SpectraClass[];
  onAdd: (added: SpectraClass) => void;
}) {
  const [name, setName] = useState("");
  const [ranges, setRanges] = useState("");
  const typed = numbersIn(ranges, count);
  const toggle = (number: number, chosen: number[]) =>
    setRanges((chosen.includes(number) ? chosen.filter((other) => other !== number) : [...chosen, number]).join(", "));
  const add = () => {
    const row_ids = numbersIn(ranges, count);
    if (typeof row_ids === "string") {
      toast.error(row_ids);
      return;
    }
    onAdd({ name: name.trim(), row_ids });
    setName("");
    setRanges("");
  };
  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <Input aria-label="Name of the class" placeholder="Name of the class" className="h-8 w-44 text-xs"
          value={name} onChange={(e) => setName(e.target.value)} />
        <Input aria-label="Numbers of the spectra" placeholder="Spectra, e.g. 0-99, 150" className="h-8 flex-1 font-mono text-xs"
          value={ranges} onChange={(e) => setRanges(e.target.value)} />
        <Button size="sm" onClick={add} disabled={!name.trim() || !/\d/.test(ranges)}><Plus className="h-3.5 w-3.5" /> Add</Button>
      </div>
      {names.length > 0 && (
        <div className="flex flex-wrap gap-1" role="group" aria-label="Spectra of the file">
          {names.map((called, number) => {
            const its = classes.findIndex(({ row_ids }) => row_ids.includes(number));
            const chosen = Array.isArray(typed) && typed.includes(number);
            return (
              <button key={number} type="button" aria-pressed={chosen} disabled={its >= 0 || !Array.isArray(typed)}
                title={its >= 0 ? `In the class ${classes[its].name}` : undefined}
                onClick={() => Array.isArray(typed) && toggle(number, typed)}
                className={"inline-flex h-6 max-w-[220px] items-center gap-1.5 rounded border px-2 text-xs transition disabled:opacity-60 " +
                  (chosen ? "border-primary bg-primary text-primary-foreground" : "bg-background enabled:hover:bg-muted")}>
                {its >= 0 && <span className="h-2 w-2 shrink-0 rounded-sm" style={{ background: classColor(its) }} />}
                <span className="font-mono opacity-60">{number}</span>
                <span className="truncate">{called}</span>
              </button>
            );
          })}
        </div>
      )}
      <p className="text-xs text-muted-foreground">
        {names.length > 0 ? "Click the spectra of the class, or type their numbers."
          : `The spectra are numbered from 0 to ${count - 1}, in the order of the file. A click on a point or a pixel of a result shows its number.`}
      </p>
    </div>
  );
}

/** "0-99, 150" as numbers, or what is wrong with it. */
export function numbersIn(text: string, count: number): number[] | string {
  const numbers = new Set<number>();
  for (const part of text.split(/[,;]/).map((piece) => piece.trim()).filter(Boolean)) {
    const [, first, last = first] = /^(\d+)(?:\s*[-–]\s*(\d+))?$/.exec(part) ?? [];
    if (!first) return `"${part}" is not a number, nor a range like 0-99.`;
    const [low, high] = [Number(first), Number(last)].sort((a, b) => a - b);
    if (high >= count) return `The spectra are numbered from 0 to ${count - 1}: there is no ${high}.`;
    for (let n = low; n <= high; n++) numbers.add(n);
  }
  return [...numbers];
}
