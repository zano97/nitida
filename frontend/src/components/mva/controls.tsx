/* The pieces that the panels of the page share. */
import { useReducer } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Loader2, Play, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { OptionalNumberInput, type OptionalNumberInputProps } from "@/components/common/NumberInput";
import { reasonOf } from "@/api/client";
import { stopJob } from "@/api/mva";
import { useAppStore } from "@/store/appStore";
import { DECOMPOSITIONS, fieldsOf, isOutdated, type Group, type Method } from "./methods";
import type { Decomposition, OptionValue, RunKey, Source } from "./state";
import { useJob, useRun } from "./useJob";

/** A list to choose from, with its label, and what the choice does if there is something to say. */
export function Choice<T extends string>({ label, value, choices, onChange, disabled, unavailable }: {
  label: string;
  value: T;
  choices: Record<T, string | Method>;
  onChange: (value: T) => void;
  disabled?: boolean;
  /** Is shown, but cannot be taken now. */
  unavailable?: (choice: T) => boolean;
}) {
  const chosen = choices[value];
  return (
    <div>
      <Label className="text-xs">{label}</Label>
      <Select value={value} onValueChange={(v) => onChange(v as T)} disabled={disabled}>
        <SelectTrigger aria-label={label} className="mt-1"><SelectValue /></SelectTrigger>
        <SelectContent>
          {(Object.entries(choices) as [T, string | Method][]).map(([choice, text]) => (
            <SelectItem key={choice} value={choice} disabled={unavailable?.(choice)}>
              {typeof text === "string" ? text : text.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {typeof chosen === "object" && <p className="mt-1 text-xs text-muted-foreground">{chosen.note}</p>}
    </div>
  );
}

/** Small buttons, one of them pressed. */
export function ButtonChoice<T extends string>({ value, choices, onChange }: {
  value: T;
  choices: [T, string][];
  onChange: (value: T) => void;
}) {
  return (
    <div className="flex flex-wrap gap-2">
      {choices.map(([choice, label]) => (
        <Button key={choice} size="sm" variant={choice === value ? "default" : "outline"} aria-pressed={choice === value}
          onClick={() => onChange(choice)}>
          {label}
        </Button>
      ))}
    </div>
  );
}

/** A number without decimals. A field that showed 3 is made again after "3.4", to show the 3 again. */
export function WholeNumberInput({ onChange, ...props }: OptionalNumberInputProps) {
  const [made, makeAgain] = useReducer((times: number) => times + 1, 0);
  return (
    <OptionalNumberInput {...props} key={made} onChange={(typed) => {
      onChange(typed === null ? null : Math.round(typed));
      if (typed !== null && !Number.isInteger(typed)) makeAgain();
    }} />
  );
}

/** The options of a method, or of a step that several have in common. */
export function Fields({ group }: { group: Group }) {
  const fields = fieldsOf(useAppStore((s) => s.mva), group);
  const setMva = useAppStore((s) => s.setMva);
  const set = (name: string, value: OptionValue) => setMva({ options: { [group]: { [name]: value } } });
  return fields.map((field) => {
    if ("choices" in field) {
      return <Choice key={field.name} {...field} onChange={(value) => set(field.name, value)} />;
    }
    const { name, label, empty, value, min, max, step } = field;
    const Field = field.whole ? WholeNumberInput : OptionalNumberInput;
    return (
      <div key={name}>
        <Label className="text-xs">{label}</Label>
        <Field aria-label={label} className="mt-1" value={value} min={min} max={max} step={step} placeholder={empty}
          onChange={(typed) => (typed !== null || empty) && set(name, typed)} />
      </div>
    );
  });
}

/** The methods side by side. */
export function MethodCards<T extends string>({ methods, value, onChange, isMissing, large }: {
  methods: Record<T, Method>;
  value: T;
  onChange: (method: T) => void;
  isMissing?: (method: T) => boolean;
  large?: boolean;
}) {
  return (
    <div className={large ? "grid grid-cols-3 gap-2" : "grid grid-cols-3 gap-2 lg:grid-cols-6"}>
      {(Object.entries(methods) as [T, Method][]).map(([method, { label, note }]) => (
        <button key={method} type="button" aria-pressed={method === value} disabled={isMissing?.(method)}
          title={isMissing?.(method) ? `${label} is not part of this installation.` : undefined}
          onClick={() => onChange(method)}
          className={"rounded-lg border transition disabled:cursor-not-allowed disabled:opacity-40 " +
            (large ? "p-3 text-left " : "p-2 text-center text-xs ") +
            (method === value ? "border-primary bg-primary/5" : "border-border hover:bg-muted/40")}>
          <div className={"font-semibold" + (large ? " text-sm" : "")}>{label}</div>
          <div className={"text-muted-foreground " + (large ? "mt-1 text-xs" : "mt-0.5 text-[10px] leading-tight")}>{note}</div>
        </button>
      ))}
    </div>
  );
}

/** What clusters or correlations are made of. */
export function SourceSelect({ value, onChange }: { value: Source; onChange: (source: Source) => void }) {
  const mva = useAppStore((s) => s.mva);
  const stateOf = (method: Decomposition) =>
    !mva.runs[method] ? " (not run yet)" : isOutdated(mva, method) ? " (with earlier settings)" : "";
  const choices = Object.fromEntries([
    ["features", "The features"],
    ...(Object.keys(DECOMPOSITIONS) as Decomposition[]).map((m) => [m, DECOMPOSITIONS[m].label + stateOf(m)]),
  ]) as Record<Source, string>;
  return (
    <Choice label="Made from" value={value} choices={choices} onChange={onChange}
      unavailable={(source) => source !== "features" && !mva.runs[source]} />
  );
}

export const Problem = ({ error }: { error: unknown }) => (
  <p role="alert" className="text-xs text-destructive">{typeof error === "string" ? error : reasonOf(error)}</p>
);

/** Starts a method and says what it is doing, or why it failed. */
export function RunRow({ name, label, problem }: {
  name: RunKey;
  label: string;
  /** Why it cannot be started. */
  problem?: string;
}) {
  const qc = useQueryClient();
  const { id, running, message, error } = useJob(name);
  const { start, starting, building, disabled } = useRun(name);
  const stop = useMutation({
    mutationFn: () => stopJob(id!),
    onSettled: () => qc.invalidateQueries({ queryKey: ["mva", "status", id] }),
  });
  const busy = starting || running;
  return (
    <div className="flex flex-wrap items-center gap-3">
      <Button onClick={start} disabled={!!problem || disabled || busy}>
        {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} {label}
      </Button>
      {running && (
        <Button variant="outline" onClick={() => stop.mutate()} disabled={stop.isPending}>
          <X className="h-4 w-4" /> Stop
        </Button>
      )}
      {(problem || busy) && (
        <p className="text-xs text-muted-foreground">{problem ?? (building ? "Building the features…" : message)}</p>
      )}
      {error && <Problem error={error} />}
    </div>
  );
}
