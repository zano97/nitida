import * as React from "react";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

interface BaseProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type" | "min" | "max" | "step"> {
  min?: number;
  max?: number;
  step?: number;
  /** Decimals shown. The value keeps all of them until the user types a new one. */
  precision?: number;
  suffix?: string;
  /** Small, for tables. */
  dense?: boolean;
}

export interface NumberInputProps extends BaseProps {
  value: number;
  onChange: (value: number) => void;
}

export interface OptionalNumberInputProps extends BaseProps {
  /** null = empty: the placeholder says what applies then. */
  value: number | null;
  onChange: (value: number | null) => void;
}

/** Classes of an <Input> in a table. */
export const DENSE_INPUT = "h-7 px-1.5 font-mono text-xs";

/** Both "383.5" and "383,5" are numbers, whatever the system language. */
export function parseNumber(text: string): number | null {
  const clean = text.trim().replace("−", "-").replace(",", ".");
  return /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(clean) ? Number(clean) : null;
}

/**
 * A number the user can type. It takes effect on Enter or when the field loses the focus;
 * Escape and anything that is not a number bring the old value back. An empty field is
 * null where that is allowed.
 */
export function OptionalNumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
  precision,
  suffix,
  dense,
  className,
  ...props
}: OptionalNumberInputProps) {
  const shown =
    value === null || !Number.isFinite(value) ? "" : precision !== undefined ? value.toFixed(precision) : String(value);
  const [text, setText] = React.useState(shown);
  React.useEffect(() => setText(shown), [shown]);

  const commit = () => {
    if (text === shown) return;
    const typed = parseNumber(text);
    if (typed === null) {
      if (text.trim() === "") onChange(null);
      setText(shown);
      return;
    }
    const next = Math.min(Math.max(typed, min ?? -Infinity), max ?? Infinity);
    // Clamped back to the current value: there is no change to wait for.
    if (next === value) setText(shown);
    else onChange(next);
  };

  return (
    <div className={cn("relative flex items-center", className)}>
      <Input
        {...props}
        type="text"
        inputMode="decimal"
        autoComplete="off"
        className={dense ? DENSE_INPUT : undefined}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          else if (e.key === "Escape") setText(shown);
          else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            const from = parseNumber(text) ?? value;
            if (from === null) return;
            e.preventDefault();
            const next = from + (e.key === "ArrowUp" ? step : -step);
            setText(String(Number(Math.min(Math.max(next, min ?? -Infinity), max ?? Infinity).toFixed(6))));
          }
        }}
      />
      {suffix && (
        <span className="pointer-events-none absolute right-3 text-xs text-muted-foreground">{suffix}</span>
      )}
    </div>
  );
}

/** Same, for a value that is always there: an empty field brings the old value back. */
export function NumberInput({ value, onChange, ...props }: NumberInputProps) {
  return <OptionalNumberInput {...props} value={value} onChange={(v) => v !== null && onChange(v)} />;
}
