import * as React from "react";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export interface NumberInputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type" | "min" | "max" | "step"> {
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  precision?: number;
  suffix?: string;
}

export function NumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
  precision,
  suffix,
  className,
  ...props
}: NumberInputProps) {
  const [text, setText] = React.useState(
    Number.isFinite(value) ? (precision !== undefined ? value.toFixed(precision) : String(value)) : "",
  );

  React.useEffect(() => {
    setText(Number.isFinite(value) ? (precision !== undefined ? value.toFixed(precision) : String(value)) : "");
  }, [value, precision]);

  const commit = (raw: string) => {
    const n = parseFloat(raw);
    if (Number.isNaN(n)) return;
    let clamped = n;
    if (min !== undefined) clamped = Math.max(min, clamped);
    if (max !== undefined) clamped = Math.min(max, clamped);
    onChange(clamped);
  };

  return (
    <div className={cn("relative flex items-center", className)}>
      <Input
        type="number"
        value={text}
        min={min}
        max={max}
        step={step}
        onChange={(e) => setText(e.target.value)}
        onBlur={(e) => commit(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit((e.target as HTMLInputElement).value);
        }}
        {...props}
      />
      {suffix && (
        <span className="pointer-events-none absolute right-3 text-xs text-muted-foreground">
          {suffix}
        </span>
      )}
    </div>
  );
}
