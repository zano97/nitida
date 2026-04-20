import { cn } from "@/lib/utils";
import type { ReactNode, CSSProperties } from "react";

type Option<T extends string> = { value: T; label: ReactNode; disabled?: boolean };

type SegmentedProps<T extends string> = {
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  className?: string;
  fullWidth?: boolean;
  style?: CSSProperties;
};

export function Segmented<T extends string>({ value, options, onChange, className, fullWidth, style }: SegmentedProps<T>) {
  const cols = options.length;
  const inlineStyle: CSSProperties = fullWidth
    ? { display: "grid", gridTemplateColumns: `repeat(${cols}, 1fr)`, width: "100%", ...style }
    : style ?? {};
  return (
    <div className={cn("segmented", className)} style={inlineStyle} role="tablist">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={value === o.value}
          disabled={o.disabled}
          onClick={() => onChange(o.value)}
          type="button"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
