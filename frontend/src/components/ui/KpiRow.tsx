import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

export type Kpi = {
  label: ReactNode;
  value: ReactNode;
  unit?: ReactNode;
  valueClassName?: string;
};

export function KpiRow({ kpis, className }: { kpis: Kpi[]; className?: string }) {
  return (
    <div className={cn("kpi-row", className)} style={{ background: "var(--bg-elev)", borderRadius: 8 }}>
      {kpis.map((k, i) => (
        <div key={i} className="kpi">
          <div className="kpi-label">{k.label}</div>
          <div className={cn("kpi-value", k.valueClassName)}>
            {k.value}
            {k.unit && <span className="kpi-unit">{k.unit}</span>}
          </div>
        </div>
      ))}
    </div>
  );
}
