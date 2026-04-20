import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

type PanelProps = {
  title?: ReactNode;
  sub?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
  noBody?: boolean;
};

export function Panel({ title, sub, right, children, className, bodyClassName, noBody }: PanelProps) {
  return (
    <section className={cn("panel", className)}>
      {(title || sub || right) && (
        <header>
          {title && <h3>{title}</h3>}
          {sub && <span className="panel-sub">{sub}</span>}
          {right && <div className="ml-auto flex items-center gap-2">{right}</div>}
        </header>
      )}
      {noBody ? children : <div className={cn("panel-body", bodyClassName)}>{children}</div>}
    </section>
  );
}
