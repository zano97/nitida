import type { ReactNode } from "react";

/** What is not needed every time: a click on its title shows it. */
export function Fold({ title, open, children }: { title: ReactNode; open?: boolean; children: ReactNode }) {
  return (
    <details open={open} className="rounded-md border bg-muted/10 px-3 py-2">
      <summary className="cursor-pointer text-sm font-medium">{title}</summary>
      <div className="mt-3 space-y-3 pb-1">{children}</div>
    </details>
  );
}
