import { AlertTriangle } from "lucide-react";

/** What to watch out for, one line each; `about` says in what, when it is not the whole map. */
export function Notices({ lines, about }: { lines: string[]; about?: string }) {
  if (!lines.length) return null;
  return (
    <ul
      className="space-y-1.5 rounded-md border px-3 py-2 text-xs"
      style={{ borderColor: "var(--viz-warn)", background: "color-mix(in oklch, var(--viz-warn) 10%, transparent)" }}
    >
      {about && <li className="font-medium">{about}</li>}
      {lines.map((line) => (
        <li key={line} className="flex gap-2">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" style={{ color: "var(--viz-warn)" }} />
          <span>{line}</span>
        </li>
      ))}
    </ul>
  );
}
