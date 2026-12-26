import * as Tooltip from "@radix-ui/react-tooltip";
import { Copy, Download } from "lucide-react";
import { toast } from "sonner";

import type { Source } from "@/api/assistant";
import { Button } from "@/components/ui/button";
import { bibtex, published, reference, ris, shortAuthors } from "@/lib/bibliography";
import { openExternal } from "@/lib/licenseStore";
import { saveText } from "@/lib/saveFile";

/** Where the entry of a source is on the page. */
const entryId = (answer: string, number: number) => `source-${answer}-${number}`;

/** Says so when the system does not allow it. */
export async function copyText(text: string, done: string) {
  try {
    await navigator.clipboard.writeText(text);
    toast.success(done);
  } catch {
    toast.error("This cannot be copied here", { description: "Select the text and copy it with the keyboard." });
  }
}

/** "[1]" in the text: hovering shows the paper and what it says at this point, a click leads to its entry. */
export function Citation({ answer, number, source, note }: { answer: string; number: number; source: Source; note?: string }) {
  const show = (e: React.MouseEvent) => {
    e.preventDefault();
    const entry = document.getElementById(entryId(answer, number));
    entry?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
    entry?.focus({ preventScroll: true });
  };
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>
        <a href={`#${entryId(answer, number)}`} onClick={show} aria-label={`Source ${number}: ${source.title}`}
          className="mono rounded px-0.5 text-[11px] font-normal no-underline hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          style={{ color: "var(--accent-ink)" }}>
          [{number}]
        </a>
      </Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content sideOffset={6} collisionPadding={12}
          className="panel z-50 max-h-80 max-w-sm space-y-1.5 overflow-y-auto p-3 text-xs leading-relaxed [overflow-wrap:anywhere]"
          style={{ boxShadow: "var(--shadow-lg)" }}>
          <p className="font-medium">{source.title}</p>
          <p className="text-muted-foreground">{[shortAuthors(source), published(source)].filter(Boolean).join(" · ")}</p>
          {note && <p className="border-l-2 pl-2">{note}</p>}
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

/** The papers of an answer, to open, to copy or to save for a reference manager. */
export function Sources({ answer, sources }: { answer: string; sources: Source[] }) {
  const copy = () => copyText(sources.map((source, i) => `[${i + 1}] ${reference(source)}`).join("\n"),
    sources.length === 1 ? "Source copied" : `${sources.length} sources copied`);
  const save = (text: string, name: string, type: string) =>
    saveText(text, name, type).then(
      (result) => { if (result === "saved") toast.success("Sources saved"); },
      (problem: Error) => toast.error(problem.message),
    );
  return (
    <section className="space-y-2 border-t pt-3" aria-label="Sources">
      <div className="flex flex-wrap items-center gap-2">
        <h4 className="eyebrow mr-auto">{sources.length === 1 ? "Source" : "Sources"}</h4>
        <Button size="sm" variant="ghost" onClick={copy}><Copy />Copy</Button>
        <Button size="sm" variant="ghost" title="For LaTeX"
          onClick={() => save(bibtex(sources), "nitida_sources.bib", "application/x-bibtex")}>
          <Download />BibTeX
        </Button>
        <Button size="sm" variant="ghost" title="For Zotero, Mendeley and EndNote"
          onClick={() => save(ris(sources), "nitida_sources.ris", "application/x-research-info-systems")}>
          <Download />RIS
        </Button>
      </div>
      <ol className="space-y-2 text-xs leading-relaxed">
        {sources.map((source, i) => (
          <li key={source.url} id={entryId(answer, i + 1)} tabIndex={-1}
            className="flex gap-2 rounded focus:outline-none focus:ring-2 focus:ring-ring">
            <span className="mono shrink-0" style={{ color: "var(--accent-ink)" }}>[{i + 1}]</span>
            <div className="min-w-0 [overflow-wrap:anywhere]">
              <a href={source.url} className="font-medium underline-offset-2 hover:underline"
                onClick={(e) => { e.preventDefault(); void openExternal(source.url); }}>
                {source.title}
              </a>
              <span className="block text-muted-foreground">
                {[shortAuthors(source), published(source)].filter(Boolean).join(" · ")}
              </span>
              {source.notes.length > 0 && (
                <details>
                  <summary className="w-fit cursor-pointer text-muted-foreground hover:text-foreground">What the answer takes from it</summary>
                  <ul className="mt-1 space-y-1">
                    {source.notes.map((note) => <li key={note} className="border-l-2 pl-2">{note}</li>)}
                  </ul>
                </details>
              )}
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
