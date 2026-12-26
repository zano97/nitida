import { forwardRef, useRef, useState } from "react";
import { Loader2 } from "lucide-react";

import type { useAssistant } from "@/components/assistant/useAssistant";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useAppStore } from "@/store/appStore";

/** Stands beside every button that starts it for the first time. */
export const WHAT_IS_SENT = "The name of the material with the positions of its peaks, or the words you type, go to OpenAlex and "
  + "Europe PMC; open articles come from PubMed Central's public store at Amazon. Your spectra and files stay on this computer.";

type AskProps = Pick<ReturnType<typeof useAssistant>, "labels" | "cards" | "materials" | "unclear" | "pending" | "ask" | "run"> & {
  onSearchPapers: (on: boolean) => void;
};

/** Where a question is asked, typed or with a click, and what becomes of it until there is an answer. */
export const Ask = forwardRef<HTMLElement, AskProps>(function Ask(
  { labels, cards, materials, unclear, pending, ask, run, onSearchPapers }, ref,
) {
  const material = useAppStore((s) => s.materialName);
  const setMaterial = useAppStore((s) => s.setMaterialName);
  const searchPapers = useAppStore((s) => s.searchPapers);
  const [question, setQuestion] = useState("");
  const field = useRef<HTMLInputElement>(null);
  const busy = pending !== null;
  // The next question may be in the field by now.
  const answered = (typed: string) => setQuestion((now) => (now.trim() === typed ? "" : now));

  const send = (e: React.FormEvent) => {
    e.preventDefault();
    const typed = question.trim();
    if (!typed || busy) return;
    // A question that was not understood stays, selected: to be changed, or replaced by typing.
    ask(typed, { onSuccess: ({ message }) => (message ? answered(typed) : field.current?.select()) });
  };

  return (
    <>
      <section ref={ref} className="panel scroll-mt-[72px]" aria-label="Ask">
        <div className="panel-body space-y-4">
          <form className="grid items-end gap-3 sm:grid-cols-[180px_minmax(0,1fr)_auto]" onSubmit={send}>
            <div className="space-y-1.5">
              <Label htmlFor="material">Material</Label>
              <Input id="material" list="materials" value={material} placeholder="e.g. MoS2" maxLength={200}
                onChange={(e) => setMaterial(e.target.value)} />
              <datalist id="materials">{materials.map((name) => <option key={name} value={name} />)}</datalist>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="question">Question</Label>
              <Input ref={field} id="question" value={question} placeholder="In your own words and in your language" autoComplete="off"
                maxLength={1000} onChange={(e) => setQuestion(e.target.value)} />
            </div>
            <Button type="submit" variant="accent" disabled={busy || !question.trim()}>Ask</Button>
          </form>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Questions to click">
            {cards.map((name) => (
              <Button key={name} size="sm" variant="outline" disabled={busy} onClick={() => run({ function: name })}>{labels[name]}</Button>
            ))}
          </div>
          <label className="flex cursor-pointer items-start gap-2 text-xs text-muted-foreground">
            <Checkbox checked={searchPapers} onCheckedChange={(on) => onSearchPapers(on === true)} />
            <span><span className="font-medium text-foreground">Search papers on the internet.</span> {WHAT_IS_SENT}</span>
          </label>
        </div>
      </section>

      {busy && (
        <section className="panel" aria-label="Working on it">
          <header><h3 className="min-w-0 break-words">{pending}</h3></header>
          <div className="panel-body flex items-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" />Working on it…
          </div>
        </section>
      )}
      {!busy && unclear && (
        <section className="panel" aria-label="What did you mean?">
          <header><h3 className="min-w-0 break-words">{unclear.question}</h3></header>
          <div className="panel-body space-y-3 text-sm">
            <p>{unclear.guesses.length ? "This can mean different things. Which one do you want?"
              : "The program does not understand this question. Try other words, or click one of the questions above."}</p>
            <div className="flex flex-wrap gap-2">
              {unclear.guesses.map((name) => (
                <Button key={name} size="sm" variant="outline" onClick={() => run({
                  function: name, question: unclear.question, others: unclear.guesses.filter((other) => other !== name),
                }, { onSuccess: () => answered(unclear.question) })}>
                  {labels[name]}
                </Button>
              ))}
            </div>
          </div>
        </section>
      )}
    </>
  );
});
