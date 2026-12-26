import { forwardRef, memo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { ArrowRight, BookOpen, Copy, Globe, Loader2, RotateCcw, X } from "lucide-react";
import { toast } from "sonner";

import type { Action, Answer, RunRequest } from "@/api/assistant";
import { AnswerFigure } from "@/components/assistant/AnswerFigure";
import { WHAT_IS_SENT } from "@/components/assistant/Ask";
import { Citation, copyText, Sources } from "@/components/assistant/Sources";
import { repeat } from "@/components/assistant/useAssistant";
import { Notices } from "@/components/map/Notices";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { reference } from "@/lib/bibliography";
import { openExternal } from "@/lib/licenseStore";
import { remarkTables } from "@/lib/markdownTables";
import { cn } from "@/lib/utils";
import { useAppStore } from "@/store/appStore";
import { formatWhen } from "@/utils/format";

const GOOGLE_SCHOLAR = "https://scholar.google.com/scholar?q=";

/** Where an answer is on the page. */
export const cardId = (answer: string) => `answer-${answer}`;

interface AnswerCardProps {
  answer: Answer;
  labels: Record<string, string>;
  /** Only the newest answer proposes what to ask next. */
  newest: boolean;
  busy: boolean;
  onRun: (request: RunRequest) => void;
  onAction: (action: Action, answer: Answer) => void;
  onRead: (what: { id: string; stop?: boolean }) => void;
  onRemove: (id: string) => void;
}

/** One answer: what was asked, what the program found, its figure, its papers. */
export const AnswerCard = memo(function AnswerCard({ answer, labels, newest, busy, onRun, onAction, onRead, onRemove }: AnswerCardProps) {
  const { id, question, text, sources, figure, current, others } = answer;
  const [searching, setSearching] = useState(false);
  const body = useRef<HTMLDivElement>(null);
  const title = question || labels[answer.function];

  const removeIt = (e: React.MouseEvent) => {
    // The button goes with its answer: the keyboard goes on from the next one, or from the question.
    const card = e.currentTarget.closest("article")!;
    const next = [card.nextElementSibling, card.previousElementSibling].find((one) => one?.matches("article"));
    ((next ?? document.getElementById("question")) as HTMLElement | null)?.focus({ preventScroll: true });
    onRemove(id);
  };

  return (
    <article id={cardId(id)} tabIndex={-1} aria-label={title}
      className="panel scroll-mt-20 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring">
      <header>
        <h3 className="min-w-0 break-words">{title}</h3>
        <span className="panel-sub shrink-0" title={new Date(answer.at).toLocaleString()}>{formatWhen(answer.at)}</span>
        <div className="ml-auto flex shrink-0 items-center gap-1">
          <Button size="icon" variant="ghost" className="sm" aria-label="Copy the answer" title="Copy the answer"
            onClick={() => copyAnswer(title, answer, body.current!)}>
            <Copy />
          </Button>
          <Button size="icon" variant="ghost" className="sm" aria-label="Remove the answer" title="Remove" onClick={removeIt}>
            <X />
          </Button>
        </div>
      </header>
      <div className="panel-body space-y-4">
        {!current && (
          <div className="flex flex-wrap items-center gap-3 rounded-md border border-dashed px-3 py-2 text-xs text-muted-foreground">
            <span>The analysis changed after this answer.</span>
            <Button size="sm" variant="outline" disabled={busy} onClick={() => onRun(repeat(answer))}><RotateCcw />Answer again</Button>
          </div>
        )}
        <div className={cn("grid items-start gap-5", current && figure && "xl:grid-cols-2")}>
          <Text ref={body} id={id} text={text} sources={sources} />
          {current && figure && <AnswerFigure figure={figure} />}
        </div>

        {current && <OpenArticles {...answer} onRead={onRead} />}
        {current && answer.actions.map((action) => action.do === "search_papers" && (
          <Internet key="papers" explained={`${WHAT_IS_SENT} It stays on until you switch it off at the top of this page.`}>
            <Button size="sm" variant="accent" disabled={busy} onClick={() => onAction(action, answer)}><Globe />{action.label}</Button>
          </Internet>
        ))}

        {current && answer.actions.some((action) => action.do !== "search_papers") && (
          <div className="flex flex-wrap gap-2">
            {answer.actions.map((action) => action.do !== "search_papers" && (
              <Button key={action.label} size="sm" variant="outline" disabled={busy} aria-expanded={action.do === "search_again" ? searching : undefined}
                onClick={() => (action.do === "search_again" ? setSearching(!searching) : onAction(action, answer))}>
                {action.label}
              </Button>
            ))}
          </div>
        )}
        {searching && answer.actions.map((action) => action.do === "search_again" && (
          <SearchAgain key="search" words={[action.material, action.words].filter(Boolean).join(" ")} busy={busy}
            // What is typed here is the whole search: nothing is added to it.
            onSearch={(words) => onRun({ function: "find_papers", about: { words }, material: "", instead_of: id })} />
        ))}

        {sources.length > 0 && <Sources answer={id} sources={sources} />}

        {newest && (
          <div className="space-y-2">
            {/* The peaks of another fit or map are not these: "Answer again" brings new ones. */}
            {current && answer.choices.length > 0 && (
              <Row label="Go on with">
                {answer.choices.map((choice) => (
                  <Button key={choice.label} size="sm" variant="ghost" disabled={busy}
                    onClick={() => onRun({ function: choice.function, about: choice.about })}>
                    {choice.label}<ArrowRight />
                  </Button>
                ))}
              </Row>
            )}
            {question && others.length > 0 && (
              <Row label="Not what you meant?">
                {others.map((name) => (
                  <Button key={name} size="sm" variant="ghost" disabled={busy}
                    onClick={() => onRun({
                      function: name, question, instead_of: id,
                      others: [answer.function, ...others].filter((other) => other !== name && other !== "none"),
                    })}>
                    {labels[name]}
                  </Button>
                ))}
              </Row>
            )}
          </div>
        )}
      </div>
    </article>
  );
});

/** What an answer says. Kept as it is while the buttons around it change. */
const Text = memo(forwardRef<HTMLDivElement, Pick<Answer, "id" | "text" | "sources">>(function Text({ id, text, sources }, ref) {
  return (
    <div ref={ref} className="prose prose-sm min-w-0 max-w-none [overflow-wrap:anywhere] dark:prose-invert prose-headings:mt-0 prose-table:my-0 prose-table:text-xs prose-th:px-2 prose-td:px-2 [&_td:first-child]:min-w-[5.5rem] [&>*:first-child]:mt-0 [&>*:last-child]:mb-0">
      <ReactMarkdown
        remarkPlugins={[remarkTables]}
        components={{
          a: ({ href = "", children }) => {
            const [, number, note] = (/^#ref-(\d+)(?:-(\d+))?$/.exec(href) ?? []).map(Number);
            const source = sources[number - 1];
            if (source) return <Citation answer={id} number={number} source={source} note={source.notes[note - 1]} />;
            // Any other address is one in the sentence of a paper: only text.
            return !href.startsWith(GOOGLE_SCHOLAR) ? <>{children}</> : (
              <a href={href} onClick={(e) => { e.preventDefault(); void openExternal(href); }}>{children}</a>
            );
          },
          // No column so narrow that a word breaks in it.
          table: ({ node: _, ...props }) => <div className="my-4 overflow-x-auto [overflow-wrap:normal]"><table {...props} /></div>,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}));

/** An abstract seldom says what a peak is called, a whole article often does. */
function OpenArticles({ id, unread, problem, reading, onRead }: Pick<Answer, "id" | "unread" | "problem" | "reading"> & Pick<AnswerCardProps, "onRead">) {
  const allowed = useAppStore((s) => s.searchPapers);
  if (reading) {
    return (
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" />
        {reading.of ? `Reading open articles: ${reading.read} of ${reading.of}` : "Searching open articles…"}
        <Button size="sm" variant="outline" onClick={() => onRead({ id, stop: true })}>Stop</Button>
      </div>
    );
  }
  const peaks = new Set(unread.flatMap(({ positions }) => positions)).size;       // the same ones for two materials
  const [names, time] = unread.length > 1 ? ["names of the materials", "about half a minute for each"] : ["name of the material", "about half a minute"];
  return (
    <>
      {problem && <div role="alert"><Notices lines={[problem]} /></div>}
      {allowed && peaks > 0 && (
        <Internet explained={`This takes ${time}. The ${names} and the positions of these peaks go to Europe PMC; the articles come from PubMed Central's public store at Amazon.`}>
          <Button size="sm" variant="outline" onClick={() => onRead({ id })}>
            <BookOpen />Read open articles about {peaks === 1 ? "one peak" : `${peaks} peaks`}
          </Button>
        </Internet>
      )}
    </>
  );
}

/** A button that asks others, and what it sends them. */
function Internet({ explained, children }: { explained: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-muted-foreground">
      {children}
      <span className="min-w-0 flex-1 basis-72">{explained}</span>
    </div>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      <span>{label}</span>
      {children}
    </div>
  );
}

function SearchAgain({ words, busy, onSearch }: { words: string; busy: boolean; onSearch: (words: string) => void }) {
  const [value, setValue] = useState(words);
  return (
    <form className="flex max-w-xl gap-2" onSubmit={(e) => { e.preventDefault(); if (value.trim()) onSearch(value.trim()); }}>
      <Input autoFocus aria-label="Words to search" value={value} maxLength={300} onChange={(e) => setValue(e.target.value)} />
      <Button type="submit" variant="accent" disabled={busy || !value.trim()}>Search</Button>
    </form>
  );
}

/** With its tables for Word and Excel, as Markdown for everything else; the papers at the end. */
async function copyAnswer(title: string, { text, sources }: Answer, body: HTMLElement) {
  const list = sources.map((source, i) => `[${i + 1}] ${reference(source)}`);
  const words = text.replace(/ ?\[[^\]]*\]\(https:[^)]*\)/g, "").replace(/\[(\[\d+\])\]\(#ref-[\d-]+\)/g, "$1").replace(/\\([^A-Za-z\d\s])/g, "$1");
  const plain = [title, words, ...(list.length ? [list.join("\n")] : [])].join("\n\n");
  const page = document.createElement("div");
  page.innerHTML = body.innerHTML;
  page.querySelectorAll("a").forEach((link) => link.replaceWith(link.href.startsWith(GOOGLE_SCHOLAR) ? "" : link.textContent!));
  page.prepend(Object.assign(document.createElement("h3"), { textContent: title }));
  page.append(...list.map((line) => Object.assign(document.createElement("p"), { textContent: line })));
  try {
    await navigator.clipboard.write([new ClipboardItem({
      "text/plain": new Blob([plain], { type: "text/plain" }), "text/html": new Blob([page.innerHTML], { type: "text/html" }),
    })]);
    toast.success("Answer copied");
  } catch {
    await copyText(plain, "Answer copied");
  }
}
