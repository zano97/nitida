import { useCallback, useEffect, useRef, useState } from "react";
import * as Tooltip from "@radix-ui/react-tooltip";
import { useQueryClient } from "@tanstack/react-query";
import { Sparkles, Trash2 } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { toast } from "sonner";

import { stopSearches, type Action, type Answer } from "@/api/assistant";
import { calculateCustomParameter } from "@/api/map";
import { AnswerCard, cardId } from "@/components/assistant/AnswerCard";
import { Ask } from "@/components/assistant/Ask";
import { repeat, useAssistant } from "@/components/assistant/useAssistant";
import { refreshMap } from "@/components/map/useMapResults";
import { Button } from "@/components/ui/button";
import { PageHead } from "@/components/ui/PageHead";
import { MAX_PEAKS, typicalWidth } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";

const examples = (withMap: boolean) => [
  "How wide is the A1g peak?", withMap ? "Dove l'A1g è più largo sulla mappa?" : "Questo campione è un monostrato?",
  "Is it WS2?", "Papers about strain in MoS2", "What is FWHM?",
];
/** Answers on the page, each with its figure, until older ones are asked for. */
const AT_ONCE = 10;

export function AssistantPage() {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const { answers, loading, failed, retry, arrived, read, remove, ...asking } = useAssistant();
  const { labels, pending, unclear, ask, run } = asking;
  const [shown, setShown] = useState(AT_ONCE);
  const top = useRef<HTMLElement>(null);
  const busy = pending !== null;
  const newest = answers[0];

  useEffect(() => {
    if (!arrived || arrived !== newest?.id) return;
    // An answer comes at the top of the list, above the button that asked for it. The field for
    // the next question stays in view.
    top.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    // The button that was pressed is switched off, or gone: the keyboard goes on from the answer.
    if (document.activeElement === document.body) document.getElementById(cardId(arrived))?.focus({ preventScroll: true });
  }, [arrived, newest?.id]);

  const switchSearch = (on: boolean) => {
    useAppStore.getState().setSearchPapers(on);
    if (on) return;
    stopSearches().catch(() => undefined);
    answers.filter(({ reading }) => reading).forEach(({ id }) => read({ id, stop: true }));
  };

  const act = useCallback((action: Action, answer: Answer) => {
    const state = useAppStore.getState();
    // The same question, now that the program knows more.
    const again = (first?: () => Promise<unknown>) => run({ ...repeat(answer), first });
    switch (action.do) {
      case "open":
        return navigate(action.page);
      case "workspaces":
        return useUiStore.setState({ start: true });
      case "add_peak":
        if (state.peaks.length >= MAX_PEAKS) return void toast.error(`A fit has at most ${MAX_PEAKS} peaks.`);
        state.addPeak({ position: action.position, width: action.width ?? typicalWidth(state.peaks) });
        toast.success("Peak added to the table: fit again to use it");
        return navigate("/fit");
      case "show_on_map":
        state.setMapParameter(action.parameter);
        if (action.hide_noise) state.setHideNoise(true);
        useUiStore.getState().setMapActiveTab("heatmap");
        return navigate("/map");
      case "set_material":
        state.setMaterialName(action.material);
        return again();
      case "search_papers":
        state.setSearchPapers(true);
        return again();
      case "add_map":
        return again(async () => refreshMap(qc, (await calculateCustomParameter(action)).map_results_version));
    }
  }, [navigate, qc, run]);

  const news = busy ? "Working on it" : answers.some(({ reading }) => reading) ? "Reading open articles"
    : unclear ? "Choose what the question means" : arrived && arrived === newest?.id ? `Answer: ${newest.question || labels[newest.function]}` : "";

  return (
    <Tooltip.Provider delayDuration={150}>
      {/* What a click does moves the page: the second click of a double click would hit something else. */}
      <div className="space-y-5" onClickCapture={(e) => {
        if (e.detail > 1 && !(e.target as Element).closest(".js-plotly-plot")) {
          e.preventDefault();
          e.stopPropagation();
        }
      }}>
        <PageHead
          eyebrow="Tool · Assistant"
          title="Ask about your data"
          desc="The program reads the answer in your fit, in your map and in published reference values, and says which paper each statement comes from."
          actions={answers.length > 1 && (
            <Button size="sm" variant="outline" onClick={() => remove(null)}><Trash2 />Remove all answers</Button>
          )}
        />

        <Ask ref={top} {...asking} onSearchPapers={switchSearch} />

        {failed && (
          <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md border border-dashed px-3 py-2 text-sm">
            Nitida's engine is not answering.
            <Button size="sm" variant="outline" onClick={() => void retry()}>Try again</Button>
          </div>
        )}
        {answers.slice(0, shown).map((answer, i) => (
          <AnswerCard key={answer.id} answer={answer} labels={labels} newest={i === 0} busy={busy}
            onRun={run} onAction={act} onRead={read} onRemove={remove} />
        ))}
        {answers.length > shown && (
          <div className="flex justify-center">
            <Button size="sm" variant="outline" onClick={() => setShown(shown + AT_ONCE)}>
              Show earlier answers ({answers.length - shown})
            </Button>
          </div>
        )}
        {!loading && !busy && !unclear && answers.length === 0 && (
          <div className="flex flex-col items-center gap-4 rounded-xl border border-dashed px-6 py-12 text-center">
            <Sparkles className="h-6 w-6 text-muted-foreground" />
            <p className="max-w-lg text-sm text-muted-foreground">
              Click one of the questions above, or write your own in English, Italian, German, French or Spanish.
              The answers are in English. For example:
            </p>
            <div className="flex max-w-2xl flex-wrap justify-center gap-2">
              {examples(asking.cards.includes("show_map")).map((example) => (
                <Button key={example} size="sm" variant="outline" onClick={() => ask(example)}>“{example}”</Button>
              ))}
            </div>
          </div>
        )}
        <p role="status" className="sr-only">{news}</p>
      </div>
    </Tooltip.Provider>
  );
}
