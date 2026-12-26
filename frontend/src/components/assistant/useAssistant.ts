import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

import {
  askAssistant, deleteAnswer, deleteAnswers, getAssistant, readArticles, restoreAnswers, runAssistant, stopReading,
  type Answer, type AssistantScreen, type AssistantState, type RunRequest,
} from "@/api/assistant";
import { getDataInfo } from "@/api/data";
import { getFitResults } from "@/api/fitting";
import { useMapResults } from "@/components/map/useMapResults";
import { fitPeakNames } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const KEY = ["assistant"];
const UNCLEAR = ["assistant", "unclear"];

/** A question that may mean different things, or that the program does not understand. */
export interface Unclear {
  question: string;
  guesses: string[];
}

/** What to run, and what has to be done before. */
export type Run = RunRequest & { first?: () => Promise<unknown> };

/** The same question again, in the place of its answer. What was typed is read anew: the
 *  peak with that name may have another number now. */
export const repeat = ({ id, function: name, question, about, others }: Answer): RunRequest => ({
  function: name, question, about: question ? undefined : about, others, instead_of: id,
});

/** The answers of this analysis, newest first, and what asks for another one. */
export function useAssistant() {
  const qc = useQueryClient();
  // The fit or the map may have changed on another page: old answers have to say so.
  const { data, isError, refetch } = useQuery({
    queryKey: KEY, queryFn: getAssistant, staleTime: 0,
    refetchInterval: ({ state }) =>
      (state.data?.answering || state.data?.messages.some(({ reading }) => reading) ? 1000 : false),
  });
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: fit } = useQuery({ queryKey: ["fitting", "results"], queryFn: getFitResults, enabled: !!info?.loaded });
  const { peakNames } = useMapResults();
  // In the cache: it is still there after a look at another page.
  const { data: unclear } = useQuery<Unclear | null>({ queryKey: UNCLEAR, queryFn: () => null, enabled: false, initialData: null });
  /** The last answer that this page waited for. */
  const [arrived, setArrived] = useState<string | null>(null);

  const screen = (): AssistantScreen => {
    const { materialName, lastFit, peaks, searchPapers } = useAppStore.getState();
    return {
      material: materialName, papers: searchPapers,
      fit_names: fit ? fitPeakNames(fit, lastFit, peaks) : [], map_names: peakNames,
    };
  };
  const change = (messages: (old: Answer[]) => Answer[]) => {
    // A list that is on its way from the server does not have this change yet.
    if (qc.getQueryData(KEY)) void qc.cancelQueries({ queryKey: KEY });
    qc.setQueryData<AssistantState>(KEY, (old) => old && { ...old, answering: null, messages: messages(old.messages) });
  };
  const lookAgain = () => qc.invalidateQueries({ queryKey: KEY, exact: true });
  const keep = (answer: Answer, insteadOf?: string) => {
    qc.setQueryData(UNCLEAR, null);
    change((old) => [...old.filter((one) => one.id !== insteadOf), answer]);
    setArrived(answer.id);
    // The fit may have changed while it was written: only the server knows.
    void lookAgain();
  };

  const ask = useMutation({
    mutationFn: (question: string) => askAssistant(question, screen()),
    onSuccess: ({ message, guesses }, question) =>
      (message ? keep(message) : qc.setQueryData<Unclear>(UNCLEAR, { question, guesses })),
  });
  const run = useMutation({
    mutationFn: async ({ first, ...request }: Run) => {
      await first?.();
      return runAssistant(request, screen());
    },
    onSuccess: (answer, request) => keep(answer, request.instead_of),
  });
  const remove = useMutation({
    mutationFn: (id: string | null) => (id === null ? deleteAnswers() : deleteAnswer(id)),
    onSuccess: (_, id) => {
      change((old) => old.filter((one) => id !== null && one.id !== id));
      toast(id === null ? "All answers removed" : "Answer removed", {
        id: "answers-removed", duration: 10_000, action: { label: "Undo", onClick: () => void restoreAnswers().then(lookAgain, () => undefined) },
      });
    },
  });
  const read = useMutation({
    mutationFn: ({ id, stop }: { id: string; stop?: boolean }) => (stop ? stopReading(id) : readArticles(id, screen())),
    onSettled: lookAgain,
  });

  const labels = data?.labels ?? NONE;
  const asked = ask.isPending ? ask.variables : run.isPending ? run.variables.question || labels[run.variables.function] : null;
  return {
    labels,
    cards: data?.cards ?? [],
    materials: data?.materials ?? [],
    answers: useMemo(() => [...(data?.messages ?? [])].reverse(), [data?.messages]),
    loading: !data,
    /** The engine did not send the list, or does not any more. */
    failed: isError,
    retry: refetch,
    unclear,
    /** What is being answered, also when it was asked before this page was left. */
    pending: asked ?? data?.answering ?? null,
    arrived,
    ask: ask.mutate,
    run: run.mutate,
    remove: remove.mutate,
    read: read.mutate,
  };
}

const NONE: Record<string, string> = {};
