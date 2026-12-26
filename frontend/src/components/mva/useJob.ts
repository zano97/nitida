import { useIsMutating, useMutation, useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";

import { reasonOf } from "@/api/client";
import { buildFeatures, getJob, runMethod, type MvaJob } from "@/api/mva";
import { useMapResults } from "@/components/map/useMapResults";
import { useAppStore } from "@/store/appStore";
import { builtOf, choicesOf, DECOMPOSITIONS, featureRequest, requestOf, resultOf, sourceOf, withFeatures } from "./methods";
import type { MvaSlice, RunKey, Source } from "./state";

const isGone = (error: any): boolean => error?.response?.status === 404;

/** The server says which data and which results there are now. */
const refreshInfo = (qc: QueryClient) => qc.invalidateQueries({ queryKey: ["data", "info"] });

/** A part of a result. It never changes; when it is gone, the data are others. */
export function useResultPart<T>(id: string, part: (string | number)[], ask: () => Promise<T>) {
  const qc = useQueryClient();
  return useQuery({
    queryKey: ["mva", "result", id, ...part],
    queryFn: () => ask().catch((error) => {
      if (isGone(error)) refreshInfo(qc);
      throw error;
    }),
    staleTime: Infinity,
  });
}

/** How a job is doing. The store learns here that it has ended, and whether there is a new result. */
async function askFor(qc: QueryClient, key: RunKey, id: string) {
  const learn = (status: MvaJob["status"]) => {
    const { mva, setMva } = useAppStore.getState();
    const run = mva.runs[key];
    if (status === "running" || run?.id !== id) return;
    setMva({ runs: { [key]: status === "completed" ? { result: { id, made_with: run.made_with } } : { failed: true } } });
    refreshInfo(qc);
  };
  try {
    const job = await getJob(id);
    learn(job.status);
    return job;
  } catch (error) {
    if (isGone(error)) learn("error");
    throw error;
  }
}

/** The last run of a method, followed until it ends. The store knows its number: the page can be left meanwhile. */
export function useJob(key: RunKey | undefined) {
  const qc = useQueryClient();
  const id = useAppStore((s) => (key ? s.mva.runs[key]?.id : undefined));
  const { data: job, error } = useQuery({
    queryKey: ["mva", "status", id],
    queryFn: () => askFor(qc, key!, id!),
    enabled: !!id,
    staleTime: 0,
    retry: false,
    // Also after an error without an answer: the job goes on.
    refetchInterval: ({ state }) =>
      isGone(state.error) || (state.data && state.data.status !== "running") ? false : 500,
  });
  const gone = isGone(error);
  return {
    id,
    running: !!id && !gone && (!job || job.status === "running"),
    message: job?.message ?? "Starting",
    error: gone ? reasonOf(error) : job?.error,
  };
}

/** Starts a method with the choices of the moment, once it has their features. */
export function useRun(key: RunKey) {
  const map = useMapResults();
  const hasFeatures = useAppStore(({ mva }) => sourceOf(mva, key) !== "features" || !!builtOf(mva));
  // By its key it is found again after a look at another page.
  const mutationKey = ["mva", "run", key];
  const { mutate } = useMutation({
    mutationKey,
    scope: { id: "mva" },     // one after the other: they often share the features
    mutationFn: async (chosen: MvaSlice) => {
      const { setMva } = useAppStore.getState();
      let mva = chosen;
      if (sourceOf(mva, key) === "features") {
        // The server does not build again what it has, and knows best whether it still has it.
        mva = withFeatures(mva, await buildFeatures(featureRequest(mva, map)));
        setMva({ feature: { built: mva.feature.built } });
      }
      const { path, body } = requestOf(mva, key, map);
      const { job_id: id } = await runMethod(path, body);
      setMva({ lost: [], runs: { [key]: { id, made_with: choicesOf(mva, key), failed: false } } });
    },
  });
  const starting = useIsMutating({ mutationKey }) > 0;
  return {
    start: () => mutate(useAppStore.getState().mva),
    starting,
    building: starting && !hasFeatures,
    /** The names of the peaks are part of the request. */
    disabled: map.isLoading,
  };
}

/** What is missing to work on the scores of a method instead of the features. */
export function useSourceProblem(source: Source): string | undefined {
  const { running } = useJob(source === "features" ? undefined : source);
  const usable = useAppStore(({ mva }) => source === "features" || !!resultOf(mva, source));
  if (source === "features" || (usable && !running)) return undefined;
  const { label } = DECOMPOSITIONS[source];
  return running ? `${label} is still running.` : `Run ${label} on the Components tab first, or choose the features.`;
}
