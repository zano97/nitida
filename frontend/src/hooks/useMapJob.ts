import { useQuery } from "@tanstack/react-query";
import { getMapStatus } from "@/api/map";

/** The map analysis of the open dataset, followed while it runs. */
export function useMapJob() {
  const { data: job } = useQuery({
    queryKey: ["map", "job"],
    queryFn: getMapStatus,
    refetchInterval: (query) => (query.state.data?.status === "running" ? 500 : false),
  });
  return { job, running: job?.status === "running", progress: job?.progress ?? 0 };
}
