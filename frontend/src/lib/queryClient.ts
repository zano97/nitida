import { QueryClient } from "@tanstack/react-query";
import { onEngineBack } from "@/api/client";

const wasRefused = (error: unknown) => !!(error as { response?: unknown } | null)?.response;

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      networkMode: "always",       // the engine is on this computer: without a network nothing has to wait
      // What the server refused it refuses again, and its message would be on screen twice.
      retry: (failures, error) => failures < 1 && !wasRefused(error),
      refetchOnWindowFocus: false,
      refetchOnMount: true,
      refetchOnReconnect: false,
      staleTime: 2 * 60_000, // 2 minutes — keeps data fresh across page navigations
      gcTime: 10 * 60_000,
    },
    mutations: {
      networkMode: "always",
      retry: 0,
    },
  },
});

// What is on screen and got no answer is asked again as soon as the engine is back.
onEngineBack(() => void queryClient.refetchQueries({
  type: "active", predicate: ({ state }) => state.status === "error" && !wasRefused(state.error),
}));
