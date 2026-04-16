import { useEffect, useRef, useState } from "react";
import { getJobStatus } from "@/api/mva";
import type { JobStatus } from "@/api/mva";

/**
 * Poll a single MVA job. Returns status + stops polling on completion/error.
 * Designed to mirror the map-analysis polling pattern but specialized for
 * the /mva/status endpoint. Pass a null jobId to disable.
 */
export function useMvaJob(jobId: string | null): {
  status: JobStatus | null;
  isRunning: boolean;
  error: string | null;
} {
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!jobId) {
      setStatus(null);
      setError(null);
      return;
    }
    let cancelled = false;

    async function tick() {
      try {
        const s = await getJobStatus(jobId!);
        if (cancelled) return;
        setStatus(s);
        if (s.status === "running" || s.status === "pending") {
          timerRef.current = window.setTimeout(tick, 800);
        }
      } catch (err: any) {
        if (cancelled) return;
        setError(String(err?.message ?? err));
      }
    }
    tick();

    return () => {
      cancelled = true;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, [jobId]);

  const isRunning =
    !!status && (status.status === "running" || status.status === "pending");
  return { status, isRunning, error };
}
