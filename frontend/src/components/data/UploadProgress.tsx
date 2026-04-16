import { useEffect, useRef, useState } from "react";
import { Loader2, X, AlertTriangle, CheckCircle2 } from "lucide-react";
import { Progress } from "@/components/ui/progress";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { formatBytes, formatDuration, formatSpeed } from "@/utils/format";

export type UploadPhase = "uploading" | "parsing" | "done" | "error";

export interface UploadProgressProps {
  bytesSent: number;
  totalBytes: number;
  /** Date.now() when the upload started — used to compute ETA. */
  startedAt: number;
  phase: UploadPhase;
  errorMessage?: string;
  onCancel?: () => void;
  className?: string;
}

/**
 * Real progress UI with percentage, transfer rate, and ETA.
 *
 * Speed is computed from a rolling window of recent (timestamp, bytes)
 * samples so it stays stable against axios's bursty progress events.
 * Once all bytes are in flight, the bar switches to an indeterminate
 * shimmer and labels the phase as "Parsing on the server".
 */
export function UploadProgress({
  bytesSent,
  totalBytes,
  startedAt,
  phase,
  errorMessage,
  onCancel,
  className,
}: UploadProgressProps) {
  const percent = totalBytes > 0 ? Math.min(100, (bytesSent / totalBytes) * 100) : 0;
  const [speed, setSpeed] = useState(0);

  // Rolling window of up to 6 samples for a smoother speed reading.
  const samplesRef = useRef<{ t: number; b: number }[]>([]);
  useEffect(() => {
    const now = Date.now();
    const samples = samplesRef.current;
    samples.push({ t: now, b: bytesSent });
    while (samples.length > 6) samples.shift();
    if (samples.length >= 2) {
      const first = samples[0];
      const last = samples[samples.length - 1];
      const dt = (last.t - first.t) / 1000;
      const db = last.b - first.b;
      if (dt > 0.1) setSpeed(db / dt);
    }
  }, [bytesSent]);

  // Reset samples when a fresh upload begins
  useEffect(() => {
    samplesRef.current = [];
    setSpeed(0);
  }, [startedAt]);

  const remaining = totalBytes - bytesSent;
  const eta = speed > 0 ? remaining / speed : NaN;

  return (
    <div
      className={cn(
        "space-y-3 rounded-xl border bg-card p-4 shadow-sm motion-safe:animate-in motion-safe:fade-in",
        phase === "error" && "border-destructive/40",
        phase === "done" && "border-emerald-500/40",
        className,
      )}
    >
      {/* Top row: status label + cancel */}
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-sm font-medium">
          {phase === "uploading" && (
            <>
              <Loader2 className="h-4 w-4 animate-spin text-primary" />
              <span>Uploading… {percent.toFixed(0)}%</span>
            </>
          )}
          {phase === "parsing" && (
            <>
              <Loader2 className="h-4 w-4 animate-spin text-primary" />
              <span>Parsing on the server…</span>
            </>
          )}
          {phase === "done" && (
            <>
              <CheckCircle2 className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              <span className="text-emerald-700 dark:text-emerald-300">Upload complete</span>
            </>
          )}
          {phase === "error" && (
            <>
              <AlertTriangle className="h-4 w-4 text-destructive" />
              <span className="text-destructive">Upload failed</span>
            </>
          )}
        </div>
        {phase === "uploading" && onCancel && (
          <Button variant="ghost" size="sm" onClick={onCancel} className="h-7 gap-1 text-xs">
            <X className="h-3 w-3" /> Cancel
          </Button>
        )}
      </div>

      {/* Progress bar */}
      <div className={cn("relative", phase === "parsing" && "overflow-hidden rounded-full")}>
        <Progress
          value={phase === "parsing" || phase === "done" ? 100 : percent}
          className={cn(phase === "error" && "bg-destructive/15")}
        />
        {phase === "parsing" && (
          <div
            aria-hidden
            className="pointer-events-none absolute inset-0 motion-safe:animate-shimmer"
            style={{
              background:
                "linear-gradient(90deg, transparent 0%, hsl(var(--primary) / 0.35) 50%, transparent 100%)",
            }}
          />
        )}
      </div>

      {/* Detail row — bytes / speed / eta */}
      {phase === "uploading" && totalBytes > 0 && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span className="font-mono">
            {formatBytes(bytesSent)} / {formatBytes(totalBytes)}
          </span>
          {speed > 0 && (
            <>
              <span aria-hidden>·</span>
              <span className="font-mono">{formatSpeed(speed)}</span>
            </>
          )}
          {Number.isFinite(eta) && eta >= 0 && (
            <>
              <span aria-hidden>·</span>
              <span className="font-mono">ETA {formatDuration(eta)}</span>
            </>
          )}
        </div>
      )}

      {phase === "parsing" && (
        <p className="text-xs text-muted-foreground">
          This may take a while for very large maps — keep this tab open.
        </p>
      )}

      {phase === "error" && errorMessage && (
        <p className="text-xs text-destructive" role="alert">
          {errorMessage}
        </p>
      )}

      {phase === "uploading" && startedAt > 0 && (
        <p className="text-[10px] text-muted-foreground/70">
          Elapsed: {formatDuration((Date.now() - startedAt) / 1000)}
        </p>
      )}
    </div>
  );
}
