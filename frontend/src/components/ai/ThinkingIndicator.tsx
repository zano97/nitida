import { useEffect, useState } from "react";
import { Logo } from "@/components/brand/Logo";

interface ThinkingIndicatorProps {
  /** Optional status text (e.g. from current tool execution) */
  status?: string;
}

/**
 * Animated "thinking" bubble shown while the agent is processing.
 * Cycles through short status messages and has animated dots.
 */
export function ThinkingIndicator({ status }: ThinkingIndicatorProps) {
  const [dotCount, setDotCount] = useState(1);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setDotCount((c) => (c % 3) + 1), 400);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    const start = Date.now();
    const id = setInterval(
      () => setElapsed(Math.floor((Date.now() - start) / 1000)),
      1000,
    );
    return () => clearInterval(id);
  }, []);

  // Drive the label directly from the backend status (tool labels,
  // "Reasoning", etc.). If the backend hasn't sent one yet, fall back
  // to a neutral "Thinking". No more fake rotating strings — what the
  // user reads is literally what the agent is doing.
  const text = (status && status.trim()) || "Thinking";
  const dots = ".".repeat(dotCount);

  return (
    <div className="flex gap-2">
      <div
        className="shrink-0 flex items-center justify-center"
        style={{
          width: 28,
          height: 28,
          borderRadius: "50%",
          background: "var(--bg-elev)",
          border: "1px solid var(--line)",
        }}
      >
        <Logo variant="d" size={16} withWordmark={false} />
      </div>
      <div
        style={{
          borderRadius: 14,
          borderTopLeftRadius: 4,
          background: "var(--bg-sunken)",
          padding: "8px 14px",
        }}
      >
        <div className="flex items-center gap-2 text-sm">
          <span className="relative inline-block text-muted-foreground">
            <span
              className="bg-gradient-to-r from-muted-foreground via-foreground to-muted-foreground bg-clip-text text-transparent"
              style={{
                backgroundSize: "200% 100%",
                animation: "shimmer 1.5s linear infinite",
              }}
            >
              {text}
              <span className="inline-block w-4 text-left">{dots}</span>
            </span>
          </span>
          {elapsed > 3 && (
            <span className="text-[10px] text-muted-foreground/60 tabular-nums">
              {elapsed}s
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
