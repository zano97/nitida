import { useEffect, useState } from "react";
import { Bot } from "lucide-react";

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
  const [messageIndex, setMessageIndex] = useState(0);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const id = setInterval(() => setDotCount((c) => (c % 3) + 1), 400);
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    const id = setInterval(() => setMessageIndex((i) => i + 1), 3000);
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

  const cycleMessages = [
    "Thinking",
    "Analysing",
    "Reasoning",
    "Processing",
    "Working",
  ];

  const startIndex = status
    ? Math.max(
        0,
        cycleMessages.findIndex(
          (m) => m.toLowerCase() === status.toLowerCase(),
        ),
      )
    : 0;
  const text = cycleMessages[(startIndex + messageIndex) % cycleMessages.length];
  const dots = ".".repeat(dotCount);

  return (
    <div className="flex gap-2">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10">
        <Bot className="h-3.5 w-3.5 text-primary animate-pulse" />
      </div>
      <div className="rounded-2xl rounded-tl-sm bg-muted/50 px-4 py-2.5">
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
