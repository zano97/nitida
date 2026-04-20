import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, AlertCircle, Download } from "lucide-react";

import { Button } from "@/components/ui/button";
import { getAIStatus, loadModel, unloadModel } from "@/api/ai";

interface ModelLoaderProps {
  onModelLoaded: () => void;
  onModelUnloaded: () => void;
}

/**
 * Compact status-row rendered above the AI chat when the model isn't ready
 * yet. Mirrors the PageHead's chip + button pattern, so the visual grammar
 * stays consistent whether the model is loaded (chip + Unload in PageHead) or
 * not (chip + Load here).
 *
 * When the model becomes ready this component returns null — AIPage already
 * moves the state into the PageHead.
 */
export function ModelLoader({ onModelLoaded, onModelUnloaded }: ModelLoaderProps) {
  const qc = useQueryClient();
  const [loadProgress, setLoadProgress] = useState<number | null>(null);
  const [loadMessage, setLoadMessage] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const { data: status } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    refetchInterval: isLoading ? 3000 : 10000,
  });

  const handleLoad = async () => {
    setIsLoading(true);
    setLoadProgress(0);
    setLoadMessage("Connecting…");

    try {
      await loadModel({
        onStatus: (msg) => setLoadMessage(msg),
        onPullProgress: (progress) => setLoadProgress(progress),
        onReady: () => {
          setIsLoading(false);
          setLoadProgress(null);
          setLoadMessage("");
          qc.invalidateQueries({ queryKey: ["ai", "status"] });
          onModelLoaded();
        },
        onError: (msg) => {
          setIsLoading(false);
          setLoadProgress(null);
          setLoadMessage(`Error: ${msg}`);
        },
      });
    } catch {
      setIsLoading(false);
      setLoadProgress(null);
      setLoadMessage("Failed to load model");
    }
  };

  const unloadMut = useMutation({
    mutationFn: unloadModel,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["ai", "status"] });
      onModelUnloaded();
    },
  });

  const ollamaInstalled = status?.ollama_installed ?? false;
  const ollamaRunning = status?.ollama_available ?? false;
  const modelPulled = status?.model_pulled ?? false;
  const modelLoaded = status?.model_loaded ?? false;

  // When the model is ready, AIPage takes over with a PageHead chip — nothing
  // needs to render here.
  if (modelLoaded) return null;

  // Pick chip tone + action button based on the current state.
  let chipTone: "warn" | "muted" | "accent" = "muted";
  let chipLabel = "Model not loaded";
  let actionLabel: string | null = null;
  let onAction: (() => void) | null = null;
  let icon: React.ReactNode = null;

  if (!ollamaInstalled) {
    chipTone = "warn";
    chipLabel = "Ollama not installed";
    icon = <AlertCircle className="h-3 w-3" />;
  } else if (!ollamaRunning) {
    chipTone = "warn";
    chipLabel = "Ollama not running";
    icon = <AlertCircle className="h-3 w-3" />;
  } else if (isLoading) {
    chipTone = "accent";
    chipLabel = loadMessage || "Loading…";
    icon = <Loader2 className="h-3 w-3 animate-spin" />;
  } else if (!modelPulled) {
    chipLabel = "Model not downloaded";
    actionLabel = "Download & Load";
    onAction = handleLoad;
    icon = <Download className="h-3 w-3" />;
  } else {
    chipLabel = "Model available";
    actionLabel = "Load model";
    onAction = handleLoad;
  }

  return (
    <div
      className="panel flex flex-col gap-3"
      style={{ padding: "10px 14px" }}
    >
      <div className="flex flex-wrap items-center gap-3">
        <span className={`chip ${chipTone}`} style={{ gap: 6 }}>
          {icon}
          {chipLabel}
        </span>
        <div style={{ flex: 1 }} />
        {!ollamaInstalled || !ollamaRunning ? (
          <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
            {!ollamaInstalled ? "pip install ollama · install ollama.app" : "run `ollama serve`"}
          </span>
        ) : actionLabel && onAction ? (
          <Button size="sm" variant="accent" onClick={onAction} disabled={isLoading}>
            {isLoading ? (
              <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="mr-1.5 h-3.5 w-3.5" />
            )}
            {actionLabel}
          </Button>
        ) : null}
        {modelLoaded && (
          <Button size="sm" variant="outline" onClick={() => unloadMut.mutate()} disabled={unloadMut.isPending}>
            Unload
          </Button>
        )}
      </div>

      {isLoading && loadProgress !== null && loadProgress < 100 && (
        <div>
          <div style={{ height: 4, borderRadius: 2, background: "var(--bg-sunken)", overflow: "hidden" }}>
            <div
              style={{
                width: `${loadProgress}%`,
                height: "100%",
                background: "var(--accent)",
                transition: "width 300ms var(--ease)",
              }}
            />
          </div>
          <p className="mono text-right" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 4 }}>
            {loadProgress.toFixed(0)}%
          </p>
        </div>
      )}
    </div>
  );
}
