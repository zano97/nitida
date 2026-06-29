import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertCircle,
  CheckCircle2,
  Download,
  ExternalLink,
  Loader2,
  PlayCircle,
  Power,
  RefreshCw,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  getAIStatus,
  loadModel,
  startOllamaServer,
  unloadModel,
} from "@/api/ai";
import { openSystemUrl } from "@/api/system";

interface ModelLoaderProps {
  onModelLoaded: () => void;
  onModelUnloaded: () => void;
}

type Tone = "ok" | "warn" | "err" | "accent" | "muted";

type StepKey = "binary" | "server" | "model" | "load";

/**
 * AI setup wizard. Walks the user through:
 *   1. Install Ollama (opens the download page if it isn't on disk)
 *   2. Start the Ollama server (launches the daemon for them)
 *   3. Download the required model (streams the pull progress)
 *   4. Load the model into RAM
 *
 * Each step auto-advances on success; the user only clicks the button for
 * the step that's currently blocking.
 */
export function ModelLoader({ onModelLoaded, onModelUnloaded }: ModelLoaderProps) {
  const qc = useQueryClient();
  const [pullProgress, setPullProgress] = useState<number | null>(null);
  const [busyMessage, setBusyMessage] = useState("");
  const [busyStep, setBusyStep] = useState<StepKey | null>(null);

  const { data: status, refetch, isFetching } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    refetchInterval: busyStep ? 2000 : 10000,
  });

  const ollamaInstalled = status?.ollama_installed ?? false;
  const binaryInstalled = status?.ollama_binary_installed ?? false;
  const ollamaRunning = status?.ollama_available ?? false;
  const modelPulled = status?.model_pulled ?? false;
  const modelLoaded = status?.model_loaded ?? false;
  const modelName = status?.model_name || "the AI model";
  const platform = status?.platform || "";
  const downloadUrl = status?.download_url || "https://ollama.com/download";

  const platformLabel =
    platform === "darwin" ? "macOS" : platform.startsWith("win") ? "Windows" : "Linux";

  // ---- Actions --------------------------------------------------------

  const startServerMut = useMutation({
    mutationFn: startOllamaServer,
    onMutate: () => {
      setBusyStep("server");
      setBusyMessage("Starting Ollama…");
    },
    onSuccess: (r) => {
      if (r.started) {
        toast.success("Ollama is now running");
      } else {
        toast.error("Ollama took too long to start — try again.");
      }
      qc.invalidateQueries({ queryKey: ["ai", "status"] });
    },
    onError: (err: any) => {
      const detail = err?.response?.data?.detail ?? "Could not start Ollama.";
      toast.error(detail);
    },
    onSettled: () => {
      setBusyStep(null);
      setBusyMessage("");
    },
  });

  const handleDownloadOllama = async () => {
    // pywebview (used by the native bundle) swallows `window.open` / `_blank`
    // links — they open inside the app window instead of handing off to the
    // user's system browser. Route the request through the backend so
    // Python's `webbrowser.open` picks the right target every time.
    try {
      await openSystemUrl(downloadUrl);
    } catch {
      // As a fallback (e.g. dev mode in plain browser), use the classic path.
      window.open(downloadUrl, "_blank", "noopener,noreferrer");
    }
  };

  const handleLoad = async () => {
    setBusyStep(modelPulled ? "load" : "model");
    setBusyMessage(modelPulled ? "Loading model into memory…" : "Downloading model…");
    setPullProgress(modelPulled ? null : 0);
    try {
      await loadModel({
        onStatus: (msg) => setBusyMessage(msg),
        onPullProgress: (p) => setPullProgress(p),
        onReady: () => {
          setBusyStep(null);
          setBusyMessage("");
          setPullProgress(null);
          qc.invalidateQueries({ queryKey: ["ai", "status"] });
          onModelLoaded();
        },
        onError: (msg) => {
          setBusyStep(null);
          setBusyMessage("");
          setPullProgress(null);
          toast.error(msg);
        },
      });
    } catch {
      setBusyStep(null);
      setBusyMessage("");
      setPullProgress(null);
    }
  };

  const unloadMut = useMutation({
    mutationFn: unloadModel,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["ai", "status"] });
      onModelUnloaded();
    },
  });

  // Hide the wizard entirely once the model is in RAM.
  if (modelLoaded) return null;

  // ---- Derive the current step + action row --------------------------

  const steps: Array<{
    key: StepKey;
    label: string;
    done: boolean;
    current: boolean;
    pending: boolean;
  }> = [
    { key: "binary", label: "Install Ollama", done: binaryInstalled, current: false, pending: false },
    { key: "server", label: "Start server", done: ollamaRunning, current: false, pending: false },
    { key: "model", label: `Download ${modelName}`, done: modelPulled && ollamaRunning, current: false, pending: false },
    { key: "load", label: "Load into memory", done: false, current: false, pending: false },
  ];
  // The first not-done step is "current" — that's where the user clicks.
  const currentStepIdx = steps.findIndex((s) => !s.done);
  if (currentStepIdx >= 0) steps[currentStepIdx].current = true;
  steps.forEach((s, i) => (s.pending = i > currentStepIdx && !s.done && currentStepIdx >= 0));

  // Map the blocking step to an action button + helper copy.
  let chipTone: Tone = "muted";
  let chipLabel = "Preparing…";
  let helper = "";
  let primaryAction: React.ReactNode = null;

  if (!ollamaInstalled) {
    chipTone = "err";
    chipLabel = "AI SDK missing";
    helper = "The Ollama Python SDK wasn't bundled with this build. Rebuild with --include-package=ollama.";
  } else if (!binaryInstalled) {
    chipTone = "warn";
    chipLabel = "Ollama not installed";
    helper = `Nitida's AI assistant needs the free Ollama app (${platformLabel}). Install it, then come back here.`;
    primaryAction = (
      <Button size="sm" variant="accent" type="button" onClick={handleDownloadOllama}>
        <ExternalLink className="mr-1.5 h-3.5 w-3.5" />
        Download Ollama for {platformLabel}
      </Button>
    );
  } else if (!ollamaRunning) {
    chipTone = "warn";
    chipLabel = "Ollama not running";
    helper = "Ollama is installed but not active. Start it once and it'll launch automatically next time.";
    primaryAction = (
      <Button
        size="sm"
        variant="accent"
        type="button"
        onClick={() => startServerMut.mutate()}
        disabled={startServerMut.isPending}
      >
        {startServerMut.isPending ? (
          <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
        ) : (
          <PlayCircle className="mr-1.5 h-3.5 w-3.5" />
        )}
        Start Ollama
      </Button>
    );
  } else if (!modelPulled) {
    chipTone = "accent";
    chipLabel = busyStep === "model" ? "Downloading model…" : "Model not downloaded";
    helper = busyStep === "model"
      ? "The model downloads once (several GB, depending on the model) and stays on disk."
      : `The ${modelName} model will be fetched from Ollama's registry (several GB). It's a one-time download.`;
    primaryAction = busyStep === "model" ? null : (
      <Button size="sm" variant="accent" type="button" onClick={handleLoad}>
        <Download className="mr-1.5 h-3.5 w-3.5" />
        Download &amp; load
      </Button>
    );
  } else {
    chipTone = "ok";
    chipLabel = busyStep === "load" ? "Loading into memory…" : "Ready to load";
    helper = busyStep === "load"
      ? "Loading the model into memory — this can take up to a minute the first time."
      : "Everything is in place — load the model into RAM to start chatting.";
    primaryAction = busyStep === "load" ? null : (
      <Button size="sm" variant="accent" type="button" onClick={handleLoad}>
        <Power className="mr-1.5 h-3.5 w-3.5" />
        Load model
      </Button>
    );
  }

  return (
    <div className="panel flex flex-col gap-3" style={{ padding: "14px 16px" }}>
      <div className="flex flex-wrap items-center gap-3">
        <span className={`chip ${chipTone}`} style={{ gap: 6 }}>
          {chipTone === "ok" ? (
            <CheckCircle2 className="h-3 w-3" />
          ) : busyStep ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <AlertCircle className="h-3 w-3" />
          )}
          {chipLabel}
        </span>

        <div style={{ flex: 1 }} />

        {primaryAction}

        <Button
          size="sm"
          variant="ghost"
          type="button"
          onClick={() => refetch()}
          disabled={isFetching || !!busyStep}
          title="Re-check status"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? "animate-spin" : ""}`} />
        </Button>
      </div>

      {helper && (
        <p
          style={{
            fontSize: "var(--fs-sm)",
            color: "var(--ink-muted)",
            lineHeight: 1.5,
            margin: 0,
          }}
        >
          {helper}
        </p>
      )}

      {/* Stepper — shows the user where they are in the flow. */}
      <ol
        className="mono"
        style={{
          display: "flex",
          gap: 14,
          padding: 0,
          margin: 0,
          listStyle: "none",
          fontSize: "var(--fs-xxs)",
          letterSpacing: "0.12em",
          textTransform: "uppercase",
          color: "var(--ink-muted)",
          flexWrap: "wrap",
        }}
      >
        {steps.map((s, i) => (
          <li
            key={s.key}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              color: s.done
                ? "var(--viz-ok, #16a34a)"
                : s.current
                  ? "var(--ink)"
                  : "var(--ink-dim)",
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: s.done
                  ? "var(--viz-ok, #16a34a)"
                  : s.current
                    ? "var(--accent)"
                    : "var(--line-strong)",
              }}
            />
            {String(i + 1).padStart(2, "0")} · {s.label}
            {s.done && <CheckCircle2 className="h-3 w-3" style={{ marginLeft: 2 }} />}
          </li>
        ))}
      </ol>

      {busyStep === "model" && pullProgress !== null && pullProgress < 100 && (
        <div>
          <div
            style={{
              height: 4,
              borderRadius: 2,
              background: "var(--bg-sunken)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${pullProgress}%`,
                height: "100%",
                background: "var(--accent)",
                transition: "width 300ms var(--ease)",
              }}
            />
          </div>
          <p
            className="mono text-right"
            style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 4 }}
          >
            {busyMessage} · {pullProgress.toFixed(0)}%
          </p>
        </div>
      )}
    </div>
  );
}
