import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot, Download, Loader2, Power, PowerOff, AlertCircle, CheckCircle2, Cpu } from "lucide-react";

import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { getAIStatus, loadModel, unloadModel } from "@/api/ai";

interface ModelLoaderProps {
  onModelLoaded: () => void;
  onModelUnloaded: () => void;
}

export function ModelLoader({ onModelLoaded, onModelUnloaded }: ModelLoaderProps) {
  const qc = useQueryClient();
  const [loadProgress, setLoadProgress] = useState<number | null>(null);
  const [loadMessage, setLoadMessage] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const { data: status, isLoading: statusLoading } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    refetchInterval: isLoading ? 3000 : 10000,
  });

  const handleLoad = async () => {
    setIsLoading(true);
    setLoadProgress(0);
    setLoadMessage("Connecting...");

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
  const modelName = status?.model_name ?? "gemma4:e4b";

  // Determine state
  let stateIcon: React.ReactNode;
  let stateText: string;
  let stateColor: string;

  if (!ollamaInstalled) {
    stateIcon = <AlertCircle className="h-4 w-4 text-amber-500" />;
    stateText = "Ollama package not installed";
    stateColor = "text-amber-500";
  } else if (!ollamaRunning) {
    stateIcon = <AlertCircle className="h-4 w-4 text-amber-500" />;
    stateText = "Ollama server not running";
    stateColor = "text-amber-500";
  } else if (isLoading) {
    stateIcon = <Loader2 className="h-4 w-4 animate-spin text-blue-500" />;
    stateText = loadMessage || "Loading...";
    stateColor = "text-blue-500";
  } else if (modelLoaded) {
    stateIcon = <CheckCircle2 className="h-4 w-4 text-green-500" />;
    stateText = "Model ready";
    stateColor = "text-green-500";
  } else if (modelPulled) {
    stateIcon = <Cpu className="h-4 w-4 text-muted-foreground" />;
    stateText = "Model available (not loaded)";
    stateColor = "text-muted-foreground";
  } else {
    stateIcon = <Download className="h-4 w-4 text-muted-foreground" />;
    stateText = "Model not downloaded yet";
    stateColor = "text-muted-foreground";
  }

  return (
    <Card>
      <CardContent className="py-4">
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-primary/10">
              <Bot className="h-5 w-5 text-primary" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <p className="text-sm font-medium">AI Engine</p>
                <span className="inline-flex items-center rounded-full bg-muted px-2 py-0.5 text-[10px] font-medium text-muted-foreground">
                  LOCAL
                </span>
              </div>
              <div className={`flex items-center gap-1.5 text-xs ${stateColor}`}>
                {stateIcon}
                <span className="truncate">{stateText}</span>
              </div>
            </div>
          </div>

          <div className="shrink-0">
            {!ollamaInstalled || !ollamaRunning ? (
              <div className="text-right">
                <p className="text-[10px] text-muted-foreground max-w-[160px]">
                  {!ollamaInstalled
                    ? "Install ollama pip package and Ollama app"
                    : "Start Ollama with 'ollama serve'"}
                </p>
              </div>
            ) : modelLoaded ? (
              <Button
                size="sm"
                variant="outline"
                onClick={() => unloadMut.mutate()}
                disabled={unloadMut.isPending}
              >
                <PowerOff className="mr-1.5 h-3.5 w-3.5" />
                Unload
              </Button>
            ) : (
              <Button
                size="sm"
                onClick={handleLoad}
                disabled={isLoading}
              >
                {isLoading ? (
                  <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Power className="mr-1.5 h-3.5 w-3.5" />
                )}
                {!modelPulled ? "Download & Load" : "Load Model"}
              </Button>
            )}
          </div>
        </div>

        {isLoading && loadProgress !== null && loadProgress < 100 && (
          <div className="mt-3 space-y-1">
            <Progress value={loadProgress} />
            <p className="text-[10px] text-muted-foreground text-right">
              {loadProgress.toFixed(0)}%
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
