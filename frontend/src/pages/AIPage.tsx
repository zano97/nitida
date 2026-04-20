import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Bot,
  Trash2,
  Search,
  Activity,
  BarChart3,
  Map,
  Sparkles,
  Boxes,
} from "lucide-react";

import { Card } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { EmptyState } from "@/components/common/EmptyState";
import { Logo } from "@/components/brand/Logo";

import { ModelLoader } from "@/components/ai/ModelLoader";
import { ChatMessage, type ChatMsg, type ToolEvent, type SourceInfo, type ChatImage } from "@/components/ai/ChatMessage";
import { ChatInput } from "@/components/ai/ChatInput";
import { PDFViewerDialog } from "@/components/ai/PDFViewerDialog";
import { ImageViewerDialog } from "@/components/ai/ImageViewerDialog";
import { ParameterSelectorDialog, type HeatmapParameter } from "@/components/ai/ParameterSelector";
import {
  MvaFigureSelectorDialog,
  type MvaFigureOption,
} from "@/components/ai/MvaFigureSelector";
import { MaterialInputDialog } from "@/components/ai/MaterialInputDialog";
import { ThinkingIndicator } from "@/components/ai/ThinkingIndicator";

import { getAIStatus, sendChatMessage, clearChat, unloadModel, type ChatSSEEvent } from "@/api/ai";
import { useAppStore } from "@/store/appStore";
import { useChatStore } from "@/store/chatStore";
import { toast } from "sonner";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

let messageIdCounter = 0;
function nextMsgId() {
  return `msg_${++messageIdCounter}_${Date.now()}`;
}

// ---------------------------------------------------------------------------
// Quick Actions
// ---------------------------------------------------------------------------

interface QuickAction {
  icon: React.ReactNode;
  label: string;
  prompt?: string;
  /** If set, opens a dialog instead of sending a prompt directly */
  dialogAction?: "material_input";
}

function getQuickActions(materialName: string): QuickAction[] {
  const actions: QuickAction[] = [];

  actions.push({
    icon: <Search className="h-4 w-4" />,
    label: "Literature research",
    dialogAction: "material_input",
  });

  actions.push({
    icon: <Activity className="h-4 w-4" />,
    label: "Identify & assign my peaks",
    prompt: "Identify and assign my fitted Raman peaks. Get my current peaks, show the spectrum, search the literature for the material, and provide detailed peak assignments with a comparison table.",
  });

  actions.push({
    icon: <BarChart3 className="h-4 w-4" />,
    label: "Full analysis summary & maps",
    prompt: "Give me a complete summary report of my Raman analysis. Show the fitted spectrum, propose heatmap parameters so I can choose which to visualise, and interpret the results.",
  });

  actions.push({
    icon: <Map className="h-4 w-4" />,
    label: "Interpret spatial distribution",
    prompt: "Analyse the spatial distribution of my Raman map. Propose the heatmap parameters so I can choose which to visualise. Then describe any spatial patterns, heterogeneity, or regions of interest.",
  });

  actions.push({
    icon: <Boxes className="h-4 w-4" />,
    label: "Interpret multivariate analysis",
    prompt:
      "Interpret my multivariate analysis. " +
      "First call list_mva_models to see what I've run. " +
      "Then call get_mva_summary for each relevant model. " +
      "Then ALWAYS call propose_mva_figures and wait for me to choose which figures to render — DO NOT pick figures on your own. " +
      "After I select, call get_mva_figure_image for each chosen figure and interpret them.",
  });

  return actions;
}

// ---------------------------------------------------------------------------
// Main Page Component
// ---------------------------------------------------------------------------

export function AIPage() {
  const qc = useQueryClient();
  const materialName = useAppStore((s) => s.materialName);

  // Chat state lives in a persistent Zustand store so it survives when the
  // user navigates away from /ai while the agent is processing.
  const messages = useChatStore((s) => s.messages);
  const isStreaming = useChatStore((s) => s.isStreaming);
  const thinkingStatus = useChatStore((s) => s.thinkingStatus);
  const setMessagesStore = useChatStore((s) => s.setMessages);
  const setIsStreaming = useChatStore((s) => s.setIsStreaming);
  const setThinkingStatus = useChatStore((s) => s.setThinkingStatus);
  const clearChatStore = useChatStore((s) => s.clearChat);
  // Wrapper to keep the same setMessages(fn) API used below
  const setMessages = setMessagesStore;

  const [modelReady, setModelReady] = useState(false);

  // PDF viewer
  const [pdfDialogOpen, setPdfDialogOpen] = useState(false);
  const [pdfSource, setPdfSource] = useState<SourceInfo | null>(null);

  // Image viewer
  const [imageDialogOpen, setImageDialogOpen] = useState(false);
  const [viewingImage, setViewingImage] = useState<ChatImage | null>(null);

  // Parameter selector dialog (heatmap params)
  const [paramDialogOpen, setParamDialogOpen] = useState(false);
  const [paramDialogParams, setParamDialogParams] = useState<HeatmapParameter[]>([]);

  // MVA figure selector dialog
  const [mvaDialogOpen, setMvaDialogOpen] = useState(false);
  const [mvaDialogFigures, setMvaDialogFigures] = useState<MvaFigureOption[]>([]);

  // Material input dialog
  const [materialDialogOpen, setMaterialDialogOpen] = useState(false);

  // Scroll refs — we track whether the user is currently parked at the
  // bottom of the chat. If so, new messages auto-scroll; if the user has
  // scrolled up to read earlier content, we DON'T yank them back down on
  // every streaming delta.
  const scrollEndRef = useRef<HTMLDivElement>(null);
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef<boolean>(true);

  // Query model status
  const { data: aiStatus } = useQuery({
    queryKey: ["ai", "status"],
    queryFn: getAIStatus,
    refetchInterval: modelReady ? 30000 : 5000,
  });

  useEffect(() => {
    if (aiStatus?.model_loaded) setModelReady(true);
  }, [aiStatus?.model_loaded]);

  // Scroll-stickiness: auto-scroll to bottom on new messages ONLY if the
  // user hasn't scrolled up. We distinguish user-initiated scrolls
  // (wheel / touchmove / arrow+page keys) from programmatic scrolls so
  // that our own auto-scroll doesn't fight the user.
  useEffect(() => {
    if (!modelReady) return; // ScrollArea isn't mounted yet
    const viewport = scrollContainerRef.current?.querySelector<HTMLElement>(
      "[data-radix-scroll-area-viewport]",
    );
    if (!viewport) return;

    const unstick = () => {
      stickToBottomRef.current = false;
    };
    const maybeReStick = () => {
      const dist =
        viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop;
      if (dist < 48) stickToBottomRef.current = true;
    };
    const onKey = (e: KeyboardEvent) => {
      if (["ArrowUp", "PageUp", "Home"].includes(e.key)) unstick();
      else if (["ArrowDown", "PageDown", "End"].includes(e.key)) maybeReStick();
    };

    // wheel + touchmove = unambiguous user-initiated scroll intent
    viewport.addEventListener("wheel", unstick, { passive: true });
    viewport.addEventListener("touchmove", unstick, { passive: true });
    viewport.addEventListener("keydown", onKey);
    // scroll event re-sticks when the user manually returns to bottom
    viewport.addEventListener("scroll", maybeReStick, { passive: true });

    return () => {
      viewport.removeEventListener("wheel", unstick);
      viewport.removeEventListener("touchmove", unstick);
      viewport.removeEventListener("keydown", onKey);
      viewport.removeEventListener("scroll", maybeReStick);
    };
  }, [modelReady]);

  // Auto-scroll to bottom on new messages — but only if the user is
  // currently parked at the bottom. Uses direct scrollTop (not the smooth
  // scrollIntoView) so it doesn't animate against the user's scroll.
  useEffect(() => {
    if (!stickToBottomRef.current) return;
    const viewport = scrollContainerRef.current?.querySelector<HTMLElement>(
      "[data-radix-scroll-area-viewport]",
    );
    if (viewport) viewport.scrollTop = viewport.scrollHeight;
  }, [messages]);

  const clearMut = useMutation({
    mutationFn: clearChat,
    onSuccess: () => {
      clearChatStore();
      qc.invalidateQueries({ queryKey: ["ai"] });
    },
  });

  // ---------------------------------------------------------------------------
  // Send message handler
  // ---------------------------------------------------------------------------
  const handleSend = useCallback(
    async (
      messageText: string,
      attachments: { spectrum: boolean; heatmap: boolean; peaks: boolean },
    ) => {
      if (isStreaming) return;

      const userMsg: ChatMsg = {
        id: nextMsgId(),
        role: "user",
        content: messageText,
      };
      setMessages((prev) => [...prev, userMsg]);
      setIsStreaming(true);
      setThinkingStatus("Thinking");

      const assistantMsgId = nextMsgId();
      const toolActivityId = nextMsgId();
      let currentText = "";
      let toolEvents: ToolEvent[] = [];
      let sources: SourceInfo[] = [];
      let images: ChatImage[] = [];
      let hasToolActivity = false;

      try {
        await sendChatMessage(
          {
            message: messageText,
            attach_spectrum: attachments.spectrum,
            attach_heatmap: attachments.heatmap,
            attach_peaks: attachments.peaks,
            material_name: materialName || undefined,
          },
          (event: ChatSSEEvent) => {
            switch (event.type) {
              case "status":
                // Backend-driven label for the thinking indicator
                setThinkingStatus(event.message || "Thinking");
                break;

              case "text":
                setThinkingStatus(null);
                currentText += event.content || "";
                setMessages((prev) => {
                  const filtered = prev.filter((m) => m.id !== assistantMsgId);
                  return [
                    ...filtered,
                    {
                      id: assistantMsgId,
                      role: "assistant",
                      content: currentText,
                      sources: sources.length > 0 ? [...sources] : undefined,
                      images: images.length > 0 ? [...images] : undefined,
                      isStreaming: true,
                    },
                  ];
                });
                break;

              case "tool_start":
                hasToolActivity = true;
                setThinkingStatus(
                  ({
                    search_literature: "Searching literature",
                    read_paper: "Reading paper",
                    get_current_peaks: "Checking peaks",
                    get_analysis_summary: "Reviewing analysis",
                    get_spectrum_image: "Generating spectrum plot",
                    get_heatmap_image: "Generating heatmap",
                    list_mva_models: "Checking multivariate models",
                    get_mva_summary: "Reading MVA result",
                    propose_mva_figures: "Listing MVA visualizations",
                    get_mva_figure_image: "Rendering MVA figure",
                    get_feature_matrix_info: "Inspecting feature matrix",
                  } as Record<string, string>)[event.tool || ""] || null,
                );
                toolEvents = [
                  ...toolEvents,
                  { type: "tool_start", tool: event.tool || "", args: event.args, progress: [] },
                ];
                setMessages((prev) => {
                  const filtered = prev.filter((m) => m.id !== toolActivityId);
                  const assistantIdx = filtered.findIndex((m) => m.id === assistantMsgId);
                  const insertAt = assistantIdx >= 0 ? assistantIdx : filtered.length;
                  const newMsgs = [...filtered];
                  newMsgs.splice(insertAt, 0, {
                    id: toolActivityId,
                    role: "tool_activity",
                    content: "",
                    toolEvents: [...toolEvents],
                  });
                  return newMsgs;
                });
                break;

              case "progress": {
                // Attach to the currently-open tool_start
                const step = {
                  stage: event.stage || "",
                  status: (event.status || "trying") as "trying" | "ok" | "fail",
                  detail: event.detail,
                  index: event.index,
                  total: event.total,
                };
                // Find last tool_start and append the step
                let lastIdx = -1;
                for (let i = toolEvents.length - 1; i >= 0; i--) {
                  if (toolEvents[i].type === "tool_start") {
                    lastIdx = i;
                    break;
                  }
                }
                if (lastIdx >= 0) {
                  const updated = [...toolEvents];
                  const prev = updated[lastIdx];
                  updated[lastIdx] = {
                    ...prev,
                    progress: [...(prev.progress || []), step],
                  };
                  toolEvents = updated;
                  setMessages((prev2) =>
                    prev2.map((m) =>
                      m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m,
                    ),
                  );
                }
                break;
              }

              case "tool_result":
                setThinkingStatus("Reasoning");
                toolEvents = [
                  ...toolEvents,
                  { type: "tool_result", tool: event.tool || "", summary: event.summary },
                ];
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m,
                  ),
                );
                break;

              case "tool_error":
                setThinkingStatus("Reasoning");
                toolEvents = [
                  ...toolEvents,
                  {
                    type: "tool_result",
                    tool: event.tool || "",
                    summary: event.message || "Tool failed",
                    failed: true,
                  },
                ];
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m,
                  ),
                );
                break;

              case "image": {
                // Image from a tool call — add to the assistant message
                const b64 = (event as any).image_base64;
                const label = (event as any).label || "Image";
                if (b64) {
                  const newImg: ChatImage = {
                    src: `data:image/png;base64,${b64}`,
                    label,
                    tool: event.tool,
                  };
                  images = [...images, newImg];
                  // Update the assistant message with images (or create it)
                  setMessages((prev) => {
                    const existing = prev.find((m) => m.id === assistantMsgId);
                    if (existing) {
                      return prev.map((m) =>
                        m.id === assistantMsgId ? { ...m, images: [...images] } : m,
                      );
                    } else {
                      return [
                        ...prev,
                        {
                          id: assistantMsgId,
                          role: "assistant" as const,
                          content: currentText,
                          images: [...images],
                          isStreaming: true,
                        },
                      ];
                    }
                  });
                }
                break;
              }

              case "source":
                if (event.source) {
                  const newSource: SourceInfo = {
                    ...event.source,
                    index: event.index ?? sources.length,
                  };
                  if (!sources.some((s) => s.title === newSource.title)) {
                    sources = [...sources, newSource];
                  }
                }
                break;

              case "parameter_select": {
                // Open the heatmap parameter selector dialog
                const params = (event as any).parameters || [];
                setParamDialogParams(params);
                setParamDialogOpen(true);
                break;
              }

              case "mva_select": {
                // Open the MVA figure selector dialog
                const figs = (event.figures || []) as MvaFigureOption[];
                setMvaDialogFigures(figs);
                setMvaDialogOpen(true);
                break;
              }

              case "done":
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId
                      ? {
                          ...m,
                          isStreaming: false,
                          sources: sources.length > 0 ? [...sources] : undefined,
                          images: images.length > 0 ? [...images] : undefined,
                        }
                      : m,
                  ),
                );
                break;

              case "error":
                toast.error(event.message || "An error occurred");
                break;
            }
          },
        );
      } catch (e: any) {
        toast.error(e?.message || "Failed to send message");
      } finally {
        setIsStreaming(false);
        setThinkingStatus(null);
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, isStreaming: false } : m,
          ),
        );
      }
    },
    [isStreaming, materialName],
  );

  const handleQuickAction = useCallback(
    (action: QuickAction) => {
      if (action.dialogAction === "material_input") {
        setMaterialDialogOpen(true);
      } else if (action.prompt) {
        handleSend(action.prompt, { spectrum: false, heatmap: false, peaks: false });
      }
    },
    [handleSend],
  );

  const handleMaterialConfirm = useCallback(
    (name: string) => {
      handleSend(
        `Perform a literature research on ${name}. Search for published Raman spectra, identify the known peaks, and compare them with my fitted peaks. Show me the spectrum plot.`,
        { spectrum: false, heatmap: false, peaks: false },
      );
    },
    [handleSend],
  );

  // PDF viewer
  const handleViewPDF = useCallback((sourceIndex: number) => {
    for (const msg of messages) {
      if (msg.sources) {
        const src = msg.sources.find((s) => s.index === sourceIndex);
        if (src) {
          setPdfSource(src);
          setPdfDialogOpen(true);
          return;
        }
      }
    }
  }, [messages]);

  // Image viewer
  const handleViewImage = useCallback((image: ChatImage) => {
    setViewingImage(image);
    setImageDialogOpen(true);
  }, []);

  // Parameter selection confirmed from dialog — send as hidden system message
  const handleParameterSelect = useCallback(
    (selectedParams: string[]) => {
      const lines = selectedParams.map((name) => {
        const p = paramDialogParams.find((pp) => pp.name === name);
        return p?.description
          ? `- ${name}: ${p.description} → use P5 as z_min, P95 as z_max`
          : `- ${name}`;
      });
      const msg = `Generate heatmaps for these selected parameters. For each one, set z_min to the P5 value and z_max to the P95 value:\n${lines.join("\n")}`;

      // Send without showing a user bubble — inject directly as a system-style action
      handleSendHidden(msg);
    },
    [paramDialogParams],
  );

  // MVA figure selection confirmed — issue a hidden follow-up telling the
  // model to call get_mva_figure_image for each chosen pair.
  const handleMvaFigureSelect = useCallback(
    (chosen: MvaFigureOption[]) => {
      if (chosen.length === 0) return;
      const lines = chosen.map(
        (f) => `- model_id="${f.model_id}", view="${f.view}" (${f.label})`,
      );
      const msg =
        `Render the following multivariate figures by calling get_mva_figure_image once for each, ` +
        `then interpret each one in context:\n${lines.join("\n")}`;
      handleSendHidden(msg);
    },
    [],
  );

  // Send a message without showing it as a user bubble (for parameter selection follow-ups)
  const handleSendHidden = useCallback(
    async (messageText: string) => {
      if (isStreaming) return;
      setIsStreaming(true);
      setThinkingStatus("Thinking");

      const assistantMsgId = nextMsgId();
      const toolActivityId = nextMsgId();
      let currentText = "";
      let toolEvents: ToolEvent[] = [];
      let sources: SourceInfo[] = [];
      let images: ChatImage[] = [];

      try {
        await sendChatMessage(
          { message: messageText, material_name: materialName || undefined },
          (event: ChatSSEEvent) => {
            // Same handler logic as handleSend but without adding user message
            switch (event.type) {
              case "status":
                setThinkingStatus(event.message || "Thinking");
                break;
              case "text":
                setThinkingStatus(null);
                currentText += event.content || "";
                setMessages((prev) => {
                  const filtered = prev.filter((m) => m.id !== assistantMsgId);
                  return [...filtered, {
                    id: assistantMsgId, role: "assistant" as const, content: currentText,
                    sources: sources.length > 0 ? [...sources] : undefined,
                    images: images.length > 0 ? [...images] : undefined,
                    isStreaming: true,
                  }];
                });
                break;
              case "tool_start":
                setThinkingStatus(
                  ({
                    search_literature: "Searching literature",
                    read_paper: "Reading paper",
                    get_current_peaks: "Checking peaks",
                    get_analysis_summary: "Reviewing analysis",
                    get_spectrum_image: "Generating spectrum plot",
                    get_heatmap_image: "Generating heatmap",
                    list_mva_models: "Checking multivariate models",
                    get_mva_summary: "Reading MVA result",
                    propose_mva_figures: "Listing MVA visualizations",
                    get_mva_figure_image: "Rendering MVA figure",
                    get_feature_matrix_info: "Inspecting feature matrix",
                  } as Record<string, string>)[event.tool || ""] || null,
                );
                toolEvents = [...toolEvents, { type: "tool_start", tool: event.tool || "", args: event.args, progress: [] }];
                setMessages((prev) => {
                  const filtered = prev.filter((m) => m.id !== toolActivityId);
                  const aidx = filtered.findIndex((m) => m.id === assistantMsgId);
                  const at = aidx >= 0 ? aidx : filtered.length;
                  const n = [...filtered];
                  n.splice(at, 0, { id: toolActivityId, role: "tool_activity" as const, content: "", toolEvents: [...toolEvents] });
                  return n;
                });
                break;
              case "progress": {
                const step = {
                  stage: event.stage || "",
                  status: (event.status || "trying") as "trying" | "ok" | "fail",
                  detail: event.detail,
                  index: event.index,
                  total: event.total,
                };
                let lastIdx = -1;
                for (let i = toolEvents.length - 1; i >= 0; i--) {
                  if (toolEvents[i].type === "tool_start") { lastIdx = i; break; }
                }
                if (lastIdx >= 0) {
                  const updated = [...toolEvents];
                  const prev = updated[lastIdx];
                  updated[lastIdx] = { ...prev, progress: [...(prev.progress || []), step] };
                  toolEvents = updated;
                  setMessages((prev2) =>
                    prev2.map((m) => m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m),
                  );
                }
                break;
              }
              case "tool_result":
                setThinkingStatus("Reasoning");
                toolEvents = [...toolEvents, { type: "tool_result", tool: event.tool || "", summary: event.summary }];
                setMessages((prev) => prev.map((m) => m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m));
                break;
              case "tool_error":
                setThinkingStatus("Reasoning");
                toolEvents = [...toolEvents, { type: "tool_result", tool: event.tool || "", summary: event.message || "Tool failed", failed: true }];
                setMessages((prev) => prev.map((m) => m.id === toolActivityId ? { ...m, toolEvents: [...toolEvents] } : m));
                break;
              case "image": {
                const b64 = (event as any).image_base64;
                const label = (event as any).label || "Image";
                if (b64) {
                  images = [...images, { src: `data:image/png;base64,${b64}`, label, tool: event.tool }];
                  setMessages((prev) => {
                    const ex = prev.find((m) => m.id === assistantMsgId);
                    if (ex) return prev.map((m) => m.id === assistantMsgId ? { ...m, images: [...images] } : m);
                    return [...prev, { id: assistantMsgId, role: "assistant" as const, content: currentText, images: [...images], isStreaming: true }];
                  });
                }
                break;
              }
              case "source":
                if (event.source) {
                  const ns: SourceInfo = { ...event.source, index: event.index ?? sources.length };
                  if (!sources.some((s) => s.title === ns.title)) sources = [...sources, ns];
                }
                break;
              case "parameter_select":
                setParamDialogParams((event as any).parameters || []);
                setParamDialogOpen(true);
                break;
              case "mva_select": {
                const figs = (event.figures || []) as MvaFigureOption[];
                setMvaDialogFigures(figs);
                setMvaDialogOpen(true);
                break;
              }
              case "done":
                setMessages((prev) => prev.map((m) => m.id === assistantMsgId ? { ...m, isStreaming: false, sources: sources.length > 0 ? [...sources] : undefined, images: images.length > 0 ? [...images] : undefined } : m));
                break;
              case "error":
                toast.error(event.message || "An error occurred");
                break;
            }
          },
        );
      } catch (e: any) {
        toast.error(e?.message || "Failed");
      } finally {
        setIsStreaming(false);
        setThinkingStatus(null);
        setMessages((prev) => prev.map((m) => m.id === assistantMsgId ? { ...m, isStreaming: false } : m));
      }
    },
    [isStreaming, materialName],
  );

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------
  const quickActions = getQuickActions(materialName);

  const unloadMut = useMutation({
    mutationFn: unloadModel,
    onSuccess: () => {
      setModelReady(false);
      qc.invalidateQueries({ queryKey: ["ai", "status"] });
    },
  });

  return (
    <div className="flex flex-col h-full">
      <PageHead
        eyebrow="Tool · Local AI"
        title="AI Research Assistant"
        desc="Local LLM via Ollama — searches literature, compares peaks and interprets your spatial maps. No API keys."
        actions={
          <>
            {modelReady && (
              <span className="chip ok">
                <span className="badge-dot" style={{ background: "var(--viz-ok)", marginRight: 0 }} />
                Model loaded
              </span>
            )}
            {modelReady && (
              <Button
                size="sm"
                variant="outline"
                onClick={() => unloadMut.mutate()}
                disabled={unloadMut.isPending}
              >
                Unload
              </Button>
            )}
            {messages.length > 0 && (
              <Button
                size="sm"
                variant="outline"
                onClick={() => clearMut.mutate()}
                disabled={clearMut.isPending || isStreaming}
              >
                <Trash2 className="mr-1.5 h-3.5 w-3.5" />
                Clear chat
              </Button>
            )}
          </>
        }
      />
        {/* Model Loader — only visible while the model isn't ready yet.
            Once loaded, state/unload moves into the PageHead actions above. */}
        {!modelReady && (
          <ModelLoader
            onModelLoaded={() => setModelReady(true)}
            onModelUnloaded={() => setModelReady(false)}
          />
        )}

        {/* 2-col workbench: Quick actions + Chat (matches Spectra design) */}
        {modelReady ? (
          <div
            className="grid gap-5"
            style={{ gridTemplateColumns: "260px 1fr" }}
          >
            {/* ── left: Quick actions + session memory ─────────────────── */}
            <Panel title="Quick actions" sub="Prompts">
              <div className="space-y-2">
                {quickActions.map((action, i) => (
                  <button
                    key={i}
                    onClick={() => handleQuickAction(action)}
                    disabled={isStreaming}
                    className="panel w-full text-left cursor-pointer transition-colors disabled:opacity-50"
                    style={{ padding: 10 }}
                    type="button"
                  >
                    <div style={{ fontSize: 12, fontWeight: 500, color: "var(--ink)" }}>
                      {action.label}
                    </div>
                    {action.prompt && (
                      <div className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 2, letterSpacing: "0.04em" }}>
                        {action.prompt.slice(0, 40)}…
                      </div>
                    )}
                  </button>
                ))}
              </div>
              <div className="divider-h my-4" />
              <div className="eyebrow mb-2">Session memory</div>
              <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", lineHeight: 1.7 }}>
                · {messages.length} messages<br />
                · {messages.filter(m => m.role === "user").length} user prompts<br />
                · Local · No telemetry
              </div>
            </Panel>

            {/* ── right: chat area ─────────────────────────────────────── */}
            <div
              className="panel relative overflow-hidden flex flex-col"
              style={{ height: "calc(100vh - 280px)", minHeight: 500 }}
            >
              {/* Brand powder aurora — very soft, matches splash DNA */}
              <div
                aria-hidden
                style={{
                  position: "absolute",
                  inset: 0,
                  background: "var(--aurora)",
                  opacity: 0.18,
                  filter: "blur(38px)",
                  pointerEvents: "none",
                }}
              />
              {/* Header pill */}
              <header
                style={{
                  position: "relative",
                  padding: "10px 14px",
                  borderBottom: "1px solid var(--line)",
                  background: "color-mix(in oklch, var(--bg-elev) 92%, transparent)",
                  backdropFilter: "blur(8px)",
                }}
              >
                <div className="flex items-center gap-3">
                  <div
                    className="inline-flex items-center gap-2"
                    style={{
                      padding: "5px 12px 5px 6px",
                      borderRadius: 999,
                      background: "var(--bg-sunken)",
                      border: "1px solid var(--line)",
                    }}
                  >
                    <Logo variant="d" size={18} withWordmark={false} />
                    <span className="wordmark" style={{ fontSize: 14 }}>Spectra</span>
                    <span style={{ width: 1, height: 11, background: "var(--line)" }} />
                    <span
                      className="mono"
                      style={{ fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.22em", textTransform: "uppercase", fontWeight: 500 }}
                    >
                      Assistant
                    </span>
                  </div>
                  <div style={{ flex: 1 }} />
                  <div
                    className="flex items-center gap-2 mono"
                    style={{ fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.05em", textTransform: "uppercase" }}
                  >
                    <span className="badge-dot pulse" style={{ background: "var(--viz-ok)", marginRight: 0 }} />
                    local · private
                  </div>
                </div>
              </header>

              <ScrollArea ref={scrollContainerRef} className="flex-1 min-h-0 relative">
                <div className="p-4 space-y-4">
                  {messages.length === 0 ? (
                    <div className="flex flex-col items-center justify-center py-12 px-4">
                      <div
                        className="inline-flex items-center justify-center mb-4"
                        style={{
                          width: 56,
                          height: 56,
                          borderRadius: 14,
                          background: "var(--bg-elev)",
                          border: "1px solid var(--line)",
                          color: "var(--accent-ink)",
                          boxShadow: "var(--shadow-sm)",
                        }}
                      >
                        <Sparkles className="h-6 w-6" />
                      </div>
                      <h3
                        className="serif mb-2"
                        style={{ fontSize: 22, fontWeight: 400, letterSpacing: "-0.01em", color: "var(--ink)" }}
                      >
                        How can I help with your spectra?
                      </h3>
                      <p style={{ fontSize: 13, color: "var(--ink-muted)", textAlign: "center", maxWidth: 460 }}>
                        I can search literature, compare your fitted peaks with published values, and interpret spatial maps. Start with a quick action on the left — or type a question below.
                      </p>
                    </div>
                  ) : (
                    <>
                      {messages.map((msg) => (
                        <ChatMessage
                          key={msg.id}
                          message={msg}
                          onViewPDF={handleViewPDF}
                          onViewImage={handleViewImage}
                        />
                      ))}
                      {isStreaming && thinkingStatus && (
                        <ThinkingIndicator status={thinkingStatus} />
                      )}
                    </>
                  )}
                  <div ref={scrollEndRef} />
                </div>
              </ScrollArea>

              <div
                style={{
                  position: "relative",
                  borderTop: "1px solid var(--line)",
                  padding: 14,
                  background: "color-mix(in oklch, var(--bg-elev) 92%, transparent)",
                  backdropFilter: "blur(8px)",
                }}
              >
                <ChatInput
                  onSend={handleSend}
                  disabled={!modelReady}
                  isStreaming={isStreaming}
                />
              </div>
            </div>
          </div>
        ) : (
          <div
            className="panel relative overflow-hidden flex flex-col items-center justify-center text-center"
            style={{ padding: "56px 32px", minHeight: 360 }}
          >
            {/* Brand powder aurora behind the idle state — same DNA as splash */}
            <div
              aria-hidden
              style={{
                position: "absolute",
                inset: 0,
                background: "var(--aurora)",
                opacity: 0.18,
                filter: "blur(38px)",
                pointerEvents: "none",
              }}
            />
            <div style={{ position: "relative" }}>
              <div
                className="inline-flex items-center justify-center mb-5"
                style={{
                  width: 64,
                  height: 64,
                  borderRadius: 16,
                  background: "var(--bg-elev)",
                  border: "1px solid var(--line)",
                  boxShadow: "var(--shadow-sm)",
                }}
              >
                <Logo variant="d" size={30} withWordmark={false} />
              </div>
              <h3
                className="serif"
                style={{ fontSize: 22, fontWeight: 400, letterSpacing: "-0.01em", color: "var(--ink)", margin: 0 }}
              >
                Spectra<span style={{ color: "var(--accent)" }}>.</span> assistant idle
              </h3>
              <p className="mono mt-3" style={{ fontSize: 11, color: "var(--ink-muted)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
                Use the action above to load the model
              </p>
            </div>
          </div>
        )}

      {/* PDF Viewer Dialog */}
      {pdfSource && (
        <PDFViewerDialog
          open={pdfDialogOpen}
          onOpenChange={setPdfDialogOpen}
          sourceIndex={pdfSource.index}
          title={pdfSource.title}
          doi={pdfSource.doi}
          url={pdfSource.url}
        />
      )}

      {/* Image Viewer Dialog */}
      {viewingImage && (
        <ImageViewerDialog
          open={imageDialogOpen}
          onOpenChange={setImageDialogOpen}
          imageSrc={viewingImage.src}
          label={viewingImage.label}
        />
      )}

      {/* Heatmap Parameter Selector Dialog */}
      <ParameterSelectorDialog
        open={paramDialogOpen}
        onOpenChange={setParamDialogOpen}
        parameters={paramDialogParams}
        onConfirm={handleParameterSelect}
      />

      {/* MVA Figure Selector Dialog */}
      <MvaFigureSelectorDialog
        open={mvaDialogOpen}
        onOpenChange={setMvaDialogOpen}
        figures={mvaDialogFigures}
        onConfirm={handleMvaFigureSelect}
      />

      {/* Material Name Input Dialog */}
      <MaterialInputDialog
        open={materialDialogOpen}
        onOpenChange={setMaterialDialogOpen}
        defaultValue={materialName}
        onConfirm={handleMaterialConfirm}
      />
    </div>
  );
}
