/**
 * Chat store for the AI Research Assistant.
 *
 * Lives outside React lifecycle so the conversation (messages, in-flight
 * streaming, sources) survives when the user navigates away from the AI
 * page. The SSE callback writes directly to this store via stable setters,
 * so even after unmount the stream continues updating state, and when the
 * user returns to /ai the UI re-renders with the latest state.
 */

import { create } from "zustand";
import type {
  ChatMsg,
  ToolEvent,
  SourceInfo,
  ChatImage,
} from "@/components/ai/ChatMessage";
import type { HeatmapParameter } from "@/components/ai/ParameterSelector";

interface ChatState {
  messages: ChatMsg[];
  isStreaming: boolean;
  thinkingStatus: string | null;

  // Streaming context (mutable scratch for the active SSE call)
  activeAssistantId: string | null;
  activeToolActivityId: string | null;
  activeText: string;
  activeToolEvents: ToolEvent[];
  activeSources: SourceInfo[];
  activeImages: ChatImage[];

  // UI-only state also kept here so it isn't lost on tab switch
  pendingParamDialogParams: HeatmapParameter[] | null;

  // Setters
  setMessages: (updater: (prev: ChatMsg[]) => ChatMsg[]) => void;
  pushMessage: (msg: ChatMsg) => void;
  updateMessage: (id: string, patch: Partial<ChatMsg>) => void;
  setIsStreaming: (b: boolean) => void;
  setThinkingStatus: (s: string | null) => void;
  resetActive: (assistantId: string, toolActivityId: string) => void;
  setActiveText: (t: string) => void;
  setActiveToolEvents: (e: ToolEvent[]) => void;
  setActiveSources: (s: SourceInfo[]) => void;
  setActiveImages: (i: ChatImage[]) => void;
  setPendingParamDialogParams: (p: HeatmapParameter[] | null) => void;
  clearChat: () => void;
}

export const useChatStore = create<ChatState>((set) => ({
  messages: [],
  isStreaming: false,
  thinkingStatus: null,

  activeAssistantId: null,
  activeToolActivityId: null,
  activeText: "",
  activeToolEvents: [],
  activeSources: [],
  activeImages: [],

  pendingParamDialogParams: null,

  setMessages: (updater) => set((s) => ({ messages: updater(s.messages) })),
  pushMessage: (msg) => set((s) => ({ messages: [...s.messages, msg] })),
  updateMessage: (id, patch) =>
    set((s) => ({
      messages: s.messages.map((m) => (m.id === id ? { ...m, ...patch } : m)),
    })),
  setIsStreaming: (isStreaming) => set({ isStreaming }),
  setThinkingStatus: (thinkingStatus) => set({ thinkingStatus }),

  resetActive: (assistantId, toolActivityId) =>
    set({
      activeAssistantId: assistantId,
      activeToolActivityId: toolActivityId,
      activeText: "",
      activeToolEvents: [],
      activeSources: [],
      activeImages: [],
    }),
  setActiveText: (activeText) => set({ activeText }),
  setActiveToolEvents: (activeToolEvents) => set({ activeToolEvents }),
  setActiveSources: (activeSources) => set({ activeSources }),
  setActiveImages: (activeImages) => set({ activeImages }),
  setPendingParamDialogParams: (pendingParamDialogParams) =>
    set({ pendingParamDialogParams }),

  clearChat: () =>
    set({
      messages: [],
      isStreaming: false,
      thinkingStatus: null,
      activeAssistantId: null,
      activeToolActivityId: null,
      activeText: "",
      activeToolEvents: [],
      activeSources: [],
      activeImages: [],
      pendingParamDialogParams: null,
    }),
}));
