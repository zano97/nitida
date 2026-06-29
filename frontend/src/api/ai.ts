import { api } from "./client";
import type { AxiosRequestConfig } from "axios";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface AIStatus {
  ollama_available: boolean;            // server responding on :11434
  ollama_installed: boolean;            // python SDK available
  ollama_binary_installed: boolean;     // Ollama.app / ollama.exe present on OS
  model_loaded: boolean;
  model_name: string;
  model_pulled: boolean;
  chat_history_length: number;
  platform: string;                     // "darwin" | "win32" | "linux"
  download_url: string;                 // Ollama installer URL for the user's OS
}

export interface ChatSource {
  index: number;
  title: string;
  authors: string;
  year: string;
  doi?: string;
  url?: string;
  has_abstract: boolean;
}

export interface ChatRequest {
  message: string;
  attach_spectrum?: boolean;
  attach_heatmap?: boolean;
  heatmap_parameter?: string;
  attach_peaks?: boolean;
  material_name?: string;
}

// ---------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------

export function getAIStatus() {
  return api.get<AIStatus>("/ai/status");
}

/** Ask the backend to launch the local Ollama daemon. Blocks up to ~10s. */
export function startOllamaServer() {
  return api.post<{ started: boolean; already_running: boolean }>(
    "/ai/start-server",
    undefined,
    { silent: true },
  );
}

// ---------------------------------------------------------------------------
// Load / Unload model (SSE)
// ---------------------------------------------------------------------------

interface LoadModelCallbacks {
  onStatus: (message: string) => void;
  onPullProgress: (progress: number) => void;
  onReady: () => void;
  onError: (message: string) => void;
}

export async function loadModel(callbacks: LoadModelCallbacks): Promise<void> {
  // We use fetch directly for SSE since axios doesn't support streaming well
  const sessionId = localStorage.getItem("nitida.sessionId") || "";
  const baseUrl = import.meta.env.VITE_API_BASE_URL || "/api";

  const response = await fetch(`${baseUrl}/ai/load-model`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sessionId,
    },
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: "Failed to load model" }));
    callbacks.onError(err.detail || "Failed to load model");
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    callbacks.onError("No response stream");
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";
  // Persist across read() chunks: an `event:`/`data:` pair can be split across
  // two chunks (the final "done" event very often is). loadModel switches on
  // eventType with no data.type fallback, so a per-chunk reset would drop the
  // "done" event → onReady() never fires → stuck on "Loading into memory…".
  let eventType = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // Parse SSE events from buffer
    const lines = buffer.split("\n");
    buffer = lines.pop() || ""; // Keep incomplete line in buffer

    for (const line of lines) {
      if (line.startsWith("event: ")) {
        eventType = line.slice(7).trim();
      } else if (line.startsWith("data: ")) {
        const dataStr = line.slice(6);
        try {
          const data = JSON.parse(dataStr);
          switch (eventType) {
            case "status":
              callbacks.onStatus(data.message || "");
              break;
            case "pull_progress":
              callbacks.onPullProgress(data.progress ?? 0);
              callbacks.onStatus(data.status || "Downloading...");
              break;
            case "error":
              callbacks.onError(data.message || "Unknown error");
              return;
            case "done":
              callbacks.onReady();
              return;
          }
        } catch {
          // skip malformed JSON
        }
      }
    }
  }
}

export function unloadModel() {
  return api.post<{ success: boolean; message: string }>("/ai/unload-model", {});
}

// ---------------------------------------------------------------------------
// Chat (SSE stream)
// ---------------------------------------------------------------------------

export interface ChatSSEEvent {
  type:
    | "text"
    | "status"
    | "progress"
    | "tool_start"
    | "tool_result"
    | "tool_error"
    | "source"
    | "image"
    | "parameter_select"
    | "mva_select"
    | "done"
    | "error";
  content?: string;
  tool?: string;
  args?: Record<string, unknown>;
  summary?: string;
  source?: {
    title: string;
    authors: string;
    year: string;
    doi?: string;
    url?: string;
    has_abstract?: boolean;
  };
  index?: number;
  message?: string;
  // Image events
  image_base64?: string;
  label?: string;
  // Heatmap parameter select events
  parameters?: Array<{ name: string; label: string; description?: string }>;
  // MVA figure select events
  figures?: Array<{
    name: string; // "model_id::view"
    model_id: string;
    method: string;
    view: string;
    label: string;
  }>;
  // Status event
  phase?: string;
  // Progress event (inside a tool call)
  stage?: string;
  status?: "trying" | "ok" | "fail";
  detail?: string;
  total?: number;
}

export async function sendChatMessage(
  body: ChatRequest,
  onEvent: (event: ChatSSEEvent) => void,
): Promise<void> {
  const sessionId = localStorage.getItem("nitida.sessionId") || "";
  const baseUrl = import.meta.env.VITE_API_BASE_URL || "/api";

  const response = await fetch(`${baseUrl}/ai/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sessionId,
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: "Chat request failed" }));
    onEvent({ type: "error", message: err.detail || "Chat request failed" });
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    onEvent({ type: "error", message: "No response stream" });
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    let eventType = "";
    for (const line of lines) {
      if (line.startsWith("event: ")) {
        eventType = line.slice(7).trim();
      } else if (line.startsWith("data: ")) {
        try {
          const data = JSON.parse(line.slice(6));
          onEvent({ ...data, type: eventType || data.type });
        } catch {
          // skip
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Sources & Papers
// ---------------------------------------------------------------------------

export function getSources() {
  return api.get<{ sources: ChatSource[] }>("/ai/sources");
}

// ---------------------------------------------------------------------------
// History & Clear
// ---------------------------------------------------------------------------

export function getHistory() {
  return api.get<{ messages: Array<{ role: string; content: string; has_images?: boolean }> }>("/ai/history");
}

export function clearChat() {
  return api.del<{ success: boolean; message: string }>("/ai/chat");
}
