import { api } from "./client";
import type {
  AIKeysRequest,
  AIKeysStatusResponse,
  AISearchRequest,
  AIResultResponse,
} from "@/types/api";

export function saveAIKeys(body: AIKeysRequest) {
  return api.post<{ success: boolean; message: string }>("/ai/keys", body);
}

export function getKeysStatus() {
  return api.get<AIKeysStatusResponse>("/ai/keys-status");
}

export function startLiteratureSearch(body: AISearchRequest) {
  return api.post<{ job_id: string; message: string }>("/ai/search", body);
}

export function getAIStatus(job_id: string) {
  return api.get<{ status: string; progress: number; message?: string }>(`/ai/status/${job_id}`);
}

export function getAIResults() {
  return api.get<AIResultResponse>("/ai/results");
}

export function clearAIResults() {
  return api.del<{ success: boolean; message: string }>("/ai/results");
}
