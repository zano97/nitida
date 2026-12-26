/** Workspaces: one saved analysis each. The id of a workspace is its session id. */
import { api } from "./client";
import type { SavedAnalysis } from "@/store/appStore";
import type { DataMode, MapStatusResponse } from "@/types/api";

/** A small picture: text with two hexadecimal digits for each value, 00 where nothing was measured. */
export interface WorkspacePreview {
  spectrum: string;
  /** Seen from above, row by row from the top. */
  map: { columns: number; cells: string } | null;
}

export interface Workspace {
  id: string;
  name: string;
  /** Otherwise the name is the one of the file. */
  named_by_user: boolean;
  file: string | null;
  data_mode: DataMode | null;
  num_spectra: number | null;
  /** Columns and rows of a map. */
  grid: [number, number] | null;
  has_background: boolean;
  has_crop: boolean;
  has_fit: boolean;
  has_map: boolean;
  has_multivariate: boolean;
  num_peaks: number;
  preview: WorkspacePreview | null;
  /** ISO 8601. `modified` changes with the data, the results, the peak table and the options, not
   *  when a workspace is only opened. */
  created: string;
  modified: string;
  /** Bytes on the disk. */
  size: number;
  /** In the engine's memory; otherwise it is only on the disk. */
  loaded: boolean;
  /** The map analysis that is running in it. */
  job: { status: string; progress: number } | null;
  /** Why it is not saved, or cannot be opened. */
  error: string | null;
}

export interface WorkspaceList {
  /** False on a shared server, which keeps nothing. */
  enabled: boolean;
  folder: string | null;
  /** Why nothing can be saved. */
  error: string | null;
  total_size: number;
  /** Newest first. Only workspaces with a file in them. */
  workspaces: Workspace[];
}

/** What this window adds to a workspace: the peak table, the options, the page that was open. */
export interface WorkspaceUi {
  app?: SavedAnalysis;
  page?: string;
  /** `saves` of the app store when this was sent. */
  saves?: number;
}

export const getWorkspaces = () => api.get<WorkspaceList>("/workspaces", undefined, { silent: true });
export const createWorkspace = () => api.post<{ id: string }>("/workspaces", {});
export const renameWorkspace = (id: string, name: string) => api.patch<Workspace>(`/workspaces/${id}`, { name });
export const duplicateWorkspace = (id: string) => api.post<{ id: string }>(`/workspaces/${id}/duplicate`);
export const deleteWorkspace = (id: string) => api.del(`/workspaces/${id}`);
/** How the last map analysis of a workspace went. */
export const getMapOutcome = (id: string) =>
  api.get<MapStatusResponse>("/map/status", undefined, { session: id, silent: true });
export const getWorkspaceUi = (id: string, silent = false) =>
  api.get<WorkspaceUi>(`/workspaces/${id}/ui`, undefined, { silent });
export const putWorkspaceUi = (id: string, ui: WorkspaceUi, silent = false) =>
  api.put(`/workspaces/${id}/ui`, ui, { silent });
