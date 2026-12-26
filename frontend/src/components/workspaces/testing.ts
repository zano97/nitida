/** What the server tells about the workspaces, for the tests. */
import type { Workspace, WorkspaceList } from "@/api/workspaces";

export const workspace = (id: string, more: Partial<Workspace> = {}): Workspace => ({
  id, name: `Film ${id}`, named_by_user: false, file: `Film ${id}.csv`, data_mode: "map", num_spectra: 441,
  grid: [21, 21], has_background: true, has_crop: true, has_fit: true, has_map: false,
  has_multivariate: false, num_peaks: 5,
  preview: null, created: "2026-12-24T10:00:00Z", modified: "2026-12-24T10:00:00Z", size: 2_000_000, loaded: true,
  job: null, error: null, ...more,
});

export const answer = (workspaces: Workspace[], more: Partial<WorkspaceList> = {}): WorkspaceList => ({
  enabled: true, folder: "/data/workspaces", error: null, total_size: 4_000_000, workspaces, ...more,
});
