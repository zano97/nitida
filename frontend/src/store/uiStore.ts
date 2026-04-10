import { create } from "zustand";

interface UiState {
  sidebarCollapsed: boolean;
  mapActiveTab: string;
  loadingOverlayVisible: boolean;
  loadingOverlayText: string;
  // Map job tracking (persists across page navigations)
  mapJobId: string | null;
  mapProgress: number;
  mapRunning: boolean;
  toggleSidebar: () => void;
  setSidebarCollapsed: (b: boolean) => void;
  setMapActiveTab: (t: string) => void;
  setLoadingOverlay: (visible: boolean, text?: string) => void;
  setMapJob: (jobId: string | null, running?: boolean, progress?: number) => void;
  setMapProgress: (progress: number) => void;
}

export const useUiStore = create<UiState>()((set) => ({
  sidebarCollapsed: false,
  mapActiveTab: "heatmap",
  loadingOverlayVisible: false,
  loadingOverlayText: "",
  mapJobId: null,
  mapProgress: 0,
  mapRunning: false,
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSidebarCollapsed: (b) => set({ sidebarCollapsed: b }),
  setMapActiveTab: (t) => set({ mapActiveTab: t }),
  setLoadingOverlay: (loadingOverlayVisible, loadingOverlayText = "") =>
    set({ loadingOverlayVisible, loadingOverlayText }),
  setMapJob: (mapJobId, running = false, progress = 0) =>
    set({ mapJobId, mapRunning: running, mapProgress: progress }),
  setMapProgress: (mapProgress) => set({ mapProgress }),
}));
