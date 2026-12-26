import { create } from "zustand";

interface UiState {
  /** The start page, with all workspaces, is over the pages of the one on screen. */
  start: boolean;
  sidebarCollapsed: boolean;
  mapActiveTab: string;
  loadingOverlayVisible: boolean;
  loadingOverlayText: string;
  toggleSidebar: () => void;
  setSidebarCollapsed: (b: boolean) => void;
  setMapActiveTab: (t: string) => void;
  setLoadingOverlay: (visible: boolean, text?: string) => void;
}

export const useUiStore = create<UiState>()((set) => ({
  start: false,
  sidebarCollapsed: false,
  mapActiveTab: "heatmap",
  loadingOverlayVisible: false,
  loadingOverlayText: "",
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSidebarCollapsed: (b) => set({ sidebarCollapsed: b }),
  setMapActiveTab: (t) => set({ mapActiveTab: t }),
  setLoadingOverlay: (loadingOverlayVisible, loadingOverlayText = "") =>
    set({ loadingOverlayVisible, loadingOverlayText }),
}));
