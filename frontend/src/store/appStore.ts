import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  BackgroundParams,
  DataFormat,
  FitMethod,
  FontSizes,
  PeakInfo,
  PeakShape,
} from "@/types/api";
import { DEFAULT_BG_PARAMS, DEFAULT_FONTS } from "@/types/api";

export interface ManualPeak {
  amplitude: number;
  position: number;
  width: number;
}

export interface RigidConstraints {
  amplitude: [number, number];
  position: [number, number];
  width: [number, number];
}

export type PeakSelectionMode = "auto" | "manual" | "literature";

interface AppState {
  // Data
  dataFormat: DataFormat;
  materialName: string;
  sampleCoords: [number, number] | null;

  // Background
  backgroundParams: BackgroundParams;
  excludedRegions: [number, number][];
  backgroundApplied: boolean;
  cosmicRayRemoval: boolean;

  // Crop
  cropRange: [number | null, number | null];

  // Fitting
  fitMethod: FitMethod;
  peakShape: PeakShape;
  numPeaks: number;
  peakSelectionMode: PeakSelectionMode;
  peakSensitivity: number;
  minPeakWidth: number;
  manualPeaks: ManualPeak[];
  selectedPeaks: PeakInfo[];
  literaturePeaks: PeakInfo[];
  useRigidConstraints: boolean;
  rigidConstraints: Record<number, RigidConstraints>;
  globalBaseline: number;

  // Publication figure
  publicationLabels: { title: string; xLabel: string; yLabel: string };
  publicationFonts: FontSizes;
  publicationColors: { data: string; fit: string };

  // Heatmap
  heatmapParameter: string | null;
  heatmapColorscale: string;
  heatmapLabels: { title: string; xLabel: string; yLabel: string; colorbarLabel: string };
  heatmapFonts: FontSizes;
  heatmapInterpolation: "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)";
  heatmapMin: number | null;
  heatmapMax: number | null;
  heatmapShowGrid: boolean;
  heatmapShowValues: boolean;
  heatmapHighRes: boolean;
  heatmapFreeZoom: boolean;

  // 3D Surface
  surfaceParameter: string | null;
  surfaceColorscale: string;
  surfaceCameraPreset: string;
  surfaceEye: { x: number; y: number; z: number };
  surfaceShowContours: boolean;
  surfaceOpacity: number;
  surfaceDownsample: boolean;
  surfaceMaxPoints: number;
  surfaceLabels: { title: string; xLabel: string; yLabel: string; zLabel: string };
  surfaceFonts: FontSizes;
  surfaceCmin: number | null;
  surfaceCmax: number | null;

  // Publication legend & peak assignments
  publicationLegends: { data: string; fit: string; background: string; peaks: string[] };
  peakAssignments: string[];

  // Actions
  setDataFormat: (f: DataFormat) => void;
  setMaterialName: (s: string) => void;
  setSampleCoords: (c: [number, number] | null) => void;
  setBackgroundParams: (p: Partial<BackgroundParams>) => void;
  setExcludedRegions: (r: [number, number][]) => void;
  addExcludedRegion: (r: [number, number]) => void;
  removeExcludedRegion: (index: number) => void;
  clearExcludedRegions: () => void;
  setBackgroundApplied: (b: boolean) => void;
  setCosmicRayRemoval: (b: boolean) => void;
  setCropRange: (r: [number | null, number | null]) => void;
  setFitMethod: (m: FitMethod) => void;
  setPeakShape: (s: PeakShape) => void;
  setNumPeaks: (n: number) => void;
  setPeakSelectionMode: (m: PeakSelectionMode) => void;
  setPeakSensitivity: (n: number) => void;
  setMinPeakWidth: (n: number) => void;
  setManualPeaks: (p: ManualPeak[]) => void;
  setSelectedPeaks: (p: PeakInfo[]) => void;
  setLiteraturePeaks: (p: PeakInfo[]) => void;
  setUseRigidConstraints: (b: boolean) => void;
  setRigidConstraints: (r: Record<number, RigidConstraints>) => void;
  setGlobalBaseline: (n: number) => void;
  setPublicationLabels: (l: Partial<AppState["publicationLabels"]>) => void;
  setPublicationFonts: (f: Partial<FontSizes>) => void;
  setPublicationColors: (c: Partial<AppState["publicationColors"]>) => void;
  setHeatmapParameter: (p: string | null) => void;
  setHeatmapColorscale: (c: string) => void;
  setHeatmapLabels: (l: Partial<AppState["heatmapLabels"]>) => void;
  setHeatmapFonts: (f: Partial<FontSizes>) => void;
  setHeatmapInterpolation: (i: AppState["heatmapInterpolation"]) => void;
  setHeatmapRange: (min: number | null, max: number | null) => void;
  setHeatmapAdvanced: (opts: Partial<{
    showGrid: boolean;
    showValues: boolean;
    highRes: boolean;
    freeZoom: boolean;
  }>) => void;
  setSurfaceParameter: (p: string | null) => void;
  setSurfaceColorscale: (c: string) => void;
  setSurfaceCameraPreset: (p: string) => void;
  setSurfaceEye: (e: { x: number; y: number; z: number }) => void;
  setSurfaceShowContours: (b: boolean) => void;
  setSurfaceOpacity: (n: number) => void;
  setSurfaceDownsample: (b: boolean) => void;
  setSurfaceMaxPoints: (n: number) => void;
  setSurfaceLabels: (l: Partial<AppState["surfaceLabels"]>) => void;
  setSurfaceFonts: (f: Partial<FontSizes>) => void;
  setSurfaceRange: (cmin: number | null, cmax: number | null) => void;
  setPublicationLegends: (l: Partial<AppState["publicationLegends"]>) => void;
  setPeakAssignment: (index: number, name: string) => void;
  setPeakAssignments: (names: string[]) => void;
  resetPipeline: () => void;
}

type AppStateData = Omit<AppState,
  | "setDataFormat" | "setMaterialName" | "setSampleCoords" | "setBackgroundParams"
  | "setExcludedRegions" | "addExcludedRegion" | "removeExcludedRegion" | "clearExcludedRegions"
  | "setBackgroundApplied" | "setCosmicRayRemoval" | "setCropRange" | "setFitMethod" | "setPeakShape" | "setNumPeaks" | "setPeakSelectionMode"
  | "setPeakSensitivity" | "setMinPeakWidth" | "setManualPeaks" | "setSelectedPeaks"
  | "setLiteraturePeaks" | "setUseRigidConstraints" | "setRigidConstraints" | "setGlobalBaseline"
  | "setPublicationLabels" | "setPublicationFonts" | "setPublicationColors" | "setHeatmapParameter"
  | "setHeatmapColorscale" | "setHeatmapLabels" | "setHeatmapFonts" | "setHeatmapInterpolation"
  | "setHeatmapRange" | "setHeatmapAdvanced" | "setSurfaceParameter" | "setSurfaceColorscale"
  | "setSurfaceCameraPreset" | "setSurfaceEye" | "setSurfaceShowContours" | "setSurfaceOpacity"
  | "setSurfaceDownsample" | "setSurfaceMaxPoints" | "setSurfaceLabels" | "setSurfaceFonts"
  | "setSurfaceRange" | "setPublicationLegends" | "setPeakAssignment" | "setPeakAssignments"
  | "resetPipeline"
>;

const INITIAL: AppStateData = {
  dataFormat: "Standard",
  materialName: "",
  sampleCoords: null,
  backgroundParams: DEFAULT_BG_PARAMS,
  excludedRegions: [],
  backgroundApplied: false,
  cosmicRayRemoval: true,
  cropRange: [null, null],
  fitMethod: "lmfit",
  peakShape: "lorentzian",
  numPeaks: 2,
  peakSelectionMode: "auto",
  peakSensitivity: 0.05,
  minPeakWidth: 5,
  manualPeaks: [],
  selectedPeaks: [],
  literaturePeaks: [],
  useRigidConstraints: false,
  rigidConstraints: {},
  globalBaseline: 0,
  publicationLabels: { title: "", xLabel: "Raman shift (cm^-1)", yLabel: "Intensity (a.u.)" },
  publicationFonts: { ...DEFAULT_FONTS },
  publicationColors: { data: "#1f77b4", fit: "#d62728" },
  heatmapParameter: null,
  heatmapColorscale: "Viridis",
  heatmapLabels: { title: "", xLabel: "X Position (μm)", yLabel: "Y Position (μm)", colorbarLabel: "" },
  heatmapFonts: { ...DEFAULT_FONTS },
  heatmapInterpolation: "None",
  heatmapMin: null,
  heatmapMax: null,
  heatmapShowGrid: true,
  heatmapShowValues: true,
  heatmapHighRes: true,
  heatmapFreeZoom: false,
  surfaceParameter: null,
  surfaceColorscale: "Viridis",
  surfaceCameraPreset: "Publication (45°)",
  surfaceEye: { x: 1.5, y: 1.5, z: 1.2 },
  surfaceShowContours: false,
  surfaceOpacity: 1.0,
  surfaceDownsample: true,
  surfaceMaxPoints: 10000,
  surfaceLabels: { title: "", xLabel: "X Position (μm)", yLabel: "Y Position (μm)", zLabel: "" },
  surfaceFonts: { ...DEFAULT_FONTS },
  surfaceCmin: null,
  surfaceCmax: null,
  publicationLegends: {
    data: "Experimental Data",
    fit: "Total Fit",
    background: "Background",
    peaks: [],
  },
  peakAssignments: [],
};

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      ...INITIAL,
      setDataFormat: (dataFormat) => set({ dataFormat }),
      setMaterialName: (materialName) => set({ materialName }),
      setSampleCoords: (sampleCoords) => set({ sampleCoords }),
      setBackgroundParams: (p) =>
        set((s) => ({ backgroundParams: { ...s.backgroundParams, ...p } })),
      setExcludedRegions: (excludedRegions) => set({ excludedRegions }),
      addExcludedRegion: (r) =>
        set((s) => ({ excludedRegions: [...s.excludedRegions, r] })),
      removeExcludedRegion: (index) =>
        set((s) => ({ excludedRegions: s.excludedRegions.filter((_, i) => i !== index) })),
      clearExcludedRegions: () => set({ excludedRegions: [] }),
      setBackgroundApplied: (backgroundApplied) => set({ backgroundApplied }),
      setCosmicRayRemoval: (cosmicRayRemoval) => set({ cosmicRayRemoval }),
      setCropRange: (cropRange) => set({ cropRange }),
      setFitMethod: (fitMethod) => set({ fitMethod }),
      setPeakShape: (peakShape) => set({ peakShape }),
      setNumPeaks: (numPeaks) => set({ numPeaks }),
      setPeakSelectionMode: (peakSelectionMode) => set({ peakSelectionMode }),
      setPeakSensitivity: (peakSensitivity) => set({ peakSensitivity }),
      setMinPeakWidth: (minPeakWidth) => set({ minPeakWidth }),
      setManualPeaks: (manualPeaks) => set({ manualPeaks }),
      setSelectedPeaks: (selectedPeaks) => set({ selectedPeaks }),
      setLiteraturePeaks: (literaturePeaks) => set({ literaturePeaks }),
      setUseRigidConstraints: (useRigidConstraints) => set({ useRigidConstraints }),
      setRigidConstraints: (rigidConstraints) => set({ rigidConstraints }),
      setGlobalBaseline: (globalBaseline) => set({ globalBaseline }),
      setPublicationLabels: (l) =>
        set((s) => ({ publicationLabels: { ...s.publicationLabels, ...l } })),
      setPublicationFonts: (f) =>
        set((s) => ({ publicationFonts: { ...s.publicationFonts, ...f } })),
      setPublicationColors: (c) =>
        set((s) => ({ publicationColors: { ...s.publicationColors, ...c } })),
      setHeatmapParameter: (heatmapParameter) => set({ heatmapParameter }),
      setHeatmapColorscale: (heatmapColorscale) => set({ heatmapColorscale }),
      setHeatmapLabels: (l) =>
        set((s) => ({ heatmapLabels: { ...s.heatmapLabels, ...l } })),
      setHeatmapFonts: (f) => set((s) => ({ heatmapFonts: { ...s.heatmapFonts, ...f } })),
      setHeatmapInterpolation: (heatmapInterpolation) => set({ heatmapInterpolation }),
      setHeatmapRange: (heatmapMin, heatmapMax) => set({ heatmapMin, heatmapMax }),
      setHeatmapAdvanced: (opts) =>
        set((s) => ({
          heatmapShowGrid: opts.showGrid ?? s.heatmapShowGrid,
          heatmapShowValues: opts.showValues ?? s.heatmapShowValues,
          heatmapHighRes: opts.highRes ?? s.heatmapHighRes,
          heatmapFreeZoom: opts.freeZoom ?? s.heatmapFreeZoom,
        })),
      setSurfaceParameter: (surfaceParameter) => set({ surfaceParameter }),
      setSurfaceColorscale: (surfaceColorscale) => set({ surfaceColorscale }),
      setSurfaceCameraPreset: (surfaceCameraPreset) => set({ surfaceCameraPreset }),
      setSurfaceEye: (surfaceEye) => set({ surfaceEye }),
      setSurfaceShowContours: (surfaceShowContours) => set({ surfaceShowContours }),
      setSurfaceOpacity: (surfaceOpacity) => set({ surfaceOpacity }),
      setSurfaceDownsample: (surfaceDownsample) => set({ surfaceDownsample }),
      setSurfaceMaxPoints: (surfaceMaxPoints) => set({ surfaceMaxPoints }),
      setSurfaceLabels: (l) => set((s) => ({ surfaceLabels: { ...s.surfaceLabels, ...l } })),
      setSurfaceFonts: (f) => set((s) => ({ surfaceFonts: { ...s.surfaceFonts, ...f } })),
      setSurfaceRange: (surfaceCmin, surfaceCmax) => set({ surfaceCmin, surfaceCmax }),
      setPublicationLegends: (l) =>
        set((s) => ({ publicationLegends: { ...s.publicationLegends, ...l } })),
      setPeakAssignment: (index, name) =>
        set((s) => {
          const cp = [...s.peakAssignments];
          cp[index] = name;
          return { peakAssignments: cp };
        }),
      setPeakAssignments: (peakAssignments) => set({ peakAssignments }),
      resetPipeline: () =>
        set((s) => ({
          ...INITIAL,
          // keep user-configured presentation settings across reload
          publicationFonts: s.publicationFonts,
          heatmapFonts: s.heatmapFonts,
          surfaceFonts: s.surfaceFonts,
          publicationColors: s.publicationColors,
        })),
    }),
    {
      name: "ramanlab.appStore",
      version: 2,
      migrate: (persisted: any, version) => {
        // v1 → v2: introduce peakShape (default lorentzian). Older saved state won't
        // have it so we inject the default explicitly instead of relying on TS default.
        if (version < 2 && persisted && typeof persisted === "object") {
          if (persisted.peakShape === undefined) persisted.peakShape = "lorentzian";
          if (persisted.cosmicRayRemoval === undefined) persisted.cosmicRayRemoval = true;
        }
        return persisted;
      },
    },
  ),
);
