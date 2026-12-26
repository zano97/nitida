// @vitest-environment jsdom
/** Peaks and limits typed once must come back with one click, also from a file. */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { getCurrentSettings, applySettings, saveText, toast } = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return {
    getCurrentSettings: vi.fn(), applySettings: vi.fn(), saveText: vi.fn(async () => "saved"),
    toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }),
  };
});
vi.mock("sonner", () => ({ toast }));
vi.mock("@/lib/saveFile", () => ({ saveText }));
vi.mock("@/api/settings", () => ({
  getCurrentSettings, applySettings, getPresets: async () => ({ presets: { Graphene: { metadata: {} } } }),
}));

import { PresetsPanel } from "./PresetsPanel";
import { makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import { currentPreset, usePresetStore } from "@/store/presetStore";

// jsdom has no Blob.text()
Blob.prototype.text ??= function (this: Blob) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.readAsText(this);
  });
};

const rows = Array.from({ length: 12 }, (_, i) =>
  makePeak({ position: 300 + 20 * i, width: 5 + i, limits: { position: [295 + 20 * i, 305 + 20 * i], width: [2, 30] } }));
const table = () => useAppStore.getState().peaks.map(({ id: _id, ...row }) => row);

function open() {
  cleanup();
  render(<QueryClientProvider client={new QueryClient()}><PresetsPanel /></QueryClientProvider>);
}
const pickFile = (content: string, name: string) =>
  fireEvent.change(screen.getByLabelText("Settings file"), { target: { files: [new File([content], name)] } });

describe("the presets panel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    usePresetStore.setState({ presets: [], lastUsed: null });
    useAppStore.setState({ peaks: rows, useRigidConstraints: true });
    // The server adds the processing to the table and gives the same table back.
    getCurrentSettings.mockImplementation(async ({ fit, name }) => ({
      metadata: { name }, background_subtraction: { enabled: true, params: { method: "SNIP" } },
      spectrum_cropping: { enabled: true, params: [319.2, 502.6] }, fit,
    }));
    applySettings.mockImplementation(async (settings) => ({
      success: true, message: "Settings applied successfully!", settings, fit: settings.fit, notes: [],
    }));
  });

  it("saves twelve peaks with their limits, and gives them back in one click", async () => {
    open();
    const before = table();
    fireEvent.change(screen.getByLabelText("Name of the preset"), { target: { value: " MoS2 film " } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    const entry = (await screen.findByText("MoS2 film")).closest("li")!;
    expect(entry.textContent).toContain("12 peaks · rigid limits · SNIP background · 319–503 cm⁻¹");

    useAppStore.setState({ peaks: [], useRigidConstraints: false });
    fireEvent.click(within(entry).getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(table()).toEqual(before));
    expect(useAppStore.getState()).toMatchObject({
      useRigidConstraints: true, cropRange: [319.2, 502.6], appliedBackground: { params: { method: "SNIP" } },
    });
    expect(toast.success).toHaveBeenLastCalledWith("Settings applied successfully!", expect.objectContaining({
      description: "MoS2 film: 12 peaks in the table.",
    }));
  });

  it.each([[1, "1 of 12 peaks · rigid limits"], [12, "12 peaks · rigid limits"], [0, "0 of 12 peaks · SNIP"]])(
    "says how many of its peaks are fitted: %d", async (used, text) => {
      useAppStore.setState({ peaks: rows.map((row, i) => ({ ...row, enabled: i < used })) });
      expect((await currentPreset("film")).summary).toContain(text);
    });

  it("replaces a preset saved under the same name, and undoes a deletion", async () => {
    open();
    for (const label of ["Save", "Replace"]) {
      fireEvent.change(screen.getByLabelText("Name of the preset"), { target: { value: "film" } });
      fireEvent.click(await screen.findByRole("button", { name: label }));
      await waitFor(() => expect(screen.getByLabelText<HTMLInputElement>("Name of the preset").value).toBe(""));
    }
    expect(usePresetStore.getState().presets).toHaveLength(1);
    const saved = usePresetStore.getState().presets;
    fireEvent.click(screen.getByRole("button", { name: "Delete film" }));
    expect(usePresetStore.getState().presets).toEqual([]);
    toast.mock.calls[0][1].action.onClick();
    expect(usePresetStore.getState().presets).toEqual(saved);
  });

  it("writes a file that opens again on another computer", async () => {
    open();
    const before = table();
    fireEvent.click(screen.getByRole("button", { name: /save to a file/i }));
    await waitFor(() => expect(saveText).toHaveBeenCalled());
    const [content, fileName] = saveText.mock.calls[0] as unknown as [string, string];
    expect(fileName).toBe("nitida_preset.json");

    useAppStore.setState({ peaks: [] });
    pickFile(content, "from a colleague.json");
    await waitFor(() => expect(table()).toEqual(before));
    // Nobody gave it a name: it is called like the file.
    expect(toast.success).toHaveBeenLastCalledWith("Settings applied successfully!", expect.objectContaining({
      description: "from a colleague: 12 peaks in the table.",
    }));
  });

  it.each([["not JSON", "hello"], ["a list", "[1, 2]"], ["a number", "7"]])(
    "says which file cannot be read (%s) and changes nothing", async (_what, content) => {
      open();
      const before = table();
      pickFile(content, "notes.json");
      await waitFor(() => expect(toast.error).toHaveBeenCalledWith("notes.json is not a Nitida settings file."));
      expect(applySettings).not.toHaveBeenCalled();
      expect(table()).toEqual(before);
    });

  it("shows the notes about a file of an older version, and keeps the table it has no peaks for", async () => {
    const notes = ["This file was saved by an older version, which did not store the peaks."];
    applySettings.mockImplementationOnce(async (settings) => ({
      success: true, message: "Settings applied successfully!", settings, notes,
      fit: { method: "lmfit", peak_shape: "lorentzian", num_peaks: 8, use_rigid_constraints: false,
        detection: { prominence: 0.05, width: 0 }, peaks: [] },
    }));
    open();
    pickFile('{"metadata": {"name": "goodresiduals"}}', "old.json");
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(toast.success.mock.calls[0][1].description).toBe(`goodresiduals. ${notes[0]}`);
    expect(useAppStore.getState().peaks).toHaveLength(12);
    expect(useAppStore.getState().detectCount).toBe(8);
  });
});
