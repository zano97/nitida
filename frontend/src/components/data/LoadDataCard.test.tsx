// @vitest-environment jsdom
/** Choosing a file, or a settings file, and seeing what came of it. */
import { QueryClientProvider } from "@tanstack/react-query";
import { AxiosError, CanceledError } from "axios";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { api, applySettings, dropped, hydrateSettings, lastUsed, toast } = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return {
    api: { uploadFile: vi.fn(), loadFromPath: vi.fn() },
    applySettings: vi.fn(),
    dropped: { file: null as File | null },
    hydrateSettings: vi.fn(),
    lastUsed: { current: null as unknown },
    toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }),
  };
});
vi.mock("sonner", () => ({ toast }));
vi.mock("@/api/data", () => api);
vi.mock("@/api/settings", () => ({ applySettings }));
vi.mock("@/store/appStore", async (original) => ({
  ...(await original<object>()), useAppStore: (select: any) => select({ hydrateSettings }),
}));
vi.mock("@/store/presetStore", async (original) => ({
  ...(await original<object>()), usePresetStore: { getState: () => ({ lastUsed: lastUsed.current }) },
}));
// Which workspace gets the file is tested in lib/workspaces.test.ts.
vi.mock("@/lib/workspaces", () => ({ loadIntoWorkspace: (load: (session?: string) => unknown) => load("own") }));
// The file picker cannot be driven from jsdom; this stand-in hands over a file the way a drop does.
vi.mock("./Dropzone", () => ({
  Dropzone: ({ onFileAccepted }: any) => (
    <button type="button" onClick={() => onFileAccepted(dropped.file)}>drop</button>
  ),
  problemOf: (name: string, accept: string[]) => (accept.some((e) => name.endsWith(e)) ? null : `No ${name}`),
}));

import { queryClient } from "@/lib/queryClient";
import { useWorkspaceStore } from "@/store/workspaceStore";
import { LoadDataCard } from "./LoadDataCard";

const onDone = vi.fn();
const loaded = { success: true, message: "", num_points: 9, num_spectra: 3, data_format: "Standard" };

/** jsdom has files, but not their text(). */
const fileOf = (content: string, name: string) =>
  Object.assign(new File([content], name), { text: async () => content });

const show = (onCancel?: () => void) => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter><LoadDataCard onDone={onDone} onCancel={onCancel} /></MemoryRouter>
  </QueryClientProvider>,
);

/** A file is loaded as soon as it is chosen. `onCancel`: another one is loaded already. */
function dropFile(file: File, onCancel?: () => void) {
  dropped.file = file;
  show(onCancel);
  fireEvent.click(screen.getByText("drop"));
}

beforeEach(() => {
  cleanup();
  vi.clearAllMocks();
  lastUsed.current = null;
});

describe("loading a file", () => {
  it("sends it to the workspace it was given and says what was found", async () => {
    api.uploadFile.mockResolvedValue(loaded);
    dropFile(fileOf("1 2", "film.txt"));
    await waitFor(() => expect(onDone).toHaveBeenCalled());
    expect(api.uploadFile).toHaveBeenCalledWith(dropped.file, expect.objectContaining({ session: "own", data_format: "Auto" }));
    expect(toast.success).toHaveBeenCalledWith("Loaded 3 spectra", expect.anything());
  });

  it("names the format of an instrument's file", async () => {
    api.uploadFile.mockResolvedValue({ ...loaded, data_format: "Renishaw WDF" });
    dropFile(fileOf("WDF1", "film.wdf"));
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Loaded 3 spectra · Renishaw WDF", expect.anything()));
  });

  it("shows once, next to the file, why it could not be read, and tries again", async () => {
    api.uploadFile.mockRejectedValueOnce(
      new AxiosError("Request failed", "", undefined, undefined, { status: 400, data: { detail: "No numbers found." } } as any),
    );
    dropFile(fileOf("junk", "junk.txt"));
    expect((await screen.findByRole("alert")).textContent).toBe("No numbers found.");
    expect(toast.error).not.toHaveBeenCalled();
    expect(onDone).not.toHaveBeenCalled();
    api.uploadFile.mockResolvedValue(loaded);
    fireEvent.click(screen.getByRole("button", { name: /try again/i }));
    await waitFor(() => expect(onDone).toHaveBeenCalled());
  });

  it("says it with the name of the file to whoever has gone to another page", async () => {
    let refuse: (e: Error) => void;
    const slow = () => api.uploadFile.mockImplementationOnce(() => new Promise((_, reject) => { refuse = reject; }));
    const leave = async (name: string, error: Error) => {
      slow();
      dropFile(fileOf("junk", name));
      await waitFor(() => expect(api.uploadFile).toHaveBeenCalled());
      cleanup();
      refuse(error);
      await new Promise((later) => setTimeout(later));
    };
    await leave("junk.txt", new AxiosError("Request failed", "", undefined, undefined, { status: 400, data: { detail: "No numbers found." } } as any));
    expect(toast.error.mock.calls).toEqual([
      ["“junk.txt” could not be loaded", expect.objectContaining({ description: "No numbers found." })],
    ]);
    await leave("film.txt", new CanceledError());
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it("goes back to the chosen file when it is cancelled", async () => {
    api.uploadFile.mockImplementation((_: File, { signal }: { signal: AbortSignal }) =>
      new Promise((_, reject) => signal.addEventListener("abort", () => reject(new CanceledError()))));
    dropFile(fileOf("1 2", "film.txt"));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    const again = await screen.findByRole("button", { name: /load file/i });
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("film.txt")).toBeTruthy();
    api.uploadFile.mockResolvedValue(loaded);
    fireEvent.click(again);
    await waitFor(() => expect(onDone).toHaveBeenCalled());
  });

  it("waits for the number of columns when a map is asked for with a wrong one", async () => {
    api.uploadFile.mockResolvedValue(loaded);
    show();
    fireEvent.click(screen.getByText("Advanced options"));
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
    Object.assign(HTMLElement.prototype, { scrollIntoView: () => undefined, hasPointerCapture: () => false });
    fireEvent.keyDown(screen.getByLabelText("Layout of the spectra"), { key: "Enter" });
    fireEvent.click(await screen.findByRole("option", { name: "Map" }));
    const columns = await screen.findByLabelText("Map width (columns)");
    fireEvent.change(columns, { target: { value: "0" } });
    dropped.file = fileOf("1 2", "film.txt");
    fireEvent.click(screen.getByText("drop"));
    const button = await screen.findByRole("button", { name: /load file/i });
    expect(button).toHaveProperty("disabled", true);
    fireEvent.change(columns, { target: { value: "12" } });
    fireEvent.click(button);
    await waitFor(() => expect(onDone).toHaveBeenCalled());
    expect(api.uploadFile).toHaveBeenCalledTimes(1);
    expect(api.uploadFile.mock.calls[0][1]).toMatchObject({ frame_layout: "map", frame_map_width: 12 });
  });

  it("takes the file that was dropped on the start page, once", async () => {
    api.uploadFile.mockResolvedValue(loaded);
    const file = fileOf("1 2", "film.txt");
    useWorkspaceStore.setState({ dropped: file });
    show();
    await waitFor(() => expect(onDone).toHaveBeenCalled());
    expect(api.uploadFile.mock.calls[0][0]).toBe(file);
    expect(useWorkspaceStore.getState().dropped).toBeNull();
    cleanup();
    useWorkspaceStore.setState({ dropped: fileOf("%PDF", "paper.pdf") });
    show();
    expect(toast.error).toHaveBeenCalledWith("No paper.pdf");
    expect(api.uploadFile).toHaveBeenCalledTimes(1);
  });

  it("reads a file where it is when its path is typed", async () => {
    api.loadFromPath.mockResolvedValue(loaded);
    dropFile(fileOf("1 2", "film.txt"));
    fireEvent.click(await screen.findByText("Type the path of the file instead"));
    const field = screen.getByLabelText(/path of the file/i);
    expect(document.activeElement).toBe(field);        // who clicks there wants to write or to paste
    fireEvent.keyDown(field, { key: "Enter" });     // nothing typed yet
    fireEvent.change(field, { target: { value: " /data/film.txt " } });
    fireEvent.keyDown(field, { key: "Enter" });
    await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));
    expect(api.loadFromPath).toHaveBeenCalledWith(expect.objectContaining({ file_path: "/data/film.txt" }), "own");
  });
});

describe("settings", () => {
  const settings = { version: "2.0", metadata: { name: "MoS2 film" } };

  it("are applied when a settings file is dropped, before any data", async () => {
    applySettings.mockResolvedValue({ message: "Preset ready", settings, fit: { peaks: [{}, {}] }, notes: [] });
    dropFile(fileOf(JSON.stringify(settings), "preset.json"));
    await waitFor(() => expect(applySettings).toHaveBeenCalledWith(settings));
    await waitFor(() => expect(hydrateSettings).toHaveBeenCalledWith(settings, { peaks: [{}, {}] }));
    expect(toast.success).toHaveBeenCalledWith("Preset ready", expect.objectContaining({
      description: "MoS2 film: 2 peaks in the table.",
    }));
    expect(api.uploadFile).not.toHaveBeenCalled();
    expect(screen.getByText("drop")).toBeTruthy();      // still waiting for the data
  });

  it("of any other kind of file are refused with a reason", async () => {
    dropFile(fileOf("[1, 2]", "numbers.json"));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("numbers.json is not a Nitida settings file."));
    expect(applySettings).not.toHaveBeenCalled();
  });

  it("dropped while another file is loaded are for the next one: that one is left alone", async () => {
    applySettings.mockResolvedValue({ message: "Settings applied successfully!", settings, fit: { peaks: [{}] }, notes: [] });
    lastUsed.current = { name: "Last used settings", summary: "5 peaks", settings: { metadata: {} } };
    const back = vi.fn();
    dropFile(fileOf(JSON.stringify(settings), "preset.json"), back);
    expect((await screen.findByText(/^The settings/)).textContent).toBe("The settings “MoS2 film” will be used for the file you load now.");
    expect(applySettings).not.toHaveBeenCalled();
    let read!: (response: typeof loaded) => void;
    api.uploadFile.mockReturnValueOnce(new Promise((resolve) => { read = resolve; }));
    dropped.file = fileOf("1 2", "film.txt");
    fireEvent.click(screen.getByText("drop"));
    await waitFor(() => expect(api.uploadFile).toHaveBeenCalled());
    expect(applySettings).not.toHaveBeenCalled();
    cleanup();                                          // the pages are made again for the new workspace
    read(loaded);
    await waitFor(() => expect(applySettings).toHaveBeenCalledWith(settings));
    expect(toast.success.mock.calls[0]).toEqual(["Loaded 3 spectra", { id: "loaded" }]);        // not also "Repeat it"
    await waitFor(() => expect(toast.success.mock.calls[1][1].description).toBe("MoS2 film: 1 peak in the table."));
  });

  it("that no file was loaded for are not lost without a word", async () => {
    applySettings.mockResolvedValue({ message: "", settings, fit: { peaks: [] }, notes: [] });
    const back = vi.fn();
    dropFile(fileOf(JSON.stringify(settings), "preset.json"), back);
    fireEvent.click(await screen.findByText("Leave them out"));
    expect(screen.queryByText(/^The settings/)).toBeNull();
    fireEvent.click(screen.getByText("Back to the loaded file"));
    expect(toast).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("drop"));
    await screen.findByText(/^The settings/);
    fireEvent.click(screen.getByText("Back to the loaded file"));
    expect(back).toHaveBeenCalledTimes(2);
    expect(applySettings).not.toHaveBeenCalled();
    const [message, { action }] = toast.mock.calls[0];
    expect([message, action.label]).toEqual(["The settings “MoS2 film” were not used", "Use them on this file"]);
    action.onClick();
    await waitFor(() => expect(applySettings).toHaveBeenCalledWith(settings));
  });

  it.each([
    [{ background_subtraction: { enabled: true, params: { method: "SNIP" } }, spectrum_cropping: { enabled: true, params: [319.2, 502.6] } },
      "Prepared as in the settings you opened: SNIP background, 319–503 cm⁻¹."],
    [{ background_subtraction: { enabled: false, params: { method: "polynomial" } }, spectrum_cropping: { enabled: false, params: {} } }, undefined],
  ])("that waited for this file are shown, and only what they switch on is named", async (sections, description) => {
    lastUsed.current = { name: "Last used settings", summary: "5 peaks", settings };
    const waited = { ...settings, ...sections };
    api.uploadFile.mockResolvedValueOnce({ ...loaded, applied_settings: waited });
    dropFile(fileOf("1 2", "film.txt"));
    await waitFor(() => expect(hydrateSettings).toHaveBeenCalledWith(waited));
    expect(toast.success.mock.calls[0][1]).toEqual({ id: "loaded", ...(description ? { description } : {}) });
  });

  it("of the last analysis can be used again", async () => {
    lastUsed.current = { name: "Last used settings", summary: "5 peaks", settings };

    api.uploadFile.mockResolvedValueOnce(loaded);
    applySettings.mockResolvedValue({ message: "", settings, fit: { peaks: [] }, notes: [] });
    dropFile(fileOf("1 2", "film.txt"));
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    cleanup();                                          // the page may be gone when the user clicks
    toast.success.mock.calls[0][1].action.onClick();
    await waitFor(() => expect(applySettings).toHaveBeenCalledWith(settings));
  });
});
