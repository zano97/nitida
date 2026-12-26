// @vitest-environment jsdom
/** The page of a file that is loaded: another one can be dropped on it, or settings for this one. */
import { QueryClientProvider } from "@tanstack/react-query";
import { act, createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";

const { applySettings } = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  return { applySettings: vi.fn() };
});
vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));
vi.mock("@/api/data", () => ({ getDataInfo: async () => ({ loaded: true, file: "film.csv", data_mode: "single", num_spectra: 1, shift_range: [-0.4, 3200.2] }) }));
vi.mock("@/api/visualization", () => ({ getSpectrumPlot: async () => ({ data: [], layout: {} }) }));
vi.mock("@/api/settings", () => ({ applySettings }));
vi.mock("@/lib/workspaces", () => ({ listQuery: { queryKey: ["workspaces"], queryFn: async () => ({ workspaces: [] }) } }));
vi.mock("@/components/charts/PlotlyChart", () => ({ PlotlyChart: () => null }));
vi.mock("@/components/data/LoadDataCard", async () => {
  const { useWorkspaceStore } = await import("@/store/workspaceStore");
  return { LoadDataCard: () => <p>loads {useWorkspaceStore.getState().dropped?.name}</p> };
});

import { queryClient } from "@/lib/queryClient";
import { DataPage } from "./DataPage";

const drop = async (file: File) => {
  const page = (await screen.findByText("film.csv")).closest("[role=presentation]")!;
  const event = createEvent.drop(page);
  Object.assign(event, { dataTransfer: { files: [file], types: ["Files"] } });
  await act(async () => void fireEvent(page, event));
};

it("takes a settings file for the file that is loaded, and loads any other", async () => {
  applySettings.mockResolvedValue({ message: "", notes: [], fit: { peaks: [] }, settings: { metadata: {} } });
  render(<QueryClientProvider client={queryClient}><MemoryRouter><DataPage /></MemoryRouter></QueryClientProvider>);
  const settings = { metadata: { name: "MoS2 film" } };
  await drop(Object.assign(new File([""], "preset.JSON"), { text: async () => JSON.stringify(settings) }));
  await waitFor(() => expect(applySettings).toHaveBeenCalledWith(settings));
  expect(screen.getByText("film.csv")).toBeTruthy();
  expect(screen.getByText("0 – 3200")).toBeTruthy();        // it starts a little below 0

  await drop(new File(["1 2"], "second.txt"));
  expect(await screen.findByText("loads second.txt")).toBeTruthy();
});
