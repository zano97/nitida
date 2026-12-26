// @vitest-environment jsdom
/** The start page: every saved analysis as a cube. */
import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, createEvent, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

const { actions, fill, list } = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  const names = ["newWorkspace", "openWorkspace", "renameWorkspace", "deleteWorkspace", "duplicateWorkspace"];
  return {
    list: vi.fn(),
    fill: vi.fn(),
    actions: Object.fromEntries(names.map((name) => [name, vi.fn(async () => undefined)])),
  };
});
vi.mock("@/lib/workspaces", () => ({ ...actions, listQuery: { queryKey: ["workspaces"], queryFn: () => list() } }));

import { answer, workspace } from "@/components/workspaces/testing";
import { queryClient } from "@/lib/queryClient";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { useWorkspaceStore } from "@/store/workspaceStore";
import { StartPage } from "./StartPage";

const show = () =>
  render(<QueryClientProvider client={queryClient}><MemoryRouter><StartPage /></MemoryRouter></QueryClientProvider>);
const cube = async (name: string) =>
  within((await screen.findByLabelText(`Open ${name}`)).closest("li") as HTMLElement);
const choose = async (name: string, item: RegExp) => {
  fireEvent.keyDown((await cube(name)).getByLabelText(/^Rename, copy or delete/), { key: "Enter" });
  fireEvent.click(await screen.findByRole("menuitem", { name: item }));
};

beforeEach(() => {
  cleanup();
  queryClient.clear();
  vi.clearAllMocks();
  HTMLCanvasElement.prototype.getContext = vi.fn(function (this: HTMLCanvasElement) {
    return { fillRect: (...at: number[]) => fill([this.width, this.height], at) };
  }) as any;
  HTMLCanvasElement.prototype.toDataURL = () => "data:image/png;base64,map";
  useAppStore.setState({ workspaceId: "a" });
  useUiStore.setState({ start: true });
  useWorkspaceStore.setState({ tabs: ["a"], created: [], opening: null, loading: false });
  list.mockResolvedValue(answer([workspace("a"), workspace("b")]));
});

describe("the cubes", () => {
  it("say what is in them and how far the analysis is", async () => {
    list.mockResolvedValue(answer([
      workspace("a", { has_map: true, has_multivariate: true }),
      workspace("b", { name: "Before the annealing", named_by_user: true, num_peaks: 1 }),
      workspace("c", { data_mode: "collection", grid: null, num_spectra: 12, has_fit: false }),
      workspace("d", { data_mode: "single", grid: null, num_spectra: 1, has_fit: false, has_background: false, has_crop: false }),
      workspace("e", { job: { status: "running", progress: 0.42 } }),
    ]));
    show();
    const texts = async (name: string) =>
      Array.from((await screen.findByLabelText(`Open ${name}`)).closest("li")!.querySelectorAll("p"), (p) => p.textContent).slice(0, -1);
    expect(await texts("Film a")).toEqual(["Film a", "21 × 21 map · 5 peaks mapped", "multivariate results"]);
    expect(await texts("Before the annealing")).toEqual(["Before the annealing", "Film b.csv", "21 × 21 map · 1 peak fitted"]);
    expect(await texts("Film c")).toEqual(["Film c", "12 spectra · background, crop"]);
    expect(await texts("Film d")).toEqual(["Film d", "1 spectrum"]);
    expect(await texts("Film e")).toEqual(["Film e", "21 × 21 map · fitting, 42%"]);
    // Which ones have a tab.
    expect(["Film a", "Film c"].map((name) => screen.getByLabelText(`Open ${name}`).getAttribute("aria-current")))
      .toEqual(["true", null]);
  });

  it("show the map from above and the spectrum, and a gap as a gap", async () => {
    const preview = { spectrum: "01ff80", map: { columns: 3, cells: "01ff00" + "8001ff" } };
    list.mockResolvedValue(answer([workspace("a", { preview })]));
    show();
    await screen.findByLabelText("Open Film a");
    expect(fill.mock.calls.map(([size, at]) => [...size, ...at])).toEqual([
      [24, 16, 0, 0, 8, 8], [24, 16, 8, 0, 8, 8], [24, 16, 0, 8, 8, 8], [24, 16, 8, 8, 8, 8], [24, 16, 16, 8, 8, 8],
    ]);
    const line = document.querySelector(".cube-line")!.getAttribute("d")!;
    const heights = line.slice(1).split("L").map((point) => Number(point.split(" ")[1]));
    expect(heights[1]).toBeLessThan(heights[2]);        // downwards on the screen
    expect(heights[2]).toBeLessThan(heights[0]);
  });

  it("open what they show, and nothing while something is on its way or cannot be read", async () => {
    list.mockResolvedValue(answer([workspace("a"), workspace("b"), workspace("d", { loaded: false, error: "The file is damaged." })]));
    show();
    fireEvent.click(await screen.findByLabelText("Open Film b"));
    expect(actions.openWorkspace).toHaveBeenCalledWith("b", expect.anything());
    expect(screen.getByLabelText("Open Film d")).toHaveProperty("disabled", true);
    expect(screen.getByText("The file is damaged.")).toBeTruthy();
    cleanup();
    useWorkspaceStore.setState({ opening: "b" });
    show();
    expect(await screen.findByLabelText("Open Film a")).toHaveProperty("disabled", true);
    expect(screen.getByLabelText("New analysis")).toHaveProperty("disabled", true);
  });

  it("are renamed in place, copied, and deleted only after a second click", async () => {
    show();
    await choose("Film b", /Rename/);
    const field = await screen.findByLabelText("Name of the workspace");
    fireEvent.change(field, { target: { value: "WS₂" } });
    fireEvent.blur(field);
    expect(actions.renameWorkspace).toHaveBeenCalledWith("b", "WS₂");
    await choose("Film b", /copy/);
    expect(actions.duplicateWorkspace).toHaveBeenCalledWith("b");
    await choose("Film b", /Delete/);
    fireEvent.click(await screen.findByText("Keep it"));
    await choose("Film b", /Delete/);
    expect(actions.deleteWorkspace).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByText("Delete"));
    expect(actions.deleteWorkspace).toHaveBeenCalledWith("b", expect.anything());
  });

  it("can be searched when they are many", async () => {
    show();
    await screen.findByLabelText("Open Film a");
    expect(screen.queryByLabelText("Find a workspace")).toBeNull();
    cleanup();
    queryClient.clear();
    list.mockResolvedValue(answer(Array.from({ length: 12 }, (_, i) => workspace(`${i}`, { name: `Film ${i}`, file: null }))));
    show();
    const field = await screen.findByLabelText("Find a workspace");
    fireEvent.change(field, { target: { value: " FILM 11 " } });
    expect(screen.getAllByLabelText(/^Open /)).toHaveLength(1);
    fireEvent.change(field, { target: { value: "graphene" } });
    expect(screen.getByText("Nothing with this name.")).toBeTruthy();
    // With the ninth one gone there is no field any more, nor what was typed in it.
    const few = answer(Array.from({ length: 8 }, (_, i) => workspace(`${i}`, { name: `Film ${i}`, file: null })));
    act(() => void queryClient.setQueryData(["workspaces"], few));
    await waitFor(() => expect(screen.getAllByLabelText(/^Open /)).toHaveLength(8));
    expect(screen.queryByLabelText("Find a workspace")).toBeNull();
  });

  it("say that they are being deleted, which can take a while, and take no second click", async () => {
    let saved = () => {};
    actions.deleteWorkspace.mockImplementationOnce(() => new Promise<undefined>((done) => { saved = () => done(undefined); }));
    show();
    await choose("Film b", /Delete/);
    fireEvent.click(await screen.findByText("Delete"));
    expect(screen.getByText("Deleting…")).toHaveProperty("disabled", true);
    fireEvent.click(screen.getByText("Deleting…"));
    expect(actions.deleteWorkspace).toHaveBeenCalledTimes(1);
    saved();                        // it could not be deleted: it is still there
    expect(await screen.findByText("Delete")).toHaveProperty("disabled", false);
  });
});

describe("a new analysis", () => {
  it("starts from its cube, or from a file dropped anywhere", async () => {
    show();
    fireEvent.click(await screen.findByLabelText("New analysis"));
    expect(actions.newWorkspace).toHaveBeenLastCalledWith(expect.anything());
    const file = new File(["1 2"], "film.txt");
    const page = screen.getByRole("main");
    const drop = createEvent.drop(page);
    Object.assign(drop, { dataTransfer: { files: [file], types: ["Files"] } });
    fireEvent(page, drop);
    await waitFor(() => expect(actions.newWorkspace).toHaveBeenLastCalledWith(expect.anything(), file));
  });
});

describe("without anything to show", () => {
  it.each([["nothing is saved", {}], ["the server is shared", { enabled: false }]])("goes by itself when %s", async (_, more) => {
    list.mockResolvedValue(answer([], more));
    show();
    await waitFor(() => expect(useUiStore.getState().start).toBe(false));
  });

  it("waits for an engine that does not answer yet", async () => {
    list.mockReturnValue(new Promise(() => undefined));
    show();
    expect(screen.queryByLabelText("New analysis")).toBeNull();
    expect(useUiStore.getState().start).toBe(true);
  });
});
