// @vitest-environment jsdom
import { QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { Link, MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Workspace } from "@/api/workspaces";

const { actions, list, outcome, saveSoon, toast } = vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  const names = ["closeTab", "newWorkspace", "openWorkspace", "renameWorkspace"];
  return {
    list: vi.fn(),
    outcome: vi.fn(),
    saveSoon: vi.fn(),
    toast: { success: vi.fn(), error: vi.fn() },
    actions: Object.fromEntries(names.map((name) => [name, vi.fn(async () => undefined)])),
  };
});
vi.mock("sonner", () => ({ toast }));
vi.mock("@/api/workspaces", () => ({ getMapOutcome: outcome }));
vi.mock("@/lib/workspaces", () => ({
  ...actions, saveSoon, keepSaved: () => () => undefined, listQuery: { queryKey: ["workspaces"], queryFn: () => list() },
}));

import { queryClient } from "@/lib/queryClient";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { useWorkspaceStore } from "@/store/workspaceStore";
import { answer, workspace } from "./testing";
import { WorkspaceTabs } from "./WorkspaceTabs";

const show = () =>
  render(<QueryClientProvider client={queryClient}><MemoryRouter><WorkspaceTabs /></MemoryRouter></QueryClientProvider>);

beforeEach(() => {
  cleanup();
  queryClient.clear();
  vi.clearAllMocks();
  useAppStore.setState({ workspaceId: "a" });
  useUiStore.setState({ start: false });
  useWorkspaceStore.setState({ tabs: ["a", "b", "old", "new"], created: ["new"], opening: null, loading: false });
  list.mockResolvedValue(answer([workspace("a"), workspace("b", { job: { status: "running", progress: 0.42 } }), workspace("c")]));
});

describe("the tabs of the open workspaces", () => {
  it("are those that were opened since the start of the program, not all that are saved", async () => {
    useWorkspaceStore.setState({ tabs: [], created: [] });
    useUiStore.setState({ start: true });
    show();
    const all = await screen.findByText("Workspaces");
    expect(screen.queryByRole("tab")).toBeNull();                       // "a" is behind the start page
    fireEvent.click(all);
    expect(useUiStore.getState().start).toBe(true);                     // there is nothing to go back to
    act(() => useUiStore.setState({ start: false }));
    expect(screen.getAllByRole("tab").map((t) => t.textContent)).toEqual(["Film a"]);
    act(() => useAppStore.setState({ workspaceId: "c" }));
    expect(screen.getAllByRole("tab").map((t) => t.textContent)).toEqual(["Film a", "Film c"]);
    // A reload of the page keeps them; the next start of the program begins without.
    expect(JSON.parse(sessionStorage.getItem("nitida.workspaces")!).state).toEqual({ tabs: ["a", "c"] });
  });

  it("shows names and the progress of a map, and not the empty ones that the server has forgotten", async () => {
    show();
    expect((await screen.findAllByRole("tab")).map((t) => t.textContent)).toEqual(["Film a", "Film b42%", "New workspace"]);
    expect(screen.getByRole("tab", { selected: true }).textContent).toBe("Film a");
  });

  it("keep the open one in view, also when there is less room for them", async () => {
    let resized = () => {};
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized = callback; }
      observe() { resized(); }
      disconnect() { resized = () => {}; }
    });
    const inView = vi.fn(function (this: Element) { return this.textContent; });
    Object.assign(HTMLElement.prototype, { scrollIntoView: inView });
    show();
    await screen.findByText("Film b");
    expect(inView.mock.results.map((r) => r.value)).toEqual(["Film a"]);
    act(() => useAppStore.setState({ workspaceId: "b" }));
    resized();
    expect(inView.mock.results.map((r) => r.value)).toEqual(["Film a", "Film b42%", "Film b42%"]);
    Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    vi.stubGlobal("ResizeObserver", undefined);
  });

  it("opens, closes and adds", async () => {
    show();
    fireEvent.click(await screen.findByText("Film b"));
    expect(actions.openWorkspace).toHaveBeenCalledWith("b", expect.anything());
    fireEvent.click(screen.getByLabelText("Close Film b"));
    expect(actions.closeTab).toHaveBeenCalledWith("b", expect.anything());
    fireEvent.click(screen.getByLabelText("New workspace"));
    expect(actions.newWorkspace).toHaveBeenCalled();
  });

  it("cannot be left while a file is being loaded", async () => {
    useWorkspaceStore.setState({ loading: true });
    show();
    for (const tab of await screen.findAllByRole("tab")) expect(tab.ariaDisabled).toBe("true");
    expect(screen.getByLabelText("New workspace")).toHaveProperty("disabled", true);
  });

  it("renames with a double click: Enter saves, Esc does not", async () => {
    show();
    for (const [key, saves] of [["Escape", 0], ["Enter", 1]] as const) {
      fireEvent.doubleClick(await screen.findByText("Film a"));
      const field = screen.getByLabelText("Name of the workspace");
      act(() => field.focus());
      fireEvent.change(field, { target: { value: "MoS₂, sample 3" } });
      fireEvent.keyDown(field, { key });
      expect(actions.renameWorkspace).toHaveBeenCalledTimes(saves);
    }
    expect(actions.renameWorkspace).toHaveBeenCalledWith("a", "MoS₂, sample 3");
  });

  it("announces how a map ended in another workspace, which may still have the results of an earlier one", async () => {
    const running = [workspace("a"), workspace("b", { has_map: true, job: { status: "running", progress: 0.42 } })];
    const ended = [workspace("a"), workspace("b", { has_map: true })];
    list.mockResolvedValue(answer(running));
    show();
    const next = (now: Workspace[]) =>
      act(async () => void queryClient.setQueryData(["workspaces"], answer(now)));
    await screen.findByText("42%");
    outcome.mockResolvedValue({ status: "completed" });
    await next(ended);
    await waitFor(() => expect(toast.success).toHaveBeenCalledTimes(1));
    expect(outcome).toHaveBeenCalledWith("b");
    expect(toast.success.mock.calls[0][0]).toBe("“Film b”: map analysis completed");
    toast.success.mock.calls[0][1].action.onClick();
    expect(actions.openWorkspace).toHaveBeenCalledWith("b", expect.anything());

    outcome.mockResolvedValue({ status: "error", message: "Not enough memory." });
    await next(running);
    await screen.findByText("42%");
    await next(ended);
    await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1));
    expect(toast.error.mock.calls[0]).toMatchObject(["“Film b”: the map analysis failed", { description: "Not enough memory." }]);
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  it("announces the map of the analysis behind the start page as well", async () => {
    useUiStore.setState({ start: true });
    list.mockResolvedValue(answer([workspace("a", { job: { status: "running", progress: 0.42 } })]));
    show();
    await screen.findByText("42%");
    outcome.mockResolvedValue({ status: "completed" });
    await act(async () => void queryClient.setQueryData(["workspaces"], answer([workspace("a", { has_map: true })])));
    await waitFor(() => expect(toast.success.mock.calls.map(([text]) => text)).toEqual(["“Film a”: map analysis completed"]));
  });

  it("has a button for the start page, which goes back, too", async () => {
    show();
    const all = await screen.findByText("Workspaces");
    fireEvent.click(all);
    expect(useUiStore.getState().start).toBe(true);
    expect(screen.queryByRole("tab", { selected: true })).toBeNull();
    fireEvent.click(all);
    expect(useUiStore.getState().start).toBe(false);
    act(() => void queryClient.setQueryData(["workspaces"], answer([])));
    await waitFor(() => expect(screen.queryByText("Workspaces")).toBeNull());      // nothing to show there
  });

  it("saves the page that is open, too: the analysis opens there the next time", async () => {
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter><WorkspaceTabs /><Link to="/map">Map</Link></MemoryRouter>
      </QueryClientProvider>,
    );
    await screen.findByText("Film a");
    saveSoon.mockClear();
    fireEvent.click(screen.getByText("Map"));
    expect(saveSoon).toHaveBeenCalledTimes(1);
  });

  it("shows nothing on a shared server, and says when nothing can be saved", async () => {
    list.mockResolvedValue(answer([], { enabled: false, error: "The folder cannot be written." }));
    show();
    expect((await screen.findByText("Not saved")).title).toBe("The folder cannot be written.");
    expect(screen.queryByRole("tab")).toBeNull();
    expect(screen.queryByLabelText("New workspace")).toBeNull();
  });
});
