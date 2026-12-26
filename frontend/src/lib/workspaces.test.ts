// @vitest-environment jsdom
/** Work must never be lost, and never end up in another workspace. Only the user deletes one. */
import { AxiosError } from "axios";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Workspace, WorkspaceUi } from "@/api/workspaces";

const { api, toast } = vi.hoisted(() => {
  const disk = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => disk.get(key) ?? null,
    setItem: (key: string, value: string) => void disk.set(key, value),
    removeItem: (key: string) => void disk.delete(key),
  });
  const toast = Object.assign(vi.fn(), { dismiss: vi.fn(), warning: vi.fn(), error: vi.fn() });
  return {
    toast,
    api: {
      getWorkspaces: vi.fn(), createWorkspace: vi.fn(), duplicateWorkspace: vi.fn(), renameWorkspace: vi.fn(),
      deleteWorkspace: vi.fn(), getWorkspaceUi: vi.fn(), putWorkspaceUi: vi.fn(), getDataInfoOf: vi.fn(),
    },
  };
});
vi.mock("sonner", () => ({ toast }));
vi.mock("@/api/workspaces", () => api);
vi.mock("@/api/data", () => ({ getDataInfoOf: api.getDataInfoOf }));

import { getStoredSessionId } from "@/api/client";
import { queryClient } from "@/lib/queryClient";
import { makePeak } from "@/lib/peakModel";
import { analysisState, useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { addTab, useWorkspaceStore } from "@/store/workspaceStore";
import {
  closeTab, deleteWorkspace, duplicateWorkspace, keepSaved, listQuery, loadIntoWorkspace, newWorkspace, openWorkspace,
  saveSoon, sessionReplaced,
} from "./workspaces";

/** The server: the workspaces it knows and what windows have put into them. */
let files: Record<string, Partial<Workspace>>;
let ui: Record<string, WorkspaceUi>;
let enabled: boolean;
let n = 0;

const navigate = vi.fn((page: string) => window.history.replaceState(null, "", page)) as any;
const app = () => useAppStore.getState();
const onStartPage = () => useUiStore.getState().start;
const tabs = () => useWorkspaceStore.getState().tabs;
const positions = () => app().peaks.map((p) => p.position);
const loaded = { success: true, message: "", num_points: 4, num_spectra: 2 };
let run = 0;
const id = (name: string) => `${name}${run}`;
/** WorkspaceTabs gives a tab to whatever comes on the screen. */
let shown: string | null = null;
const strip = () => {
  const now = onStartPage() ? null : app().workspaceId;
  if (now && now !== shown) addTab(now);
  shown = now;
};
useAppStore.subscribe(strip);
useUiStore.subscribe(strip);

beforeEach(() => {
  vi.useRealTimers();
  run += 1;             // what earlier tests left in memory belongs to other workspaces
  n = 0;
  enabled = true;
  files = {};
  ui = {};
  vi.clearAllMocks();
  api.getWorkspaces.mockImplementation(async () => ({
    enabled,
    workspaces: Object.entries(files).map(([key, w]) => ({ id: key, name: key, job: null, ...w })),
  }));
  api.createWorkspace.mockImplementation(async () => ({ id: id(`new${++n}-`) }));
  api.duplicateWorkspace.mockImplementation(async (of: string) => {
    files.copy = { ...files[of] };
    ui.copy = ui[of];
    return { id: "copy" };
  });
  api.deleteWorkspace.mockImplementation(async (of: string) => void delete files[of]);
  api.getWorkspaceUi.mockImplementation(async (of: string) => ui[of] ?? {});
  api.putWorkspaceUi.mockImplementation(async (of: string, content: WorkspaceUi) => void (ui[of] = content));
  api.getDataInfoOf.mockImplementation(async (of: string) => ({ loaded: of in files }));
  queryClient.clear();
  useUiStore.setState({ start: false });
  app().resetPipeline();
  useAppStore.setState({
    workspaceId: id("a"), peaks: [makePeak({ position: 383 })], peakHistory: [[]], csvDialect: "auto", saves: 0,
  });
  useWorkspaceStore.setState({ tabs: [id("a")], created: [], opening: null, loading: false, dropped: null });
  files[id("a")] = {};
  files[id("b")] = {};
  window.history.replaceState(null, "", "/fit");
});

describe("going to another workspace and back", () => {
  it("shows its own peaks, crop and page, and this one again as it was, with its undo", async () => {
    useAppStore.setState({ cropRange: [300, 500], csvDialect: "semicolon" });
    useUiStore.setState({ mapActiveTab: "export" });
    queryClient.setQueryData(["fitting", "results"], { has_fit: true });
    await openWorkspace(id("b"), navigate);

    expect(useUiStore.getState().mapActiveTab).toBe("heatmap");
    expect(app()).toMatchObject({ workspaceId: id("b"), peaks: [], cropRange: [null, null] });
    expect(app().csvDialect).toBe("semicolon");                       // the user's taste, not the analysis
    expect(getStoredSessionId()).toBe(id("b"));
    expect(queryClient.getQueryData(["fitting", "results"])).toBeUndefined();
    expect(queryClient.getQueryData(["data", "info"])).toEqual({ loaded: true });
    expect(ui[id("a")]).toMatchObject({ page: "/fit", app: { state: { cropRange: [300, 500] } } });
    expect(navigate).toHaveBeenLastCalledWith("/", { replace: true });

    useAppStore.setState({ csvDialect: "comma" });
    await openWorkspace(id("a"), navigate);
    expect(positions()).toEqual([383]);
    expect(app()).toMatchObject({ cropRange: [300, 500], peakHistory: [[]], csvDialect: "comma" });
    expect(useUiStore.getState().mapActiveTab).toBe("export");
    expect(navigate).toHaveBeenLastCalledWith("/fit", { replace: true });
    expect(tabs()).toEqual([id("a"), id("b")]);
  });

  it("brings back what an earlier run of the app had saved", async () => {
    await openWorkspace(id("b"), navigate);
    ui[id("c")] = JSON.parse(JSON.stringify(ui[id("a")]));          // through the disk
    files[id("c")] = {};
    await openWorkspace(id("c"), navigate);
    expect(app().workspaceId).toBe(id("c"));
    expect(positions()).toEqual([383]);
    expect(navigate).toHaveBeenLastCalledWith("/fit", { replace: true });
  });

  it.each([
    ["the other one cannot be read", () => api.getDataInfoOf.mockRejectedValueOnce(new Error("unreadable"))],
    ["this one cannot be saved", () => api.putWorkspaceUi.mockRejectedValueOnce(new Error("engine down"))],
  ])("stays here when %s", async (_, goWrong) => {
    goWrong();
    await expect(openWorkspace(id("b"), navigate)).rejects.toThrow();
    expect(app().workspaceId).toBe(id("a"));
    expect(positions()).toEqual([383]);
    expect(useWorkspaceStore.getState().opening).toBeNull();
    await openWorkspace(id("b"), navigate);                           // and it can be tried again
    expect(app().workspaceId).toBe(id("b"));
  });

  it("does not wait for a request of the analysis it left, which is never answered", async () => {
    const mutate = (work: () => Promise<unknown>) =>
      queryClient.getMutationCache().build(queryClient, { mutationFn: work, scope: { id: "mva" } }).execute(undefined);
    void mutate(() => new Promise(() => undefined));
    await openWorkspace(id("b"), navigate);
    expect(queryClient.isMutating()).toBe(0);
    expect(await mutate(async () => "done")).toBe("done");
  });

  it("is not possible while a file is being loaded", async () => {
    useWorkspaceStore.setState({ loading: true });
    await openWorkspace(id("b"), navigate);
    expect(app().workspaceId).toBe(id("a"));
  });
});

describe("saving", () => {
  it("sends the peak table half a second after the last change, and nothing when nothing changed", async () => {
    vi.useFakeTimers();
    const stop = keepSaved(navigate);
    await vi.advanceTimersByTimeAsync(600);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(1);
    app().addPeak({ position: 408 });
    await vi.advanceTimersByTimeAsync(300);
    app().addPeak({ position: 420 });
    await vi.advanceTimersByTimeAsync(300);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(300);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(2);
    app().setPublicationFonts({});                                    // a preference: not in the workspace
    await vi.advanceTimersByTimeAsync(600);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(2);
    stop();
    app().addPeak({ position: 450 });
    await vi.advanceTimersByTimeAsync(600);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(2);
  });

  it("tries again with the next change after a failure, and not before", async () => {
    vi.useFakeTimers();
    const stop = keepSaved(navigate);
    api.putWorkspaceUi.mockRejectedValueOnce(new Error("engine down"));
    await vi.advanceTimersByTimeAsync(5_000);
    expect(api.putWorkspaceUi).toHaveBeenCalledTimes(1);
    app().addPeak({ position: 408 });
    await vi.advanceTimersByTimeAsync(600);
    expect(ui[id("a")].app?.state.peaks).toHaveLength(2);
    stop();
  });
});

describe("the analysis used last", () => {
  it("is saved with the page that is open", async () => {
    vi.useFakeTimers();
    for (const page of ["/fit", "/map"]) {
      window.history.replaceState(null, "", page);
      saveSoon();
      await vi.advanceTimersByTimeAsync(600);
      expect(ui[id("a")].page).toBe(page);
    }
  });

  /** The program is started, or the page is loaded again: then the tabs are still there. */
  const started = async (page: string, open: string[] = []) => {
    vi.useFakeTimers();
    window.history.replaceState(null, "", "/");
    useUiStore.setState({ start: !open.length });
    useWorkspaceStore.setState({ tabs: open });
    ui[id("a")] = { app: analysisState(), page };
    keepSaved(navigate)();                                  // compared, and stopped before it saves
    await vi.advanceTimersByTimeAsync(0);
    return window.location.pathname;
  };

  it("is on the page where it was left when the program starts", async () => {
    expect(await started("/fit")).toBe("/fit");
    await openWorkspace(id("a"), navigate);
    expect([window.location.pathname, onStartPage()]).toEqual(["/fit", false]);
  });

  describe("opens on the page before the settings, which are about the program,", () => {
    const toSettings = async () => {
      window.history.replaceState(null, "", "/settings");
      saveSoon();
      await vi.advanceTimersByTimeAsync(600);
    };

    it("after the start of the program and when the settings are loaded again", async () => {
      for (const open of [[], [id("a")]]) {
        await started("/map", open);
        await toSettings();
        expect(ui[id("a")].page).toBe("/map");
      }
    });

    it("when it has just been opened", async () => {
      ui[id("b")] = { app: analysisState(), page: "/map" };
      await openWorkspace(id("b"), navigate);
      vi.useFakeTimers();
      await toSettings();
      expect(ui[id("b")].page).toBe("/map");
    });

    it("also when another one was looked at in between", async () => {
      await started("/map");
      await openWorkspace(id("a"), navigate);
      await toSettings();
      await openWorkspace(id("b"), navigate);
      await openWorkspace(id("a"), navigate);
      expect(navigate).toHaveBeenLastCalledWith("/map", { replace: true });
    });
  });

  it("stays on the page of the address when that is loaded again", async () => {
    expect(await started("/fit", [id("a")])).toBe("/");
  });
});

/** The browser takes up to a minute to write its copy to the disk; the engine has the last change after a second. */
describe("after a power cut", () => {
  /** What the engine had saved: the peaks of the browser's copy and one more. */
  const later = (saves?: number) => {
    const now = analysisState();
    const peaks = [...app().peaks, makePeak({ position: 408 })];
    ui[id("a")] = { app: { ...now, state: { ...now.state, peaks, useRigidConstraints: true } }, page: "/fit", saves };
  };

  it("the copy of the engine is used when it is the later one, and is saved as it is", async () => {
    vi.useFakeTimers();
    useAppStore.setState({ saves: 5, csvDialect: "semicolon" });
    later(7);
    const stop = keepSaved(navigate);
    await vi.advanceTimersByTimeAsync(600);
    expect(positions()).toEqual([383, 408]);
    expect(app()).toMatchObject({ workspaceId: id("a"), useRigidConstraints: true, csvDialect: "semicolon" });
    expect(ui[id("a")]).toMatchObject({ app: { state: { peaks: [{ position: 383 }, { position: 408 }] } }, saves: 8 });
    stop();
  });

  it.each([["as old as the browser's", 5], ["older", 4], ["without a number", undefined]])(
    "the copy of the browser is used when the engine's is %s", async (_, saves) => {
      vi.useFakeTimers();
      useAppStore.setState({ saves: 5 });
      later(saves);
      const stop = keepSaved(navigate);
      await vi.advanceTimersByTimeAsync(600);
      expect(positions()).toEqual([383]);
      expect(ui[id("a")]).toMatchObject({ app: { state: { peaks: [{ position: 383 }] } }, saves: 6 });
      stop();
    },
  );

  it("nothing is saved and nothing opened before the copies were compared", async () => {
    useAppStore.setState({ saves: 5 });
    later(7);
    let answer: (content: WorkspaceUi) => void;
    api.getWorkspaceUi.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve; }));
    const stop = keepSaved(navigate);
    const opened = openWorkspace(id("b"), navigate);
    await new Promise((r) => setTimeout(r, 20));
    expect(api.putWorkspaceUi).not.toHaveBeenCalled();
    expect(app().workspaceId).toBe(id("a"));
    answer!(ui[id("a")]);
    await opened;
    expect(app().workspaceId).toBe(id("b"));
    expect(ui[id("a")].app?.state.peaks).toHaveLength(2);
    stop();
  });

  it("the number goes up from one workspace to the next, and is no part of an analysis", async () => {
    useAppStore.setState({ saves: 5 });
    ui[id("b")] = { app: analysisState(), saves: 40 };
    await openWorkspace(id("b"), navigate);
    expect(ui[id("a")].saves).toBe(6);
    expect(ui[id("a")].app?.state).not.toHaveProperty("saves");
    expect(app().saves).toBe(40);
    app().addPeak({ position: 408 });
    await openWorkspace(id("a"), navigate);
    expect(ui[id("b")].saves).toBe(41);
    expect(app().saves).toBe(41);
    app().resetPipeline();
    expect(app().saves).toBe(41);
  });
});

describe("new, close, copy, delete", () => {
  it("starts a new one with the same peaks, and uses an empty one again", async () => {
    useAppStore.setState({ cropRange: [300, 500] });
    await newWorkspace(navigate);
    const first = app().workspaceId!;
    expect(first).toContain("new1");
    expect(positions()).toEqual([383]);
    expect(app().cropRange).toEqual([null, null]);
    await openWorkspace(id("a"), navigate);
    await newWorkspace(navigate);
    expect(app().workspaceId).toBe(first);
    await newWorkspace(navigate);
    expect(api.createWorkspace).toHaveBeenCalledTimes(1);
  });

  it("gives an empty one that is used again the peaks of now, unless others were typed in it", async () => {
    await newWorkspace(navigate);
    const empty = app().workspaceId!;
    useAppStore.setState({ cosmicRayRemoval: false });
    await openWorkspace(id("a"), navigate);
    app().addPeak({ position: 408 });
    useAppStore.setState({ useRigidConstraints: true });
    await newWorkspace(navigate);
    expect(app()).toMatchObject({ workspaceId: empty, useRigidConstraints: true, cosmicRayRemoval: false });
    expect(positions()).toEqual([383, 408]);

    app().addPeak({ position: 520 });
    await openWorkspace(id("a"), navigate);
    app().addPeak({ position: 450 });
    await newWorkspace(navigate);
    expect(app().workspaceId).toBe(empty);
    expect(positions()).toEqual([383, 408, 520]);
  });

  it("closing a tab changes nothing in the analysis, and its neighbour comes on the screen", async () => {
    await openWorkspace(id("b"), navigate);
    app().addPeak({ position: 500 });
    await closeTab(id("b"), navigate);
    expect(app().workspaceId).toBe(id("a"));
    expect(tabs()).toEqual([id("a")]);
    expect(onStartPage()).toBe(false);
    expect(files).toHaveProperty(id("b"));
    expect(ui[id("b")].app?.state.peaks).toHaveLength(1);
    expect(toast).toHaveBeenCalledWith(`“${id("b")}” is saved`, expect.anything());
    // "Open again", with its undo.
    await toast.mock.calls[0][1].action.onClick();
    await vi.waitFor(() => expect(tabs()).toEqual([id("a"), id("b")]));
    expect([positions(), app().peakHistory.length]).toEqual([[500], 1]);
  });

  it("closing a tab in the background leaves the one on the screen alone, also while a file is loaded", async () => {
    useWorkspaceStore.setState({ tabs: [id("a"), id("b")], loading: true });
    files[id("b")] = { job: { status: "running", progress: 0.4 } };
    await closeTab(id("b"), navigate);
    expect([app().workspaceId, tabs(), onStartPage()]).toEqual([id("a"), [id("a")], false]);
    expect(toast).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({ description: "Its map analysis goes on." }));
  });

  it("after the last tab the start page comes, and nothing is lost", async () => {
    await closeTab(id("a"), navigate);
    expect([onStartPage(), tabs(), Object.keys(files)]).toEqual([true, [], [id("a"), id("b")]]);
    expect(ui[id("a")].app?.state.peaks).toHaveLength(1);
    expect(api.createWorkspace).not.toHaveBeenCalled();
    await openWorkspace(id("a"), navigate);
    expect([onStartPage(), tabs(), positions()]).toEqual([false, [id("a")], [383]]);
  });

  it("the peaks typed in an empty one are there again in the next new one, also when its tab was closed", async () => {
    await newWorkspace(navigate);
    const empty = app().workspaceId!;
    app().addPeak({ position: 520 });
    await closeTab(empty, navigate);
    expect([app().workspaceId, tabs()]).toEqual([id("a"), [id("a")]]);
    expect(toast).not.toHaveBeenCalled();                               // there is nothing to open again
    await newWorkspace(navigate);
    expect([app().workspaceId, positions()]).toEqual([empty, [383, 520]]);
    expect(api.createWorkspace).toHaveBeenCalledTimes(1);
  });

  it("deleting the only one leaves an empty workspace, which gets no tab before it is wanted", async () => {
    useUiStore.setState({ start: true });
    useWorkspaceStore.setState({ tabs: [] });
    await deleteWorkspace(id("a"), navigate);
    expect(files).not.toHaveProperty(id("a"));
    expect(app().workspaceId).toContain("new1");
    expect([onStartPage(), tabs()]).toEqual([true, []]);
    await newWorkspace(navigate);
    expect([onStartPage(), tabs()]).toEqual([false, [app().workspaceId]]);
    expect(api.createWorkspace).toHaveBeenCalledTimes(1);
  });

  it("a deleted one goes also when the list was being asked for in that moment", async () => {
    const before = await queryClient.fetchQuery(listQuery);
    let slow = (_: unknown) => {};
    api.getWorkspaces.mockImplementationOnce(() => new Promise((done) => { slow = done; }));
    const asked = queryClient.refetchQueries(listQuery);
    await deleteWorkspace(id("b"), navigate);
    slow(before);
    await asked;
    expect(queryClient.getQueryData<any>(["workspaces"]).workspaces.map((w: Workspace) => w.id)).toEqual([id("a")]);
  });

  it("a deleted one is not taken for an empty one", async () => {
    await newWorkspace(navigate);
    const first = app().workspaceId!;
    files[first] = {};                                                  // it got a file
    await deleteWorkspace(first, navigate);
    await newWorkspace(navigate);
    expect(app().workspaceId).toContain("new2");
  });

  it("does not stay because of an empty workspace from before a reload, or one that cannot be opened", async () => {
    api.getWorkspaceUi.mockImplementation(async (of: string) => {
      if (!(of in files)) throw new Error("This workspace does not exist.");
      return ui[of] ?? {};
    });
    useWorkspaceStore.setState({ tabs: [id("a"), id("gone"), id("b")] });
    await closeTab(id("a"), navigate);
    expect(app().workspaceId).toBe(id("b"));
    expect(onStartPage()).toBe(false);

    useWorkspaceStore.setState({ tabs: [id("b"), id("a")] });
    api.getDataInfoOf.mockRejectedValueOnce(new Error("unreadable"));
    await closeTab(id("b"), navigate);
    expect([onStartPage(), tabs()]).toEqual([true, [id("a")]]);
  });

  it("stays when it cannot be saved, or another one is on its way", async () => {
    useWorkspaceStore.setState({ tabs: [id("a"), id("b")] });
    api.putWorkspaceUi.mockRejectedValue(new Error("engine down"));
    await expect(closeTab(id("a"), navigate)).rejects.toThrow("engine down");
    useWorkspaceStore.setState({ opening: id("b") });
    await closeTab(id("a"), navigate);
    expect(app().workspaceId).toBe(id("a"));
    expect(tabs()).toEqual([id("a"), id("b")]);
    expect(onStartPage()).toBe(false);
  });

  it("copies what is on screen, not what was saved a moment ago", async () => {
    app().addPeak({ position: 408 });
    await duplicateWorkspace(id("a"));
    expect(app().workspaceId).toBe(id("a"));
    expect(ui.copy.app).toMatchObject({ state: { peaks: [{ position: 383 }, { position: 408 }] } });
    expect(queryClient.getQueryData<any>(["workspaces"]).workspaces.map((w: any) => w.id)).toContain("copy");
  });
});

describe("the start page", () => {
  beforeEach(() => useUiStore.setState({ start: true }));

  it("goes when a workspace is chosen, also the one behind it", async () => {
    await openWorkspace(id("a"), navigate);
    expect(onStartPage()).toBe(false);
    useUiStore.setState({ start: true });
    await openWorkspace(id("b"), navigate);
    expect(onStartPage()).toBe(false);
  });

  it("stays when the workspace cannot be read, or another one is on its way", async () => {
    api.getDataInfoOf.mockRejectedValueOnce(new Error("unreadable"));
    await expect(openWorkspace(id("b"), navigate)).rejects.toThrow();
    useWorkspaceStore.setState({ opening: id("c") });
    await openWorkspace(id("b"), navigate);
    expect(onStartPage()).toBe(true);
  });

  it("stays while one deletes, copies or closes, and none of them gets a tab", async () => {
    useWorkspaceStore.setState({ tabs: [id("a"), id("b")] });
    await duplicateWorkspace(id("a"));
    await deleteWorkspace(id("a"), navigate);
    expect([app().workspaceId, tabs(), onStartPage()]).toEqual([id("b"), [id("b")], true]);
    await closeTab(id("b"), navigate);
    expect([Object.keys(files), tabs(), onStartPage()]).toEqual([[id("b"), "copy"], [], true]);
  });

  it("gives a dropped file to a new, empty workspace", async () => {
    const file = new File(["1 2"], "film.txt");
    await newWorkspace(navigate, file);
    expect(app().workspaceId).toContain("new1");
    expect(useWorkspaceStore.getState().dropped).toBe(file);
    expect(onStartPage()).toBe(false);
  });
});

describe("loading a file", () => {
  const refused = new AxiosError("no", "ERR_BAD_REQUEST", undefined, undefined, { status: 400 } as any);

  it("gives it a workspace and a tab of its own, with the same peaks; the old one stays as it is", async () => {
    const load = vi.fn(async (session?: string) => { files[session!] = {}; return loaded; });
    await loadIntoWorkspace(load, navigate);
    expect(load).toHaveBeenCalledWith(app().workspaceId);
    expect(app().workspaceId).toContain("new1");
    expect(positions()).toEqual([383]);
    expect(tabs()).toEqual([id("a"), app().workspaceId]);
    expect(files).toHaveProperty(id("a"));
  });

  it("gives it a tab also when the user went to the start page meanwhile, which stays", async () => {
    await loadIntoWorkspace(async (session) => {
      files[session!] = {};
      useUiStore.setState({ start: true });
      return loaded;
    }, navigate);
    expect([onStartPage(), tabs()]).toEqual([true, [id("a"), app().workspaceId]]);
    expect(app().workspaceId).toContain("new1");
  });

  it("waits for the workspace that is on its way to the screen", async () => {
    let arrive: () => void;
    api.getDataInfoOf.mockImplementationOnce(() => new Promise((resolve) => { arrive = () => resolve({ loaded: true }); }));
    const load = vi.fn(async (session?: string) => { files[session!] = {}; return loaded; });
    const opened = openWorkspace(id("b"), navigate);
    const finished = loadIntoWorkspace(load, navigate);
    await new Promise((r) => setTimeout(r, 20));
    expect(load).not.toHaveBeenCalled();
    arrive!();
    await Promise.all([opened, finished]);
    expect(tabs()).toEqual([id("a"), id("b"), app().workspaceId]);
    expect(app().workspaceId).toContain("new1");
    expect(useWorkspaceStore.getState()).toMatchObject({ loading: false, opening: null });
  });

  it("changes nothing when the file cannot be read", async () => {
    useAppStore.setState({ cropRange: [300, 500] });
    await expect(loadIntoWorkspace(() => Promise.reject(refused), navigate)).rejects.toBe(refused);
    expect(app()).toMatchObject({ workspaceId: id("a"), cropRange: [300, 500] });
    expect(tabs()).toEqual([id("a")]);
    expect(useWorkspaceStore.getState().loading).toBe(false);
  });

  it("uses an empty workspace as it is", async () => {
    delete files[id("a")];
    useAppStore.setState({ cropRange: [300, 500] });
    useUiStore.setState({ mapActiveTab: "export" });
    const load = vi.fn(async () => loaded);
    await loadIntoWorkspace(load, navigate);
    expect(load).toHaveBeenCalledWith(undefined);
    expect(app()).toMatchObject({ workspaceId: id("a"), cropRange: [null, null] });
    expect(positions()).toEqual([383]);
    expect(useUiStore.getState().mapActiveTab).toBe("heatmap");
  });

  it("on a shared server a file that cannot be read takes the old one with it, a lost connection does not", async () => {
    enabled = false;
    files = {};
    useAppStore.setState({ cropRange: [300, 500] });
    useUiStore.setState({ mapActiveTab: "export" });
    await expect(loadIntoWorkspace(() => Promise.reject(new AxiosError("Network Error")), navigate)).rejects.toThrow();
    expect([app().cropRange, useUiStore.getState().mapActiveTab]).toEqual([[300, 500], "export"]);
    await expect(loadIntoWorkspace(() => Promise.reject(refused), navigate)).rejects.toThrow();
    expect([app().cropRange, useUiStore.getState().mapActiveTab]).toEqual([[null, null], "heatmap"]);
  });
});

/** The tester left the app open overnight and found an empty session, without a word. */
describe("a session the engine does not know any more", () => {
  it("is reported, and only what the user typed is kept", () => {
    queryClient.setQueryData(["data", "info"], { loaded: true });
    useAppStore.getState().setBackgroundParams({ method: "SNIP" });
    useAppStore.setState({ cropRange: [300, 500] });
    useUiStore.setState({ mapActiveTab: "export" });
    sessionReplaced(id("fresh"), true);
    expect(useUiStore.getState().mapActiveTab).toBe("heatmap");
    expect(toast.warning).toHaveBeenCalledTimes(1);
    expect(app()).toMatchObject({
      workspaceId: id("fresh"), backgroundParams: { method: "None" }, cropRange: [null, null],
    });
    expect(positions()).toEqual([383]);
    expect(queryClient.getQueryData(["data", "info"])).toEqual({ loaded: false });
    expect(tabs()).toEqual([id("fresh")]);
  });

  it("gives its empty workspace the peaks of now when it is wanted later", async () => {
    sessionReplaced(id("fresh"), true);
    await openWorkspace(id("b"), navigate);
    app().addPeak({ position: 408 });
    await newWorkspace(navigate);
    expect(app().workspaceId).toBe(id("fresh"));
    expect(positions()).toEqual([408]);
  });

  it("is not worth a message when no file was loaded", () => {
    queryClient.setQueryData(["data", "info"], { loaded: false });
    sessionReplaced(id("fresh"), true);
    expect(toast.warning).not.toHaveBeenCalled();
  });

  it("is not the same as the first session of a new window", () => {
    useAppStore.setState({ workspaceId: null, materialName: "MoS2" });
    sessionReplaced(id("fresh"), false);
    expect(toast.warning).not.toHaveBeenCalled();
    expect(app()).toMatchObject({ workspaceId: id("fresh"), materialName: "MoS2" });
  });
});
