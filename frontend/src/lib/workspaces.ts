/**
 * One workspace = one analysis: its file, background, crop, peak table, fit and map. The server saves
 * its part by itself after every change and keeps working on the workspaces that are not on screen.
 *
 * The tabs are the workspaces that were opened since the program was started. Closing one changes nothing
 * in it; only the user deletes a workspace, on the start page.
 *
 * The part that lives in this window (peak table, limits, options, texts of the figures) is sent to the
 * server half a second after a change. The browser stores it as well, for the workspace on screen:
 * `workspaceId` is stored with it. That copy has the last change before the window was closed, but the
 * browser may take a minute to write it to the disk: after a power cut the server's can be the later one.
 */
import axios from "axios";
import { flushSync } from "react-dom";
import type { NavigateFunction } from "react-router-dom";
import { toast } from "sonner";

import { openSession } from "@/api/client";
import { getDataInfoOf, type UploadResponse } from "@/api/data";
import * as server from "@/api/workspaces";
import { resetDatasetQueries } from "@/lib/datasetQueries";
import { queryClient } from "@/lib/queryClient";
import {
  analysisFrom, analysisState, FIT_KEYS, fitOptions, freshAnalysis, PREFERENCE_KEYS, useAppStore, type AppState,
} from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { addTab, forget, openTabs, removeTab, useWorkspaceStore } from "@/store/workspaceStore";
import type { DataInfoResponse } from "@/types/api";

/** Not about one analysis: these answers stay when another workspace comes in. */
const SHARED_QUERIES = ["workspaces", "system", "license", "settings"];

const current = () => useAppStore.getState().workspaceId;

export const listQuery = { queryKey: ["workspaces"], queryFn: server.getWorkspaces };
/** The list as it is now. An answer that is on its way already can be older than what was just done. */
const refreshList = async () => {
  await queryClient.invalidateQueries({ ...listQuery, refetchType: "all" });
  return queryClient.fetchQuery(listQuery);
};

// ---------------------------------------------------------------- saving

const preferencesOf = (s: AppState) => Object.fromEntries(PREFERENCE_KEYS.map((key) => [key, s[key]]));

/** The page of each analysis: it opens there after the next start of the program. */
const pages = new Map<string, string>();

let saved = "";
let timer: ReturnType<typeof setTimeout> | undefined;
/** Until this has ended, the copy of the browser may be the older one: nothing is saved. */
let compared: Promise<void> = Promise.resolve();

/** Resolves when the server has the peak table, the options and the page as they are now. */
async function saveAnalysis(silent = false): Promise<void> {
  clearTimeout(timer);
  await compared;
  for (;;) {
    const id = current();
    if (!id) return;
    const page = window.location.pathname;
    if (page !== "/settings") pages.set(id, page); // they are about the program: the page before them stays
    const ui = { app: analysisState(), page: pages.get(id) };
    const text = JSON.stringify([id, ui]);
    if (text === saved) return;
    // Counted before it is sent: the browser's copy is behind only if it did not get to the disk.
    const saves = useAppStore.getState().saves + 1;
    useAppStore.setState({ saves });
    await server.putWorkspaceUi(id, { ...ui, saves }, silent);
    saved = text;
  }
}

/** Put the server's copy on screen when it is the later one. */
async function compareCopies(navigate: NavigateFunction): Promise<void> {
  const { workspaceId: id, saves } = useAppStore.getState();
  // One that the server does not know, or cannot read, has no other copy.
  const ui = id ? await server.getWorkspaceUi(id, true).catch(() => undefined) : undefined;
  if (!id || !ui || id !== current()) return;
  if (ui.page) pages.set(id, ui.page);
  // Nothing was opened yet, so the program has just been started: the page is not in the address.
  if (!useWorkspaceStore.getState().tabs.length) navigate(ui.page ?? "/", { replace: true });
  if (!ui.app || !(ui.saves! > saves)) return;
  useAppStore.setState((now) => ({ ...analysisFrom(ui.app), ...preferencesOf(now), workspaceId: id, saves: ui.saves }));
}

export function saveSoon(): void {
  clearTimeout(timer);
  // Not saved now is saved with the next change; until then the browser's copy has it.
  timer = setTimeout(() => saveAnalysis(true).catch(() => undefined), 500);
}

/** Save every change from now on. Returns the function that ends it. */
export function keepSaved(navigate: NavigateFunction): () => void {
  compared = compareCopies(navigate);
  saveSoon(); // the last change before the app was closed may only be in the browser's copy
  // Counting a save is no change: a server that is not there would be asked again and again.
  const stop = useAppStore.subscribe((now, before) => { if (now.saves === before.saves) saveSoon(); });
  return () => {
    stop();
    clearTimeout(timer);
  };
}

// ---------------------------------------------------------------- switching

/** The workspaces left in this run, as they were: with "Undo". */
const left = new Map<string, { state: AppState; mapTab: string }>();

/** The tab "Export", say, is about the map of the file that was there. */
const firstMapTab = () => useUiStore.setState({ mapActiveTab: "heatmap" });

/** Replace everything on screen at once: AppShell mounts its pages anew for another `workspaceId`. */
function show(id: string, analysis: Partial<AppState>, info: DataInfoResponse, go?: () => void): void {
  const now = useAppStore.getState();
  const saves = Math.max(now.saves, analysis.saves ?? 0);
  toast.dismiss(); // "Undo" and "Repeat it" are about the workspace that goes
  flushSync(() => {
    openSession(id);
    queryClient.removeQueries({ predicate: (q) => !SHARED_QUERIES.includes(String(q.queryKey[0])) });
    queryClient.getMutationCache().clear(); // a workspace that was left gets no answer: they would never end
    queryClient.setQueryData(["data", "info"], info);
    useAppStore.setState({ ...analysis, ...preferencesOf(now), workspaceId: id, saves });
    firstMapTab();
    go?.();
  });
}

/** Nothing changes when the workspace cannot be read or this one cannot be saved. */
async function switchTo(id: string, navigate: NavigateFunction, start?: Partial<AppState>): Promise<void> {
  const { opening, loading } = useWorkspaceStore.getState();
  if (opening || loading || id === current()) return;
  useWorkspaceStore.setState({ opening: id });
  try {
    const before = left.get(id);
    const ui: server.WorkspaceUi = before || start ? {} : await server.getWorkspaceUi(id);
    const info = await getDataInfoOf(id); // brings the data back from the disk
    await saveAnalysis();
    const state = useAppStore.getState();
    if (state.workspaceId) left.set(state.workspaceId, { state, mapTab: useUiStore.getState().mapActiveTab });
    left.delete(id);
    if (ui.page) pages.set(id, ui.page);
    const page = info.loaded ? (pages.get(id) ?? "/") : "/";
    const analysis = before?.state ?? start ?? { ...analysisFrom(ui.app), saves: ui.saves };
    show(id, analysis, info, () => {
      if (before) useUiStore.setState({ mapActiveTab: before.mapTab });
      navigate(page, { replace: true });
    });
  } finally {
    useWorkspaceStore.setState({ opening: null });
  }
}

/** The user chose it, from its cube, its tab or a message. */
export async function openWorkspace(id: string, navigate: NavigateFunction): Promise<void> {
  await switchTo(id, navigate);
  await compared; // the one that is on screen already may be about to change
  if (id === current()) useUiStore.setState({ start: false });
}

/** The peak table and the options that an empty workspace was given. */
const given = new Map<string, Partial<AppState>>();

/** The server has put this window into another session: the first one ever, or because the old one is gone. */
export function sessionReplaced(id: string, lost: boolean): void {
  useWorkspaceStore.setState((s) => ({ created: [...s.created, id] }));
  given.set(id, fitOptions(useAppStore.getState()));
  if (!lost) {
    useAppStore.setState({ workspaceId: id });
    return;
  }
  const { workspaceId: old, ...state } = useAppStore.getState();
  const hadFile = queryClient.getQueryData<DataInfoResponse>(["data", "info"])?.loaded;
  if (old) forget(old);
  // What the page remembers of the old file (background applied, crop, sample point) is not true any
  // more. The peak table and the fit options stay.
  show(id, freshAnalysis({ ...state, workspaceId: id }), { loaded: false });
  if (hadFile) {
    toast.warning("Nitida's engine was restarted and the loaded file is gone", {
      id: "session-lost",
      description: "Load the file again. Your peaks, limits and fit options are still here.",
      duration: 15_000,
    });
  }
}

// ---------------------------------------------------------------- new, close, copy, delete

/** An empty workspace with the same peak table and options. One is enough: it is used again. */
async function showEmpty(navigate: NavigateFunction): Promise<void> {
  const { workspaces } = await refreshList();
  const isEmpty = (id: string | null) => !workspaces.some((w) => w.id === id);
  if (isEmpty(current())) return navigate("/");
  let id = useWorkspaceStore.getState().created.find(isEmpty);
  if (!id) {
    const made = (await server.createWorkspace()).id;
    useWorkspaceStore.setState((s) => ({ created: [...s.created, made] }));
    id = made;
  }
  const now = useAppStore.getState();
  const before = left.get(id);
  // Used again, it takes the table of now, unless the user has changed the one it was given.
  if (!before || FIT_KEYS.every((key) => before.state[key] === given.get(id)?.[key])) {
    given.set(id, fitOptions(now));
    if (before) left.set(id, { ...before, state: { ...before.state, ...fitOptions(now) } });
  }
  await switchTo(id, navigate, freshAnalysis(now));
}

/** `file` is loaded into it. */
export async function newWorkspace(navigate: NavigateFunction, file: File | null = null): Promise<void> {
  await showEmpty(navigate);
  useWorkspaceStore.setState({ dropped: file });
  useUiStore.setState({ start: false });
}

const isBusy = () => useWorkspaceStore.getState().opening !== null || useWorkspaceStore.getState().loading;

/** Put the workspace of the tab beside it on the screen. It stays when there is none that can be opened. */
async function giveWay(id: string, navigate: NavigateFunction): Promise<void> {
  const tabs = openTabs(useWorkspaceStore.getState(), (await queryClient.ensureQueryData(listQuery)).workspaces, id);
  const at = tabs.indexOf(id);
  const next = tabs[at + 1] ?? tabs[at - 1];
  if (next) await switchTo(next, navigate).catch(() => undefined);
}

/** The analysis stays, saved as it is: after the last tab it is even still behind the start page. An empty
 *  workspace is used again by the next new one. */
export async function closeTab(id: string, navigate: NavigateFunction): Promise<void> {
  if (id === current()) {
    if (isBusy()) return;
    await giveWay(id, navigate);
    if (id === current()) {
      await saveAnalysis();
      useUiStore.setState({ start: true });
    }
  }
  removeTab(id);
  const workspace = (await refreshList()).workspaces.find((w) => w.id === id);
  if (!workspace) return;
  toast(workspace.error ? `“${workspace.name}” is still among the workspaces` : `“${workspace.name}” is saved`, {
    description: workspace.error ?? (workspace.job ? "Its map analysis goes on." : undefined),
    action: { label: "Open again", onClick: () => void openWorkspace(id, navigate) },
    duration: 8_000,
  });
}

export async function deleteWorkspace(id: string, navigate: NavigateFunction): Promise<void> {
  if (id === current()) {
    if (isBusy()) return;
    await giveWay(id, navigate);
    if (id === current()) await showEmpty(navigate);
  }
  await server.deleteWorkspace(id);
  left.delete(id);
  forget(id);
  await refreshList();
}

export async function duplicateWorkspace(id: string): Promise<void> {
  if (id === current()) await saveAnalysis();
  await server.duplicateWorkspace(id);
  await refreshList();
}

export async function renameWorkspace(id: string, name: string): Promise<void> {
  await server.renameWorkspace(id, name.trim());
  await refreshList();
}

/** What this window knows about the old file goes; the peak table and the options stay. */
function forgetFile(): void {
  useAppStore.getState().resetPipeline();
  firstMapTab();
  resetDatasetQueries(queryClient);
}

/**
 * A file never comes in over another one: it gets a workspace of its own, and a tab only when it could be
 * read. `load` sends the file to the given session, or to the one on screen: an empty workspace, or the
 * only one of a shared server.
 */
export async function loadIntoWorkspace(
  load: (session?: string) => Promise<UploadResponse>,
  navigate: NavigateFunction,
): Promise<UploadResponse> {
  // Dropped while another one is on its way to the screen: that one first, then the file.
  while (useWorkspaceStore.getState().opening) {
    await new Promise<void>((changed) => {
      const stop = useWorkspaceStore.subscribe(() => { stop(); changed(); });
    });
  }
  useWorkspaceStore.setState({ loading: true });
  let own: string | undefined;
  let response: UploadResponse;
  try {
    const { workspaces } = await refreshList();
    if (workspaces.some((w) => w.id === current())) own = (await server.createWorkspace()).id;
    response = await load(own);
  } catch (e) {
    // Without a workspace of its own a file that cannot be read takes the old one with it.
    if (!own && axios.isAxiosError(e) && e.response?.status === 400) forgetFile();
    throw e;
  } finally {
    useWorkspaceStore.setState({ loading: false });
  }
  if (own) {
    await switchTo(own, navigate, freshAnalysis(useAppStore.getState()));
    addTab(own); // also while the user is looking at the start page
  } else {
    forgetFile();
  }
  await refreshList();
  return response;
}
