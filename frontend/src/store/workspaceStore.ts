/* The tabs. What is in a workspace is known by the server; the one on screen is `workspaceId` in the app store. */
import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

interface WorkspaceState {
  /** Ids of the workspaces opened since the program was started, in order. Some may be gone: see `openTabs`. */
  tabs: string[];
  /** New ones of this run: the server lists a workspace only once it has a file. */
  created: string[];
  /** This one is on its way to the screen. */
  opening: string | null;
  /** A file is being loaded: the workspace on screen cannot be left. */
  loading: boolean;
  /** A file for the workspace that opens now: its Data page loads it. */
  dropped: File | null;
}

export const useWorkspaceStore = create<WorkspaceState>()(
  persist((): WorkspaceState => ({ tabs: [], created: [], opening: null, loading: false, dropped: null }), {
    name: "nitida.workspaces",
    version: 1,
    storage: createJSONStorage(() => sessionStorage),       // it is empty at every start of the program
    partialize: ({ tabs }) => ({ tabs }),
  }),
);

/** Without empty workspaces from before a reload of the page: the server may have forgotten them. */
export const openTabs = (
  { tabs, created }: Pick<WorkspaceState, "tabs" | "created">, saved: { id: string }[] = [], active: string | null = null,
) => tabs.filter((id) => id === active || created.includes(id) || saved.some((w) => w.id === id));

export const addTab = (id: string) =>
  useWorkspaceStore.setState((s) => (s.tabs.includes(id) ? {} : { tabs: [...s.tabs, id] }));

const without = (ids: string[], gone: string) => ids.filter((id) => id !== gone);
export const removeTab = (id: string) => useWorkspaceStore.setState((s) => ({ tabs: without(s.tabs, id) }));
/** Deleted, or not known to the server any more. */
export const forget = (id: string) =>
  useWorkspaceStore.setState((s) => ({ tabs: without(s.tabs, id), created: without(s.created, id) }));
