import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useLocation, useNavigate } from "react-router-dom";
import { AlertTriangle, Boxes, Loader2, Plus, X } from "lucide-react";
import { toast } from "sonner";

import { getMapOutcome, type Workspace, type WorkspaceList } from "@/api/workspaces";
import { cn } from "@/lib/utils";
import { closeTab, keepSaved, listQuery, newWorkspace, openWorkspace, saveSoon } from "@/lib/workspaces";
import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { addTab, openTabs, useWorkspaceStore } from "@/store/workspaceStore";
import { RenameField } from "./RenameField";

/** Says how a map analysis ended in a workspace that is not on screen. Its tab may be closed. */
function useEndOfMaps(list: WorkspaceList | undefined, onScreen: string | null) {
  const navigate = useNavigate();
  const running = useRef(new Set<string>());
  useEffect(() => {
    const announce = async ({ id, name }: Workspace) => {
      // The results of an earlier run are still there when this one failed: ask.
      const { status, message } = await getMapOutcome(id);
      const options = {
        action: { label: "Open", onClick: () => void openWorkspace(id, navigate) }, duration: 15_000,
      };
      if (status === "completed") toast.success(`“${name}”: map analysis completed`, options);
      if (status === "error") {
        toast.error(`“${name}”: the map analysis failed`, { ...options, description: message ?? undefined });
      }
    };
    if (!list) return;
    for (const w of list.workspaces) {
      if (!w.job && w.id !== onScreen && running.current.has(w.id)) announce(w).catch(() => undefined);
    }
    running.current = new Set(list.workspaces.filter((w) => w.job).map((w) => w.id));
  }, [list, onScreen, navigate]);
}

/** Without room a long name loses its middle: "map1", "map2" and "(copy)" are at the end. */
function TabName({ name }: { name: string }) {
  const letters = Array.from(name);
  const cut = letters.length > 16 ? letters.length - 8 : letters.length;
  return (
    <span className="flex min-w-0 whitespace-pre">
      <span className="overflow-hidden text-ellipsis">{letters.slice(0, cut).join("")}</span>
      <span className="shrink-0">{letters.slice(cut).join("")}</span>
    </span>
  );
}

/** The analyses opened since the program was started, one tab each. A shared server keeps none: there is
 *  nothing to show then. */
export function WorkspaceTabs() {
  const navigate = useNavigate();
  const active = useAppStore((s) => s.workspaceId);
  const start = useUiStore((s) => s.start);
  const onScreen = start ? null : active;
  const { tabs, created, opening, loading } = useWorkspaceStore();
  const [renaming, setRenaming] = useState<string | null>(null);
  const { data: list } = useQuery({
    ...listQuery,
    // Without an answer the engine is still starting.
    refetchInterval: ({ state: { data } }) =>
      !data ? 2_000 : data.workspaces.some((w) => w.job) ? 1_000 : 30_000,
  });
  useEndOfMaps(list, onScreen);
  useLayoutEffect(() => { if (onScreen) addTab(onScreen); }, [onScreen]);

  const enabled = !!list?.enabled;
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `navigate` is another function on every page
  useEffect(() => (enabled ? keepSaved(navigate) : undefined), [enabled]);
  const { pathname } = useLocation();
  useEffect(() => { if (enabled) saveSoon(); }, [enabled, pathname]);      // the page belongs to it

  const strip = useRef<HTMLDivElement>(null);
  const activeTab = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!strip.current || typeof ResizeObserver === "undefined") return;
    // At once, and whenever there is less room: a scroll bar of the page takes some as well.
    const observer = new ResizeObserver(() => activeTab.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" }));
    observer.observe(strip.current);
    return () => observer.disconnect();
  }, [active, enabled]);

  const notSaved = list?.error ? <span className="chip err" title={list.error}>Not saved</span> : null;
  if (!enabled) return <div className="ws-tabs">{notSaved}</div>;

  const saved = new Map(list!.workspaces.map((w) => [w.id, w]));
  const busy = loading || opening !== null;
  const wait = loading ? "Wait until the file is loaded" : undefined;

  return (
    <div className="ws-tabs">
      {saved.size > 0 && (
        <button type="button" className={cn("ws-all", start && "active")} aria-pressed={start}
          title="All saved workspaces: open, rename, copy, delete"
          onClick={() => useUiStore.setState({ start: !start || !tabs.includes(active!) /* nothing to go back to */ })}>
          <Boxes className="h-4 w-4" /> Workspaces
        </button>
      )}
      <div ref={strip} className="ws-scroll" role="tablist" aria-label="Open workspaces">
        {openTabs({ tabs, created }, list!.workspaces, active).map((id) => {
          const workspace = saved.get(id);
          const name = workspace?.name ?? "New workspace";
          if (workspace && renaming === id) {
            return (
              <RenameField key={id} workspace={workspace} onDone={() => setRenaming(null)} className="h-8 w-48 shrink-0" />
            );
          }
          return (
            <div key={id} ref={id === active ? activeTab : undefined} className={cn("ws-tab", id === onScreen && "active")}
              onAuxClick={(e) => { if (e.button === 1) void closeTab(id, navigate); }}>
              {/* Not `disabled`: the second click of a double click would be lost while the first one opens it. */}
              <button type="button" role="tab" aria-selected={id === onScreen} aria-disabled={busy}
                title={wait ?? workspace?.error ?? (workspace ? `${name}\nDouble-click to rename` : name)}
                onClick={() => void openWorkspace(id, navigate)} onDoubleClick={() => setRenaming(id)}>
                {opening === id && <Loader2 className="h-3 w-3 shrink-0 animate-spin" />}
                {workspace?.error && <AlertTriangle className="h-3 w-3 shrink-0 text-destructive" />}
                <TabName name={name} />
                {workspace?.job && <span className="num">{Math.round(workspace.job.progress * 100)}%</span>}
              </button>
              <button type="button" className="ws-close" aria-label={`Close ${name}`} disabled={busy}
                title={wait ?? `Close the tab${workspace ? ". The analysis stays saved." : ""}`}
                onClick={() => void closeTab(id, navigate)}>
                <X className="h-3 w-3" />
              </button>
            </div>
          );
        })}
      </div>
      <button type="button" className="btn icon sm ghost" aria-label="New workspace" title={wait ?? "New workspace"}
        disabled={busy} onClick={() => void newWorkspace(navigate)}>
        <Plus className="h-4 w-4" />
      </button>
      {notSaved}
    </div>
  );
}
