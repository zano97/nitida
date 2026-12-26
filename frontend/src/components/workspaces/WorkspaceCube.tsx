import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, Copy, Loader2, MoreHorizontal, Pencil, Trash2 } from "lucide-react";

import type { Workspace } from "@/api/workspaces";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { deleteWorkspace, duplicateWorkspace, openWorkspace } from "@/lib/workspaces";
import { useWorkspaceStore } from "@/store/workspaceStore";
import { formatBytes, formatWhen } from "@/utils/format";
import { DataCube } from "./DataCube";
import { RenameField } from "./RenameField";

const count = (n: number, one: string, many: string) => `${n.toLocaleString()} ${n === 1 ? one : many}`;

function contents({ grid, num_spectra }: Workspace): string {
  if (grid) return `${grid[0]} × ${grid[1]} map`;
  return num_spectra ? count(num_spectra, "spectrum", "spectra") : "";     // not known when it is unreadable
}

/** How far the analysis is. */
function done(w: Workspace): string {
  const peaks = count(w.num_peaks, "peak", "peaks");
  if (w.job) return `fitting, ${Math.round(w.job.progress * 100)}%`;
  if (w.has_map) return `${peaks} mapped`;
  if (w.has_fit) return `${peaks} fitted`;
  return [w.has_background && "background", w.has_crop && "crop"].filter(Boolean).join(", ");
}

/** One saved analysis on the start page. */
export function WorkspaceCube({ workspace: w }: { workspace: Workspace }) {
  const navigate = useNavigate();
  const { opening, loading, tabs } = useWorkspaceStore();
  const [renaming, setRenaming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  /** It can take seconds while a large file is being saved. */
  const [going, setGoing] = useState(false);
  /** While the menu is closing it still holds the keyboard: the name to type would lose it at once. */
  const afterMenu = useRef<() => void>();
  const busy = opening !== null || loading;
  const unreadable = !!w.error && !w.loaded;
  const facts = [contents(w), done(w)].filter(Boolean).join(" · ");
  const file = w.file && w.file !== w.name && w.named_by_user ? w.file : null;
  const open = tabs.includes(w.id);

  if (deleting) {
    return (
      <li className="cube-tile" role="alert">
        <p className="my-auto text-sm">
          Delete <strong className="font-medium [overflow-wrap:anywhere]">{w.name}</strong>?<br />
          Its peaks, fit, map and multivariate results are lost. Your data file stays where it is.
        </p>
        <div className="flex gap-2">
          <Button size="sm" variant="outline" autoFocus disabled={going} onClick={() => setDeleting(false)}>Keep it</Button>
          <Button size="sm" variant="destructive" disabled={busy || going} onClick={() => {
            setGoing(true);
            void deleteWorkspace(w.id, navigate).finally(() => setGoing(false));
          }}>
            {going ? "Deleting…" : "Delete"}
          </Button>
        </div>
      </li>
    );
  }

  return (
    <li className="cube-tile">
      <button type="button" className="cube-open" aria-label={`Open ${w.name}`} aria-current={open || undefined}
        title={[w.name, w.file, w.size && formatBytes(w.size, 1), open && "Open in a tab"].filter(Boolean).join("\n")}
        disabled={busy || unreadable} onClick={() => void openWorkspace(w.id, navigate)} />
      <DataCube preview={unreadable ? null : w.preview} progress={w.job?.progress} />
      {opening === w.id && <Loader2 className="cube-busy animate-spin" />}
      {renaming ? (
        <RenameField workspace={w} onDone={() => setRenaming(false)} className="relative h-8 text-center" />
      ) : (
        <p className="line-clamp-2 text-sm font-medium [overflow-wrap:anywhere]">{w.name}</p>
      )}
      {file && <p className="w-full truncate text-xs text-muted-foreground">{file}</p>}
      {facts && <p className="text-xs text-muted-foreground">{facts}</p>}
      {w.has_multivariate && <p className="text-xs text-muted-foreground">multivariate results</p>}
      <p className="text-xs text-muted-foreground">{formatWhen(w.modified)}</p>
      {w.error && (
        <p className="text-xs text-destructive"><AlertTriangle className="mr-1 inline h-3 w-3" />{w.error}</p>
      )}
      <DropdownMenu>
        <DropdownMenuTrigger className="btn icon sm ghost cube-menu" aria-label={`Rename, copy or delete ${w.name}`}>
          <MoreHorizontal className="h-4 w-4" />
        </DropdownMenuTrigger>
        <DropdownMenuContent onCloseAutoFocus={(e) => {
          if (afterMenu.current) e.preventDefault();
          afterMenu.current?.();
          afterMenu.current = undefined;
        }}>
          <DropdownMenuItem disabled={unreadable} onSelect={() => { afterMenu.current = () => setRenaming(true); }}>
            <Pencil /> Rename
          </DropdownMenuItem>
          <DropdownMenuItem disabled={unreadable} onSelect={() => void duplicateWorkspace(w.id)}>
            <Copy /> Make a copy
          </DropdownMenuItem>
          <DropdownMenuItem className="text-destructive" onSelect={() => { afterMenu.current = () => setDeleting(true); }}>
            <Trash2 /> Delete…
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </li>
  );
}
