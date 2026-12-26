import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useDropzone } from "react-dropzone";
import { useNavigate } from "react-router-dom";

import { Input } from "@/components/ui/input";
import { PageHead } from "@/components/ui/PageHead";
import { DataCube } from "@/components/workspaces/DataCube";
import { WorkspaceCube } from "@/components/workspaces/WorkspaceCube";
import { listQuery, newWorkspace } from "@/lib/workspaces";
import { useUiStore } from "@/store/uiStore";
import { useWorkspaceStore } from "@/store/workspaceStore";
import { formatBytes } from "@/utils/format";

const MUCH = 5 * 1024 ** 3;

/** Every saved analysis as a cube. The first page after the title, for whoever has one. */
export function StartPage() {
  const navigate = useNavigate();
  const busy = useWorkspaceStore((s) => s.opening !== null || s.loading);
  const [search, setSearch] = useState("");
  const { data: list } = useQuery({ ...listQuery, staleTime: 0 });
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    noClick: true, noKeyboard: true, disabled: busy,
    onDrop: ([file]) => file && void newWorkspace(navigate, file),
  });

  const nothing = !!list && !(list.enabled && list.workspaces.length);
  useEffect(() => {
    if (nothing) useUiStore.setState({ start: false });
  }, [nothing]);
  if (!list || nothing) return <main className="start-main" />;

  const many = list.workspaces.length > 8;
  const word = many ? search.trim().toLowerCase() : "";     // the field may just have gone, with the ninth one
  const found = list.workspaces.filter((w) => `${w.name} ${w.file ?? ""}`.toLowerCase().includes(word));

  return (
    <main {...getRootProps({ className: "start-main", role: "main" })}>
      <input {...getInputProps()} />
      <div className="page fade-in-brand">
        <div className="page-aurora" />
        <PageHead
          eyebrow="Workspaces"
          title={isDragActive ? "Drop the file to start a new analysis" : "Go on where you left off"}
          desc="Every analysis is saved here by itself while you work, and stays here when you close its tab."
          actions={many && (
            <Input className="w-64" value={search} onChange={(e) => setSearch(e.target.value)}
              placeholder="Find by name or file" aria-label="Find a workspace" />
          )}
        />
        {list.error && <p className="mb-4 text-sm text-destructive" role="alert">{list.error}</p>}
        <ul className="cubes">
          <li className="cube-tile">
            <button type="button" className="cube-open" aria-label="New analysis" disabled={busy}
              onClick={() => void newWorkspace(navigate)} />
            <DataCube blank />
            <p className="text-sm font-medium">New analysis</p>
            <p className="text-xs text-muted-foreground">or drop a file on this page</p>
          </li>
          {found.map((w) => <WorkspaceCube key={w.id} workspace={w} />)}
        </ul>
        {!found.length && <p className="mt-6 text-center text-sm text-muted-foreground">Nothing with this name.</p>}
        <p className="mt-10 break-all text-center text-xs text-muted-foreground">
          {formatBytes(list.total_size, 1)} in {list.folder}
          {list.total_size > MUCH && ". This is a lot of room on the disk: delete the ones you do not need any more."}
        </p>
      </div>
    </main>
  );
}
