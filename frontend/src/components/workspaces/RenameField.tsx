import { Input } from "@/components/ui/input";
import type { Workspace } from "@/api/workspaces";
import { renameWorkspace } from "@/lib/workspaces";

/** Enter or a click elsewhere saves the name, Esc keeps the old one. */
export function RenameField({ workspace, onDone, className }: {
  workspace: Workspace;
  onDone: () => void;
  className?: string;
}) {
  return (
    <Input
      autoFocus
      data-rename
      className={className}
      defaultValue={workspace.name}
      placeholder={workspace.file ?? undefined}
      maxLength={80}
      aria-label="Name of the workspace"
      onFocus={(e) => e.target.select()}
      onKeyDown={(e) => {
        if (e.key === "Escape") e.currentTarget.value = workspace.name;
        if (e.key === "Escape" || e.key === "Enter") e.currentTarget.blur();
      }}
      onBlur={(e) => {
        onDone();
        if (e.target.value !== workspace.name) void renameWorkspace(workspace.id, e.target.value);
      }}
    />
  );
}
