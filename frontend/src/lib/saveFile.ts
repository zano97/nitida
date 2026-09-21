/* The ONE way the app hands a file to the user.
 *
 * Inside the Tauri desktop app a plain `<a download>` + blob URL only works on
 * Windows (WebView2). On macOS (WKWebView) and Linux (WebKitGTK) the webview
 * cancels the download navigation unless the host registers a download handler,
 * so the click is a silent no-op — no file, no error. Every export therefore goes
 * through the native Save dialog (plugin-dialog) + a direct write (plugin-fs).
 * The dialog adds the chosen path to the fs scope at runtime, which is why the
 * capability file only needs `dialog:allow-save` + `fs:allow-write-file`.
 *
 * The file is written to EXACTLY the path the dialog returned. Windows and macOS
 * append the filter's extension to a bare name; the GTK dialog on Linux does not,
 * so a user who retypes "sample3" gets "sample3" — the suggested name always carries
 * the extension, so accepting or editing it keeps it. Writing anywhere else would
 * need a write scope wider than the one path the user approved, plus an overwrite
 * prompt of our own; not worth it for that corner.
 *
 * Outside Tauri (vite dev / plain browser build) it falls back to the anchor
 * download, which browsers handle natively.
 *
 * Do not add a second helper — import `saveBlob` (or `saveText`) from here.
 */

export interface SaveFilter {
  name: string;
  extensions: string[];
}

export type SaveResult = "saved" | "cancelled";

/** What went wrong when the write failed — "io" means "we could not tell". */
export type SaveErrorKind = "in-use" | "denied" | "no-space" | "io";

/** A failed write, with the little the OS tells us kept machine-readable. */
export class SaveFileError extends Error {
  readonly kind: SaveErrorKind;
  readonly path: string;
  readonly osError: number | null;

  constructor(message: string, kind: SaveErrorKind, path: string, osError: number | null) {
    super(message);
    this.name = "SaveFileError";
    this.kind = kind;
    this.path = path;
    this.osError = osError;
  }
}

/**
 * What the OS actually said, turned into a cause we can name.
 *
 * tauri-plugin-fs serialises its Rust `Error::Io` with `#[error("{0}")]`, so the
 * promise rejects with a bare STRING whose only machine-readable part is Rust's
 * `(os error N)` suffix — the human half is whatever FormatMessageW produced in the
 * user's language, so matching English words would both miss and misfire.
 *
 * N alone is not enough either: the SAME number means different things per OS
 * (32 is a Windows sharing violation but EPIPE on macOS/Linux), so the path decides
 * which table to read. The path comes from our own Save dialog, so "C:\…" or a
 * "\\server\share" UNC prefix is a reliable discriminator and needs no plugin.
 * Anything we cannot place stays "io" and keeps the original wording.
 */
export function classifyWriteError(
  path: string,
  reason: string,
): { kind: SaveErrorKind; osError: number | null } {
  const match = /\(os error (\d+)\)/.exec(reason);
  if (!match) return { kind: "io", osError: null };
  const osError = Number(match[1]);

  const windows = /^[A-Za-z]:[\\/]/.test(path) || path.startsWith("\\\\");
  if (windows) {
    // ERROR_SHARING_VIOLATION / ERROR_LOCK_VIOLATION — the file is open elsewhere.
    if (osError === 32 || osError === 33) return { kind: "in-use", osError };
    if (osError === 5) return { kind: "denied", osError };          // ERROR_ACCESS_DENIED
    if (osError === 112) return { kind: "no-space", osError };      // ERROR_DISK_FULL
    return { kind: "io", osError };
  }
  if (osError === 13 || osError === 1) return { kind: "denied", osError };  // EACCES / EPERM
  if (osError === 28) return { kind: "no-space", osError };                 // ENOSPC
  return { kind: "io", osError };
}

function baseName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

/** The toast text. Every classified case keeps the OS's own words as a suffix, so
 *  nothing is swallowed and an unexpected errno is still reported verbatim. */
function writeErrorMessage(kind: SaveErrorKind, path: string, reason: string): string {
  const name = baseName(path);
  switch (kind) {
    case "in-use":
      return `Could not save ${name}: the file is open in another program — usually Excel. `
        + `Close it there, or save under a different name. (${path}: ${reason})`;
    case "denied":
      return `Could not save ${name}: this folder does not allow writing. `
        + `Choose another folder, e.g. Documents. (${path}: ${reason})`;
    case "no-space":
      return `Could not save ${name}: the disk is full. `
        + `Free some space or pick another drive. (${path}: ${reason})`;
    default:
      return `Could not write ${path}: ${reason}`;
  }
}

/** Same detection as src/api/client.ts. Evaluated per call so tests can toggle it. */
function isTauri(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

const FILTER_NAMES: Record<string, string> = {
  png: "PNG image",
  svg: "SVG vector image",
  html: "HTML page",
  csv: "CSV table",
  xlsx: "Excel workbook",
  json: "JSON file",
  txt: "Text file",
};

/** Lower-cased extension of the name the app suggested ("fit.PNG" → "png"), or null. */
function suggestedExtension(filename: string): string | null {
  const dot = filename.lastIndexOf(".");
  if (dot <= 0 || dot === filename.length - 1) return null;
  const ext = filename.slice(dot + 1).toLowerCase();
  return /^[a-z0-9]+$/.test(ext) ? ext : null;
}

/** Save-dialog filter derived from the file extension (none → no filter). */
export function filtersFromFilename(filename: string): SaveFilter[] {
  const ext = suggestedExtension(filename);
  if (!ext) return [];
  return [{ name: FILTER_NAMES[ext] ?? `${ext.toUpperCase()} file`, extensions: [ext] }];
}

/** Characters no desktop OS accepts in a file name (Windows is the strict one). */
function sanitizeFilename(filename: string): string {
  const cleaned = filename.replace(/[<>:"/\\|?*\x00-\x1f]/g, "_").trim();
  return cleaned || "download";
}

function blobBytes(blob: Blob): Promise<Uint8Array> {
  if (typeof blob.arrayBuffer === "function") {
    return blob.arrayBuffer().then((buf) => new Uint8Array(buf));
  }
  // Older engines without Blob.arrayBuffer().
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(new Uint8Array(reader.result as ArrayBuffer));
    reader.onerror = () => reject(reader.error ?? new Error("could not read the data"));
    reader.readAsArrayBuffer(blob);
  });
}

/**
 * Save `blob` as `filename`.
 *
 * Resolves to "cancelled" when the user dismisses the native dialog — callers must
 * treat that as a no-op (no error toast). Rejects only on a real failure (dialog or
 * write error), with a readable message.
 */
export async function saveBlob(
  blob: Blob,
  filename: string,
  filters?: SaveFilter[],
): Promise<SaveResult> {
  const safeName = sanitizeFilename(filename);

  if (isTauri()) {
    // Lazy imports: the plugins only exist inside the desktop shell.
    const [{ save }, { writeFile }] = await Promise.all([
      import("@tauri-apps/plugin-dialog"),
      import("@tauri-apps/plugin-fs"),
    ]);
    const path = await save({
      defaultPath: safeName,
      filters: filters ?? filtersFromFilename(safeName),
    });
    if (!path) return "cancelled";
    try {
      await writeFile(path, await blobBytes(blob));
    } catch (err) {
      // plugin-fs rejects with a bare string, so `err instanceof Error` is usually
      // false here — String(err) IS the message.
      const reason = err instanceof Error ? err.message : String(err);
      const { kind, osError } = classifyWriteError(path, reason);
      throw new SaveFileError(writeErrorMessage(kind, path, reason), kind, path, osError);
    }
    return "saved";
  }

  // Browser / vite dev fallback.
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = safeName;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoking synchronously can abort the download in some browsers.
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return "saved";
}

/** Convenience wrapper for text payloads (CSV, JSON, …). */
export function saveText(
  text: string,
  filename: string,
  mime = "text/plain;charset=utf-8",
  filters?: SaveFilter[],
): Promise<SaveResult> {
  return saveBlob(new Blob([text], { type: mime }), filename, filters);
}
