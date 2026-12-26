import { describe, expect, it } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

// The Windows installer hooks are NSIS, and makensis only runs on Windows, so
// CI is the only place the file is ever compiled. These checks are the cheap
// half of that: they catch the mistakes that would silently ship a hook which
// never runs (unregistered, renamed, wrong process name) and the unbalanced
// blocks that would fail the whole windows-latest job. See BUILD.md.

const SRC_TAURI = resolve(dirname(fileURLToPath(import.meta.url)), "../../src-tauri");
const conf = JSON.parse(readFileSync(resolve(SRC_TAURI, "tauri.conf.json"), "utf8"));

describe("Windows NSIS installer hooks", () => {
  it("is registered in tauri.conf.json and the file is there", () => {
    const hooks = conf.bundle?.windows?.nsis?.installerHooks;
    expect(typeof hooks).toBe("string");
    expect(hooks).not.toBe("");
    expect(hooks.endsWith(".nsh")).toBe(true);
    // Tauri resolves the path relative to the tauri dir (it chdir's there
    // before bundling), exactly like "icons/icon.ico" and "entitlements.plist".
    expect(existsSync(resolve(SRC_TAURI, hooks))).toBe(true);
    // The hooks file hardcodes HKCU because it cannot see Tauri's ${defines}
    // at the point it is included.
    expect(conf.bundle.windows.nsis.installMode).toBe("currentUser");
  });

  it("defines the two hooks that run before any file is touched", () => {
    const nsh = readHooks();
    expect(nsh).toMatch(/^\s*!macro\s+NSIS_HOOK_PREINSTALL\s*$/m);
    expect(nsh).toMatch(/^\s*!macro\s+NSIS_HOOK_PREUNINSTALL\s*$/m);
  });

  it("kills the GUI and the sidecar, with the bundled plugin only", () => {
    const nsh = readHooks();
    const killed = [
      ...expand(nsh).matchAll(/nsis_tauri_utils::KillProcess(?:CurrentUser)?\s+"([^"]+)"/g),
    ].map((m) => m[1]);
    // The orphaned sidecar is the whole point: it holds the one-dir DLLs open
    // and makes `File` abort. The GUI is belt-and-braces (Tauri's own
    // CheckIfAppIsRunning handles it three lines later) but has to die first,
    // or it respawns the sidecar we just killed.
    expect(killed).toContain("${MAINBINARYNAME}.exe");
    expect(killed).toContain("nitida-backend.exe");
    // No new plugin, and no taskkill: that would flash a console window.
    expect(code(nsh)).not.toMatch(/taskkill|nsProcess|!addplugindir/i);
  });

  it("keeps its hardcoded names in step with tauri.conf.json", () => {
    const nsh = readHooks();
    // Top-level code in the hooks file runs before Tauri's !defines exist, so
    // the product name is spelled out. A rename that desyncs them makes the
    // cleanup delete nothing (or the wrong key); the compile-time guards in
    // the .nsh catch it too, but only once a Windows build runs.
    expect(define(nsh, "NITIDA_PRODUCTNAME")).toBe(conf.productName);
    expect(define(nsh, "NITIDA_UNINSTKEY")).toBe(
      `Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\${conf.productName}`,
    );
    expect(conf.bundle.resources).toEqual([`${define(nsh, "NITIDA_BACKENDDIR")}/**/*`]);
  });

  it("deletes the engine of the version before, once it was stopped, and nothing else", () => {
    const hook = /!macro NSIS_HOOK_PREINSTALL\n([\s\S]*?)!macroend/.exec(code(readHooks()))![1];
    const steps = hook.split("\n").map((line) => expand(line.trim())).filter(Boolean);
    expect(steps).toEqual([
      '!insertmacro NitidaStopProcesses "inst"',
      'RMDir /r "$INSTDIR\\nitida-backend"',
      "ClearErrors", // the instructions of Tauri that follow must not take it for a failure of theirs
    ]);
    expect(code(readHooks()).match(/\bRMDir\b|\bDelete\b/g)).toEqual(["RMDir"]);
  });

  it("never hardcodes the GUI executable's name", () => {
    // ${MAINBINARYNAME} is the cargo crate name ("nitida"), not productName —
    // tauri.conf.json sets no mainBinaryName and v2 stopped renaming the binary.
    // A hardcoded "Nitida.exe" survives only because nsis_tauri_utils lowercases
    // both sides of the comparison, and it makes the CI marker and any !if guard
    // built on it lie. Inside a macro body the define is in scope, so use it.
    const literals = [
      ...code(readHooks()).matchAll(/"([^"\n]*\.exe)"/g),
    ].map((m) => expand(m[1]));
    expect(literals.length).toBeGreaterThan(0);
    for (const lit of literals) {
      // The sidecar is ours to name; it is not a tauri binary.
      if (lit === "nitida-backend.exe") continue;
      expect(lit).toBe("${MAINBINARYNAME}.exe");
    }
  });

  it("only ever deletes a registry key whose uninstaller is gone", () => {
    const nsh = readHooks();
    expect(nsh).toMatch(/!define\s+MUI_CUSTOMFUNCTION_GUIINIT\s+NitidaDropStaleUninstallKey/);

    const lines = code(nsh).split("\n");
    const deletes = lines.flatMap((line, i) => (/^\s*DeleteRegKey\b/.test(line) ? [{ line, i }] : []));
    expect(deletes.length).toBeGreaterThan(0);
    for (const { line, i } of deletes) {
      // installMode is currentUser, so Tauri writes the key through SHCTX ==
      // HKCU. We run unelevated and must never touch a per-machine entry.
      expect(line).toMatch(/DeleteRegKey\s+HKCU\b/);
      // And it must sit inside the "uninstaller is missing" guard, never as a
      // bare delete that would wipe a healthy installation's entry.
      expect(lines.slice(Math.max(0, i - 3), i).join("\n")).toMatch(
        /\$\{IfNot\}\s+\$\{FileExists\}/,
      );
    }
    expect(nsh).not.toMatch(/DeleteRegKey\s+HKLM\b/);
  });

  it("has balanced blocks (a syntax error here fails the whole Windows build)", () => {
    const src = code(readHooks());
    const n = (re: RegExp) => (src.match(re) ?? []).length;
    expect(n(/^\s*!macro\s/gm)).toBe(n(/^\s*!macroend\s*$/gm));
    expect(n(/^\s*Function\s/gm)).toBe(n(/^\s*FunctionEnd\s*$/gm));
    // ${IfThen} is a one-liner and closes itself; ${If}/${IfNot} do not.
    expect(n(/\$\{If\}|\$\{IfNot\}/g)).toBe(n(/\$\{EndIf\}/g));
    expect(n(/^\s*!if(?:n?def)?\s/gm)).toBe(n(/^\s*!endif\s*$/gm));
  });

  it("jumps only to labels it defines", () => {
    const src = code(readHooks());
    const defined = new Set(
      [...src.matchAll(/^\s*([A-Za-z_][\w$${}]*):\s*$/gm)].map((m) => m[1]),
    );
    const targets = [
      ...[...src.matchAll(/^\s*Goto\s+(\S+)\s*$/gm)].map((m) => m[1]),
      // MessageBox jumps: `... IDOK <label> IDCANCEL <label>`
      ...[...src.matchAll(/\bID(?:OK|CANCEL|YES|NO|RETRY|ABORT|IGNORE)\s+([A-Za-z_]\S*)/g)].map(
        (m) => m[1],
      ),
    ];
    expect(targets.length).toBeGreaterThan(0);
    for (const t of targets) expect(defined).toContain(t);
  });

  it("never lets a StrCpy read and write the same variable", () => {
    // NSIS clears the destination before evaluating the source, so
    // `StrCpy $0 $0 "" 1` is not the safe trim idiom it looks like.
    const src = code(readHooks());
    const selfCopies = [...src.matchAll(/^\s*StrCpy\s+(\$\w+)\s+(\$\w+)/gm)].filter(
      (m) => m[1] === m[2],
    );
    expect(selfCopies.map((m) => m[0].trim())).toEqual([]);
  });
});

function readHooks(): string {
  return readFileSync(resolve(SRC_TAURI, conf.bundle.windows.nsis.installerHooks), "utf8");
}

// Structural counts must not trip over prose: the header comment quotes NSIS
// snippets like `${If}` and `!macro` on purpose.
function code(nsh: string): string {
  return nsh
    .split("\n")
    .map((line) => (/^\s*;/.test(line) ? "" : line.replace(/\s;.*$/, "")))
    .join("\n");
}

function define(nsh: string, name: string): string | undefined {
  const raw = new RegExp(`^\\s*!define\\s+${name}\\s+"([^"]*)"`, "m").exec(nsh)?.[1];
  return raw === undefined ? undefined : expand(raw);
}

// The .nsh refers to its own !defines as ${NAME}; resolve them so the
// assertions compare the values NSIS will actually emit. Only names the file
// defines itself are substituted — Tauri's own ${defines} are left alone.
function expand(text: string): string {
  const table = new Map(
    [...readHooks().matchAll(/^\s*!define\s+(NITIDA_\w+)\s+"([^"]*)"/gm)].map((m) => [
      m[1],
      m[2],
    ]),
  );
  let out = text;
  for (let pass = 0; pass < 4 && /\$\{NITIDA_\w+\}/.test(out); pass += 1) {
    out = out.replace(/\$\{(NITIDA_\w+)\}/g, (whole, name) => table.get(name) ?? whole);
  }
  return out;
}
