// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const save = vi.fn();
const writeFile = vi.fn();
vi.mock("@tauri-apps/plugin-dialog", () => ({ save: (...a: unknown[]) => save(...a) }));
vi.mock("@tauri-apps/plugin-fs", () => ({ writeFile: (...a: unknown[]) => writeFile(...a) }));

import {
  filtersFromFilename,
  saveBlob,
  saveText,
} from "./saveFile";

const BYTES = [137, 80, 78, 71, 1, 2, 3];
const pngBlob = () => new Blob([new Uint8Array(BYTES)], { type: "image/png" });

function setTauri(on: boolean) {
  if (on) (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
  else delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
}

// Real webview identities. jsdom derives its own from process.platform, so every
// Tauri test pins one explicitly — the suite must behave the same on a Linux CI.
const UA = {
  mac: {
    userAgent:
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko)",
    platform: "MacIntel",
  },
  windows: {
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Edg/126.0.0.0",
    platform: "Win32",
  },
  linux: {
    userAgent:
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    platform: "Linux x86_64",
  },
} as const;

function setPlatform(os: keyof typeof UA) {
  vi.spyOn(window.navigator, "userAgent", "get").mockReturnValue(UA[os].userAgent);
  vi.spyOn(window.navigator, "platform", "get").mockReturnValue(UA[os].platform);
}

beforeEach(() => {
  save.mockReset();
  writeFile.mockReset();
});
afterEach(() => {
  setTauri(false);
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("filtersFromFilename", () => {
  it("names the known export types and falls back for unknown ones", () => {
    expect(filtersFromFilename("nitida_fit.png")).toEqual([{ name: "PNG image", extensions: ["png"] }]);
    expect(filtersFromFilename("map.XLSX")).toEqual([{ name: "Excel workbook", extensions: ["xlsx"] }]);
    expect(filtersFromFilename("a.b.dat")).toEqual([{ name: "DAT file", extensions: ["dat"] }]);
    expect(filtersFromFilename("noext")).toEqual([]);
    expect(filtersFromFilename(".hidden")).toEqual([]);
  });
});

describe("saveBlob inside Tauri", () => {
  beforeEach(() => {
    setTauri(true);
    setPlatform("mac");
  });

  it("opens the native dialog and writes the exact bytes to the chosen path", async () => {
    save.mockResolvedValue("/tmp/out/x.png");
    writeFile.mockResolvedValue(undefined);

    await expect(saveBlob(pngBlob(), "nitida_fit.png")).resolves.toBe("saved");

    expect(save).toHaveBeenCalledWith({
      defaultPath: "nitida_fit.png",
      filters: [{ name: "PNG image", extensions: ["png"] }],
    });
    expect(writeFile).toHaveBeenCalledTimes(1);
    const [path, data] = writeFile.mock.calls[0];
    expect(path).toBe("/tmp/out/x.png");
    expect(data).toBeInstanceOf(Uint8Array);
    expect(Array.from(data as Uint8Array)).toEqual(BYTES);
  });

  it("returns 'cancelled' and writes nothing when the dialog is dismissed", async () => {
    save.mockResolvedValue(null);
    await expect(saveBlob(pngBlob(), "nitida_fit.png")).resolves.toBe("cancelled");
    expect(writeFile).not.toHaveBeenCalled();
  });

  it("passes caller-supplied filters through and sanitises the default name", async () => {
    save.mockResolvedValue(null);
    const filters = [{ name: "Tables", extensions: ["csv", "tsv"] }];
    await saveBlob(pngBlob(), "I_D/I_G: map?.csv", filters);
    expect(save).toHaveBeenCalledWith({ defaultPath: "I_D_I_G_ map_.csv", filters });
  });

  it("rejects with a readable message when the write fails", async () => {
    save.mockResolvedValue("C:\\locked\\x.png");
    writeFile.mockRejectedValue(new Error("permission denied"));
    await expect(saveBlob(pngBlob(), "x.png")).rejects.toThrow(/Could not write C:\\locked\\x\.png: permission denied/);
  });

  it("never falls back to the anchor download", async () => {
    save.mockResolvedValue(null);
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    await saveBlob(pngBlob(), "x.png");
    expect(click).not.toHaveBeenCalled();
  });
});

describe("saveBlob inside Tauri writes EXACTLY the path the dialog returned, on every OS", () => {
  // GTK (Linux) returns a bare name when the user retypes one. We do not second-guess it:
  // writing anywhere else would need a wider fs scope and an overwrite prompt of our own.
  beforeEach(() => setTauri(true));

  it.each(["mac", "windows", "linux"] as const)(
    "%s: a bare name is written exactly as returned, in a single two-argument call",
    async (os) => {
      setPlatform(os);
      save.mockResolvedValue("/Users/u/my.project/sample3");
      writeFile.mockResolvedValue(undefined);

      await expect(saveBlob(pngBlob(), "nitida_fit.png")).resolves.toBe("saved");

      expect(writeFile).toHaveBeenCalledTimes(1);
      expect(writeFile.mock.calls[0]).toHaveLength(2);
      expect(writeFile.mock.calls[0][0]).toBe("/Users/u/my.project/sample3");
      expect(Array.from(writeFile.mock.calls[0][1] as Uint8Array)).toEqual(BYTES);
    },
  );
});

describe("saveBlob in a plain browser", () => {
  it("downloads through a temporary anchor and revokes the URL later", async () => {
    vi.useFakeTimers();
    const createObjectURL = vi.fn(() => "blob:mock");
    const revokeObjectURL = vi.fn();
    Object.assign(URL, { createObjectURL, revokeObjectURL });

    let clicked: { download: string; href: string; attached: boolean } | null = null;
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      clicked = { download: this.download, href: this.href, attached: document.body.contains(this) };
    });

    await expect(saveText("a,b\r\n1,2\r\n", "nitida_fit_results.csv", "text/csv")).resolves.toBe("saved");

    expect(save).not.toHaveBeenCalled();
    expect(clicked).toEqual({ download: "nitida_fit_results.csv", href: "blob:mock", attached: true });
    expect(document.querySelector("a[download]")).toBeNull(); // removed again
    expect(revokeObjectURL).not.toHaveBeenCalled(); // not synchronously
    vi.runAllTimers();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:mock");
  });
});
