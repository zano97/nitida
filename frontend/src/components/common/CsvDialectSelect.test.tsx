// @vitest-environment jsdom
/**
 * The separator preference is global and persisted, so it must be reachable from
 * every screen that writes a CSV — not only from Map ▸ Export.
 *
 * The bug this guards: the control shipped inside MapExportPanel, which renders
 * only under MapPage's `{mapResults && …}` gate. A user who fits single spectra
 * and never runs a map analysis got a silently re-dialected fit CSV with nothing
 * on screen naming the separator and no way to pin it back to a comma.
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const setCsvDialect = vi.fn();
let preference = "auto";

vi.mock("@/store/appStore", () => ({
  useAppStore: (selector: any) => selector({ csvDialect: preference, setCsvDialect }),
}));

// Radix's Select opens a portal on a real pointer event, which jsdom has not
// got. This stand-in is a native <select> carrying the same value/options, so
// the test exercises OUR wiring rather than Radix's.
vi.mock("@/components/ui/select", () => ({
  Select: ({ value, onValueChange, children }: any) => (
    <select value={value} onChange={(e) => onValueChange(e.target.value)}>{children}</select>
  ),
  SelectTrigger: () => null,
  SelectValue: () => null,
  SelectContent: ({ children }: any) => <>{children}</>,
  SelectItem: ({ value, children }: any) => <option value={value}>{children}</option>,
}));

import { CsvDialectSelect } from "./CsvDialectSelect";

const SRC = resolve(dirname(fileURLToPath(import.meta.url)), "../..");

afterEach(() => {
  cleanup();
  setCsvDialect.mockClear();
  preference = "auto";
});

describe("CsvDialectSelect", () => {
  it("names the separator the next CSV will actually use", () => {
    preference = "semicolon";
    render(<CsvDialectSelect />);
    // The resolved character, not the preference key: "auto" must never be silent.
    expect(screen.getByText(/CSV separator — this file uses “;”/)).toBeTruthy();

    cleanup();
    preference = "comma";
    render(<CsvDialectSelect />);
    expect(screen.getByText(/CSV separator — this file uses “,”/)).toBeTruthy();
  });

  it("writes the user's choice back to the store", () => {
    render(<CsvDialectSelect />);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "semicolon" } });
    expect(setCsvDialect).toHaveBeenCalledWith("semicolon");
  });

  it("shows the same control in compact form, for a button row", () => {
    preference = "semicolon";
    render(<CsvDialectSelect compact />);
    expect(screen.getByText(/CSV separator — this file uses “;”/)).toBeTruthy();
    // The long explanation belongs to the export panel only.
    expect(screen.queryByText(/lands in a single column/)).toBeNull();
  });
});

describe("every page that writes a CSV", () => {
  // A source check rather than a render: FitPage pulls in Plotly, the query
  // client and the whole fitting API, and the thing worth pinning is simply that
  // the control is on the page at all.
  const pages: Array<[string, string]> = [
    ["the fit results export block", "pages/FitPage.tsx"],
    ["the map export panel", "components/map/MapExportPanel.tsx"],
  ];

  it.each(pages)("offers the separator control next to %s", (_label, file) => {
    const source = readFileSync(resolve(SRC, file), "utf8");
    expect(source).toContain("<CsvDialectSelect");
    expect(source).toContain('from "@/components/common/CsvDialectSelect"');
  });
});
