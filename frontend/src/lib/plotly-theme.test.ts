// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mergeSpectraLayout, onPaper } from "./plotly-theme";

beforeEach(() => {
  document.documentElement.style.setProperty("--ink-muted", "oklch(0.62 0.015 85)");
  document.documentElement.style.setProperty("--line", "#334455");
  // A browser turns any colour it knows into the pixels it draws.
  HTMLCanvasElement.prototype.getContext = vi.fn(() => ({
    fillRect: () => undefined, getImageData: () => ({ data: [138, 134, 124, 255] }),
  })) as never;
});
afterEach(() => document.documentElement.removeAttribute("style"));

describe("the colours of the charts", () => {
  it("are those of the page, in a form Plotly can read", () => {
    const layout = mergeSpectraLayout({ xaxis: { title: "Raman shift" }, paper_bgcolor: "rgba(0,0,0,0)" });
    expect(layout.font.color).toBe("rgba(138, 134, 124, 1.000)");
    expect(layout.xaxis).toMatchObject({ title: "Raman shift", gridcolor: "#334455" });
  });

  it("are dark on a figure that brings its own white paper, also on a dark page", () => {
    const layout = mergeSpectraLayout({ paper_bgcolor: "white" });
    expect(layout.font.color).toBe("#5a5a62");
    expect(layout.xaxis.gridcolor).toBe("rgba(10,10,11,0.08)");
  });

  it("know which figures bring their own paper", () => {
    for (const paper of ["white", "#f8fafc", "rgba(255,255,255,1)", "rgb(255,255,255)"]) {
      expect(onPaper({ paper_bgcolor: paper })).toBe(true);
    }
    for (const paper of [undefined, "transparent", "rgba(0,0,0,0)", "rgba(0, 0, 0, 0.0)"]) {
      expect(onPaper({ paper_bgcolor: paper })).toBe(false);
    }
  });
});
