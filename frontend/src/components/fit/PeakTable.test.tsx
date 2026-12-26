// @vitest-environment jsdom
/** The peak table as a user works on it: what is typed is what gets fitted. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Hoisted: the store takes its storage when it is imported.
vi.hoisted(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => undefined, removeItem: () => undefined });
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
});

import { FitButton } from "./FitButton";
import { PeakTable } from "./PeakTable";
import { buildPeakModel, makePeak } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";

const actions = {
  onAddingChange: vi.fn(), onDetect: vi.fn(), onDetectionChange: vi.fn(), onActivePeak: vi.fn(),
};
const show = () => render(
  <>
    <FitButton busy={false} guide={false} range={[100, 900]} onFit={vi.fn()} />
    <PeakTable shiftRange={[100, 900]} forMap detecting={false} adding={false} {...actions} />
  </>,
);
const type = (label: string | RegExp, value: string) => {
  const field = screen.getByLabelText(label);
  fireEvent.change(field, { target: { value } });
  fireEvent.blur(field);
};
const press = (name: string | RegExp) => fireEvent.click(screen.getByRole("button", { name }));
const table = () => useAppStore.getState().peaks;

beforeEach(() => {
  useAppStore.setState({
    peaks: [383, 408, 453].map((position) => makePeak({ position, width: 5 })),
    peakHistory: [], useRigidConstraints: false,
  });
});
afterEach(cleanup);

describe("the peak table", () => {
  it("adds a typed peak, renames, leaves out and removes others, and undoes each step", () => {
    show();
    press("Type one");
    expect(document.activeElement).toBe(screen.getByLabelText("Position of peak 4"));
    type("Position of peak 4", "420,5");
    type("Name of peak 1", "E2g");
    fireEvent.click(screen.getByLabelText("Fit peak 2"));
    press("Remove peak 2");          // 453 is the second one of the fit now
    expect(table().map((p) => [p.position, p.label, p.enabled])).toEqual([
      [383, "E2g", true], [408, "", false], [420.5, "", true],
    ]);
    expect(screen.getByRole("button", { name: "Fit 2 peaks" })).toBeTruthy();
    press("Undo");
    press("Undo");
    expect(table().map((p) => [p.position, p.enabled])).toEqual([[383, true], [408, true], [453, true], [420.5, true]]);
  });

  it("sends the limits it shows, and not the ones it cannot respect", () => {
    show();
    fireEvent.click(screen.getByRole("switch", { name: /rigid limits/i }));
    // Empty fields say what applies.
    expect(screen.getByLabelText("Minimum position of peak 1").getAttribute("placeholder")).toBe("373");
    expect(screen.getByLabelText("Maximum height of peak 1").getAttribute("placeholder")).toBe("free");
    type("Minimum position of peak 1", "380");
    type("Maximum position of peak 1", "386");
    expect(buildPeakModel(useAppStore.getState()).rigid_constraints?.["0"]).toEqual({
      position: [380, 386], width: [2.5, 10],
    });
    type("Minimum FWHM of peak 2", "20");
    type("Maximum FWHM of peak 2", "10");
    expect(screen.getByRole("alert").textContent).toContain("Peak 2: the minimum FWHM is above the maximum");
    expect((screen.getByRole("button", { name: "Correct the limits in red first" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("leaves out, all at once, the peaks that the crop cut away", () => {
    useAppStore.setState({ peaks: [50, 95, 383, 905, 950].map((position) => makePeak({ position, width: 5 })) });
    show();
    expect(screen.getByText(/outside the part/).textContent)
      .toBe("Peaks 1, 2, 4, 5 are outside the part of the spectrum that is fitted (100–900 cm⁻¹).");
    expect((screen.getByRole("button", { name: "Leave out the peaks outside first" }) as HTMLButtonElement).disabled).toBe(true);
    press("Leave them out");
    screen.getByRole("button", { name: "Fit 1 peak" });
    expect(table().map((p) => p.enabled)).toEqual([false, false, true, false, false]);
    expect(screen.queryByText(/outside the part/)).toBeNull();
    press("Undo");
    // With rigid limits, 95 and 905 may still move into the range.
    fireEvent.click(screen.getByLabelText(/Rigid limits/));
    expect(screen.getByText(/outside the part/).textContent).toContain("Peaks 1, 5 are outside");
    act(() => useAppStore.setState({ peaks: [30, 950, 960].map((position) => makePeak({ position, width: 5 })) }));
    expect(screen.getByText(/outside the part/).textContent).toContain("All 3 peaks are outside");
  });

  it("takes a peak at the very edge of the crop, also when it was rounded to the outside", () => {
    useAppStore.setState({ peaks: [99.99, 900.01].map((position) => makePeak({ position, width: 5 })) });
    show();
    expect(screen.queryByText(/outside the part/)).toBeNull();
    screen.getByRole("button", { name: "Fit 2 peaks" });
  });

  it("gives limits to every peak at once, one quantity at a time", () => {
    useAppStore.setState({ useRigidConstraints: true });
    show();
    type(/^Position limit for every peak/, "3");
    type("Minimum FWHM for every peak", "2");
    type("Maximum FWHM for every peak", "15");
    const [position, width] = screen.getAllByRole("button", { name: "Set all" });
    fireEvent.click(position);
    fireEvent.click(width);
    expect(table().map((p) => [p.limits.position, p.limits.width, p.limits.amplitude])).toEqual([
      [[380, 386], [2, 15], [null, null]],
      [[405, 411], [2, 15], [null, null]],
      [[450, 456], [2, 15], [null, null]],
    ]);
  });
});
