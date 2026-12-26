// @vitest-environment jsdom
/**
 * The logarithmic slider. The smoothness of arPLS is useful from 1e2 to 1e9 and starts at
 * 1e5: the linear slider from 10 to 10000 could not even show the start value.
 */
import { useState } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SliderWithValue } from "./SliderWithValue";

vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });

type Props = Omit<React.ComponentProps<typeof SliderWithValue>, "label" | "value" | "onChange">;

/** Renders the slider at `start`; `press` hits a key and returns the value it leads to. */
function renderSlider(start: number, props: Props) {
  let current = start;
  function Host() {
    const [value, setValue] = useState(start);
    current = value;
    return <SliderWithValue label="Setting" value={value} onChange={setValue} {...props} />;
  }
  render(<Host />);
  return (key: string) => {
    fireEvent.keyDown(screen.getByRole("slider", { name: "Setting" }), { key });
    return current;
  };
}

afterEach(cleanup);

describe("a logarithmic slider", () => {
  const lambda = { min: 1e2, max: 1e9, log: true };

  it("shows powers of ten, and exactly the value that is used", () => {
    const press = renderSlider(1e5, lambda);
    expect(screen.getByText("1e5")).toBeTruthy();
    expect(press("ArrowRight")).toBe(130000);
    expect(screen.getByText("1.3e5")).toBeTruthy();
  });

  it("goes back the way it came, also from a value between two stops", () => {
    const press = renderSlider(1e5, lambda);
    expect(press("ArrowRight")).toBe(130000);
    expect(press("ArrowLeft")).toBe(100000);
    expect(press("ArrowLeft")).toBe(79000);
    cleanup();
    expect(renderSlider(123456, lambda)("ArrowRight")).toBe(160000);
    cleanup();
    expect(renderSlider(123456, lambda)("ArrowLeft")).toBe(100000);
  });

  it("reaches both ends", () => {
    const press = renderSlider(1e5, lambda);
    expect(press("End")).toBe(1e9);
    expect(screen.getByText("1e9")).toBeTruthy();
    expect(press("Home")).toBe(1e2);
    expect(screen.getByText("1e2")).toBeTruthy();
  });

  it("stops at ten values per power of ten, the same ones in both directions", () => {
    const press = renderSlider(1e2, lambda);
    const up = [1e2, ...Array.from({ length: 70 }, () => press("ArrowRight"))];
    expect(up.slice(0, 11)).toEqual([100, 130, 160, 200, 250, 320, 400, 500, 630, 790, 1000]);
    expect(up.every((v, i) => i === 0 || v > up[i - 1])).toBe(true);
    expect(up[70]).toBe(1e9);
    const down = [1e9, ...Array.from({ length: 70 }, () => press("ArrowLeft"))];
    expect(down.reverse()).toEqual(up);
  });
});

describe("a linear slider", () => {
  it("steps by the given amount and shows the plain number", () => {
    const press = renderSlider(3, { min: 1, max: 10 });
    expect(screen.getByText("3")).toBeTruthy();
    expect(press("ArrowRight")).toBe(4);
    expect(press("End")).toBe(10);
  });

  it("shows decimals and unit", () => {
    const press = renderSlider(0.001, { min: 0.0001, max: 0.1, step: 0.0001, precision: 4, suffix: "s" });
    expect(screen.getByText("0.0010 s")).toBeTruthy();
    expect(press("ArrowRight")).toBeCloseTo(0.0011, 10);
  });
});
