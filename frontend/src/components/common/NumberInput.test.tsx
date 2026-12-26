// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NumberInput, OptionalNumberInput, parseNumber } from "./NumberInput";

afterEach(cleanup);
const field = () => screen.getByRole("textbox") as HTMLInputElement;
const type = (text: string, key = "Enter") => {
  fireEvent.change(field(), { target: { value: text } });
  fireEvent.keyDown(field(), { key });
};

describe("parseNumber", () => {
  it("reads both decimal marks and refuses anything ambiguous", () => {
    expect(["383.5", "383,5", " -2,5 ", "1e5", ".5", "−3"].map(parseNumber)).toEqual([383.5, 383.5, -2.5, 1e5, 0.5, -3]);
    expect(["", "abc", "1.000,5", "12 13", "1,2,3", "-"].map(parseNumber)).toEqual([null, null, null, null, null, null]);
  });
});

describe("NumberInput", () => {
  it("accepts a decimal comma and commits on Enter or when leaving the field", () => {
    const onChange = vi.fn();
    render(<NumberInput value={10} onChange={onChange} />);
    type("383,5");
    expect(onChange).toHaveBeenLastCalledWith(383.5);
    fireEvent.change(field(), { target: { value: "12" } });
    fireEvent.blur(field());
    expect(onChange).toHaveBeenLastCalledWith(12);
  });

  it("never commits the rounded text it shows", () => {
    const onChange = vi.fn();
    render(<NumberInput value={383.123456} precision={2} onChange={onChange} />);
    expect(field().value).toBe("383.12");
    fireEvent.blur(field());
    expect(onChange).not.toHaveBeenCalled();
  });

  it("brings the old value back for Escape, an empty field and nonsense", () => {
    const onChange = vi.fn();
    render(<NumberInput value={10} onChange={onChange} />);
    for (const [text, key] of [["99", "Escape"], ["", "Enter"], ["abc", "Enter"]]) {
      type(text, key);
      expect(field().value).toBe("10");
    }
    expect(onChange).not.toHaveBeenCalled();
  });

  it("stays within the limits, also when the typed value ends up unchanged", () => {
    const onChange = vi.fn();
    render(<NumberInput value={100} max={100} min={0} onChange={onChange} />);
    type("250");
    expect(field().value).toBe("100");
    expect(onChange).not.toHaveBeenCalled();
    type("-5");
    expect(onChange).toHaveBeenLastCalledWith(0);
  });

  it("steps with the arrow keys without collecting float noise", () => {
    const onChange = vi.fn();
    render(<NumberInput value={0.1} step={0.1} onChange={onChange} />);
    fireEvent.keyDown(field(), { key: "ArrowUp" });
    fireEvent.keyDown(field(), { key: "ArrowUp" });
    expect(field().value).toBe("0.3");
    fireEvent.keyDown(field(), { key: "Enter" });
    expect(onChange).toHaveBeenLastCalledWith(0.3);
  });
});

describe("OptionalNumberInput", () => {
  it("shows the automatic value as a hint and goes back to it when emptied", () => {
    const onChange = vi.fn();
    const { rerender } = render(<OptionalNumberInput value={null} placeholder="373" onChange={onChange} />);
    expect([field().value, field().placeholder]).toEqual(["", "373"]);
    fireEvent.blur(field());
    expect(onChange).not.toHaveBeenCalled();
    type("380");
    expect(onChange).toHaveBeenLastCalledWith(380);
    rerender(<OptionalNumberInput value={380} placeholder="373" onChange={onChange} />);
    type("");
    expect(onChange).toHaveBeenLastCalledWith(null);
  });
});
