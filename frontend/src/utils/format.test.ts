import { describe, expect, it } from "vitest";
import { fixed, formatBytes, formatRSquared, formatWhen } from "./format";

describe("sizes", () => {
  it.each([[0, "0 B"], [999, "999 B"], [1000, "1.0 KB"], [2_100_000, "2.0 MB"], [1_030_553, "1.0 MB"], [6 * 1024 ** 3, "6.0 GB"]])(
    "%d bytes are %s", (bytes, text) => expect(formatBytes(bytes, 1)).toBe(text),
  );
});

describe("R²", () => {
  it.each([
    [0.99908, "0.9991"], [-0.00004, "0.0000"], [-0.00006, "-0.0001"], [-1.2, "-1.2000"], [0, "0.0000"], [null, "—"], [undefined, "—"], [NaN, "—"],
  ])("%s is %s", (value, text) => expect(formatRSquared(value)).toBe(text));
});

it.each([[-0.3, 0, "0"], [-0.0004, 3, "0.000"], [-0.0006, 3, "-0.001"], [-100.2, 0, "-100"], [383.004, 2, "383.00"], [-0, 1, "0.0"]])(
  "%s with %d decimals is %s", (value, digits, text) => expect(fixed(value, digits)).toBe(text),
);

describe("moments", () => {
  const now = new Date(2026, 11, 24, 0, 30);
  const at = (...when: [number, number, number, number, number]) => formatWhen(new Date(...when).toISOString(), now);

  it("near ones have a name, far ones a date", () => {
    expect(at(2026, 11, 24, 0, 10)).toMatch(/^Today, /);
    expect(at(2026, 11, 23, 23, 50)).toMatch(/^Yesterday, /);
    expect(at(2026, 11, 22, 23, 50)).toMatch(/^22 Dec, /);
    expect(at(2025, 11, 24, 0, 30)).toBe("24 Dec 2025");
  });

  it("a day of 23 hours is a day", () => {
    const spring = new Date(2026, 2, 30, 0, 5);         // the night before, the clocks went forward in Europe
    expect(formatWhen(new Date(2026, 2, 29, 1, 0).toISOString(), spring)).toMatch(/^Yesterday, /);
  });
});
