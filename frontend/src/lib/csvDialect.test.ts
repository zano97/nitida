import { describe, expect, it } from "vitest";

import {
  COMMA_DIALECT,
  SEMICOLON_DIALECT,
  csvDialectForLocale,
  csvDialectLabel,
  resolveCsvDialect,
} from "./csvDialect";

describe("csvDialectForLocale", () => {
  it("gives decimal-comma locales the semicolon dialect", () => {
    // The tester's machine (Belgian Windows) and the neighbours that broke too.
    for (const locale of ["it-IT", "nl-BE", "fr-BE", "fr-FR", "de-DE", "es-ES", "pt-BR"]) {
      expect(csvDialectForLocale(locale), locale).toEqual(SEMICOLON_DIALECT);
    }
  });

  it("leaves decimal-point locales on the international comma dialect", () => {
    // de-CH is the trap: German-speaking, but its decimal mark is a point.
    for (const locale of ["en-US", "en-GB", "de-CH", "ja-JP", "zh-CN"]) {
      expect(csvDialectForLocale(locale), locale).toEqual(COMMA_DIALECT);
    }
  });

  it("never throws on a missing or malformed tag", () => {
    expect(() => csvDialectForLocale(undefined)).not.toThrow();
    expect(csvDialectForLocale("not-a-locale")).toEqual(COMMA_DIALECT);
    expect(csvDialectForLocale("")).toEqual(COMMA_DIALECT);
  });

  it("keeps the delimiter and the decimal mark in step", () => {
    // A ";" file with "." numbers splits into columns but is all text in Excel.
    for (const d of [COMMA_DIALECT, SEMICOLON_DIALECT]) {
      expect(d.delimiter).not.toBe(d.decimal);
    }
  });
});

describe("resolveCsvDialect", () => {
  it("honours an explicit choice whatever the locale says", () => {
    expect(resolveCsvDialect("comma", "it-IT")).toEqual(COMMA_DIALECT);
    expect(resolveCsvDialect("semicolon", "en-US")).toEqual(SEMICOLON_DIALECT);
  });

  it("follows the locale for 'auto' and for a preference older builds never saved", () => {
    expect(resolveCsvDialect("auto", "it-IT")).toEqual(SEMICOLON_DIALECT);
    expect(resolveCsvDialect(undefined, "it-IT")).toEqual(SEMICOLON_DIALECT);
    expect(resolveCsvDialect(null, "en-US")).toEqual(COMMA_DIALECT);
  });
});

describe("csvDialectLabel", () => {
  it("shows the separator the user will get", () => {
    expect(csvDialectLabel(COMMA_DIALECT)).toBe(",");
    expect(csvDialectLabel(SEMICOLON_DIALECT)).toBe(";");
    expect(csvDialectLabel({ delimiter: "\t", decimal: "." })).toBe("tab");
  });
});
