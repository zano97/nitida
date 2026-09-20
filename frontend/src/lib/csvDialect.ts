/* Which CSV a spreadsheet on THIS machine can open.
 *
 * Excel does not read a fixed format: it splits on the Windows "list separator"
 * and parses numbers with the Windows decimal mark. In Italy, Belgium, France,
 * Germany, … that pair is ";" and "," — our comma CSV lands there in a single
 * column. The two always move together: a ";" file whose numbers still use "."
 * splits correctly but stores every value as TEXT, so charts and sorting break.
 *
 * The backend default stays comma+point (an absent field = the bytes every
 * existing script reads), so the dialect is a decision the CLIENT makes and the
 * user can always see and override — see the "CSV separator" control next to the
 * export buttons.
 */

export interface CsvDialect {
  delimiter: "," | ";" | "\t";
  decimal: "." | ",";
}

/** What the user chose in the export UI; "auto" follows the system locale. */
export type CsvDialectPreference = "auto" | "comma" | "semicolon";

export const COMMA_DIALECT: CsvDialect = { delimiter: ",", decimal: "." };
export const SEMICOLON_DIALECT: CsvDialect = { delimiter: ";", decimal: "," };

/**
 * The dialect `locale`'s spreadsheets expect.
 *
 * Asked of Intl rather than of a country list: the decimal mark IS the thing that
 * decides, and `formatToParts` reports it directly (`format()` would also carry a
 * grouping separator, which is exactly the character we must not confuse it with).
 * Anything unknown, or an Intl that throws on a malformed tag, falls back to the
 * international comma dialect.
 */
export function csvDialectForLocale(locale?: string): CsvDialect {
  try {
    const parts = new Intl.NumberFormat(locale).formatToParts(1.1);
    const decimal = parts.find((p) => p.type === "decimal")?.value;
    return decimal === "," ? SEMICOLON_DIALECT : COMMA_DIALECT;
  } catch {
    return COMMA_DIALECT;
  }
}

/** The stored preference resolved against the system locale ("auto", or missing
 *  because the setting predates this build, means "follow the locale"). */
export function resolveCsvDialect(
  preference?: CsvDialectPreference | null,
  locale?: string,
): CsvDialect {
  if (preference === "comma") return COMMA_DIALECT;
  if (preference === "semicolon") return SEMICOLON_DIALECT;
  return csvDialectForLocale(locale);
}

/** The separator character itself, for a label the user can check at a glance. */
export function csvDialectLabel(dialect: CsvDialect): string {
  return dialect.delimiter === "\t" ? "tab" : dialect.delimiter;
}

/** Is this the dialect the export used to have — comma + point?
 *
 *  The answer decides the byte-order mark. Excel needs one to decode a "Γ_G"
 *  header, but a BOM is not free: `csv.DictReader` hands back a first key of
 *  "﻿x" and R's `read.csv` names the column "ï..x" unless it is told about
 *  the mark. The default file is the one those scripts already read, so it stays
 *  exactly as it was; a caller that asks for ";" + "," is aiming at a spreadsheet
 *  and gets the BOM with it. Compared by VALUE — callers build dialects inline.
 */
export function isDefaultCsvDialect(dialect: CsvDialect): boolean {
  return dialect.delimiter === COMMA_DIALECT.delimiter && dialect.decimal === COMMA_DIALECT.decimal;
}
