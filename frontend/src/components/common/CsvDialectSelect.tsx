/* The CSV separator preference, wherever a CSV button is.
 *
 * It lives in one component because it has to appear next to EVERY CSV button:
 * the preference is global and persisted, so a user who only ever fits single
 * spectra — no map, no Map ▸ Export tab — would otherwise get a re-dialected
 * file from the Fit page with nothing on screen saying which separator was used
 * and no way to pin it back to a comma.
 *
 * "compact" is the row that sits under a button group (Fit page); the full form
 * carries the explanation and goes in the export panel.
 */
import { Label } from "@/components/ui/label";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { csvDialectLabel, resolveCsvDialect, type CsvDialectPreference } from "@/lib/csvDialect";
import { useAppStore } from "@/store/appStore";

export function CsvDialectSelect({ compact = false }: { compact?: boolean }) {
  const preference = useAppStore((s) => s.csvDialect);
  const setCsvDialect = useAppStore((s) => s.setCsvDialect);
  // What the next CSV will actually use — printed, so "auto" is never silent.
  const resolved = csvDialectLabel(resolveCsvDialect(preference));
  const auto = csvDialectLabel(resolveCsvDialect("auto"));

  const select = (
    <Select value={preference} onValueChange={(v: string) => setCsvDialect(v as CsvDialectPreference)}>
      <SelectTrigger className={compact ? "h-7 w-[13rem] text-xs" : undefined}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="auto">Match my system ({auto})</SelectItem>
        <SelectItem value="comma">Comma , — decimal point (Excel UK/US, pandas, Origin)</SelectItem>
        <SelectItem value="semicolon">Semicolon ; — decimal comma (Excel IT, BE, FR, DE, ES)</SelectItem>
      </SelectContent>
    </Select>
  );

  if (compact) {
    return (
      <div className="flex w-full items-center justify-end gap-2">
        <span className="text-xs text-muted-foreground">
          CSV separator — this file uses “{resolved}”
        </span>
        {select}
      </div>
    );
  }

  return (
    <div className="space-y-2 border-t pt-3">
      <Label className="text-xs">CSV separator — this file uses “{resolved}”</Label>
      {select}
      <p className="text-xs text-muted-foreground">
        Excel splits a CSV on the separator your computer is set to; with the wrong one the
        whole table lands in a single column. The decimal mark follows the separator, so
        the numbers stay numbers. It applies to the fit-results CSV too. XLSX is
        unaffected — it needs no separator at all.
      </p>
    </div>
  );
}
