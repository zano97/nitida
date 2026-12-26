/* What the results of a map are called on screen. Requests and files keep the raw names. */

const QUANTITIES: Record<string, string> = {
  pos: "position",
  amp: "height",
  fwhm: "FWHM",
  eta: "Lorentzian share η",
};

/** Name of the peak with this index (from 0). Two peaks may have been given the same name. */
export function peakName(index: number, names: string[]): string {
  const name = names[index];
  if (!name) return `Peak ${index + 1}`;
  return names.filter((other) => other === name).length > 1 ? `${name} (peak ${index + 1})` : name;
}

/** A message of the server, which only knows the numbers of the peaks: "Peak 2 …" → "E2g …". */
export const withPeakNames = (message: string, names: string[]) =>
  message.replace(/\bPeak (\d+)\b/g, (_, n) => peakName(Number(n) - 1, names));

/** "peak2_fwhm" → "E2g · FWHM". Parameters made by the user keep the name they gave. */
export function parameterLabel(parameter: string, names: string[]): string {
  const [, peak, quantity] = /^peak(\d+)_(pos|amp|fwhm|eta)$/.exec(parameter) ?? [];
  if (peak) return `${peakName(Number(peak) - 1, names)} · ${QUANTITIES[quantity]}`;
  const [, over, under] = /^ratio_p(\d+)_p(\d+)$/.exec(parameter) ?? [];
  if (over) return `${peakName(Number(over) - 1, names)} / ${peakName(Number(under) - 1, names)} · height ratio`;
  if (parameter === "r_squared") return "R²";
  if (parameter === "fit_redchi") return "Reduced χ²";
  if (parameter === "noise") return "Noise of the spectrum";
  return parameter;
}

/** What a parameter stands for, whatever it is called now: in the next map a peak can have another number, and a
 *  name of the user another formula. `peakIds`: the engine gives a peak the same one in every map. `written`: what
 *  the parameters are called in a formula, "2D/G" is "_2D_G". */
export function quantityOf(parameter: string, peakIds: string[], formulas: Record<string, string>, written: Record<string, string>): string {
  const made = new Map(Object.entries(formulas));
  const own = new Map([...made].map(([name, formula]) => [written[name], formula]));
  // The engine refuses a formula that is made of itself. `inside`: the page goes on even if it reads one otherwise.
  const meaning = (formula: string, inside: string[]): string => formula.replace(/([^\P{XID_Continue}·]+)(\s*\()?/gu, (typed, word: string, called?: string) => {
    if (called) return typed;         // a function, also if a parameter has its name: log = log(peak1_amp)
    const name = word.replace(/[πΠ]/g, "pi").normalize("NFKC");         // as the engine reads it
    if (own.has(name) && !inside.includes(name)) return `(${meaning(own.get(name)!, [...inside, name])})`;
    const [, over, under] = /^ratio_p(\d+)_p(\d+)$/.exec(name) ?? [];
    if (over) return meaning(`(peak${over}_amp / peak${under}_amp)`, inside);         // how the engine writes one that is upside down
    return name.replace(/^peak(\d+)_(?=(pos|amp|fwhm|eta)$)/, (_, peak) => `${peakIds[Number(peak) - 1] ?? peak}_`);
  });
  return made.has(parameter) ? `${parameter} = ${meaning(made.get(parameter)!, [written[parameter]])}` : meaning(parameter, []);
}

/** The label with its unit, for the title and the colour bar of a figure. Undefined for a
 *  parameter that is shown by its own name: the server writes that one as it is. */
export function figureLabel(parameter: string, names: string[]): string | undefined {
  const label = parameterLabel(parameter, names);
  if (label === parameter) return undefined;
  return /_(pos|fwhm)$/.test(parameter) ? `${label} (cm⁻¹)` : label;
}

/** The chosen parameter if this map has it, else the first one: a map with fewer peaks or
 *  another shape does not have all the parameters of the one before. */
export function availableParameter(chosen: string | null, parameters: string[]): string | null {
  return chosen !== null && parameters.includes(chosen) ? chosen : (parameters[0] ?? null);
}
