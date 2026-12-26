/* The sources of an answer for a text, for LaTeX and for Zotero, Mendeley or EndNote. */
import type { Source } from "@/api/assistant";

const authorsOf = (source: Source) => source.authors.split(";").map((name) => name.trim()).filter(Boolean);

/** "Louis E" → "L. E.", "Jean-Luc" → "J.-L.", "J.-W." as it is. */
const initials = (given: string) => given
  .replace(/(\p{L})[\p{L}\p{M}'’]*\.?/gu, (_, first: string) => `${first.toUpperCase()}.`)
  .replace(/\.(?=\p{L})/gu, ". ");

/** "Lee, C.; Yan, H.; Brus, L. E. et al." */
export function shortAuthors(source: Source): string {
  const names = authorsOf(source).map((name) => {
    const [family, given = ""] = name.split(/,\s*/, 2);
    return [family, initials(given)].filter(Boolean).join(", ");
  });
  return names.length > 4 ? `${names.slice(0, 3).join("; ")} et al.` : names.join("; ");
}

/** "ACS Nano, 4, 2695-2700 (2010)", or only the year. */
export function published({ journal, volume, pages, year }: Source): string {
  if (!journal) return String(year ?? "");
  return [journal, volume, pages].filter(Boolean).join(", ") + (year ? ` (${year})` : "");
}

/** One line for the list of references of a text. */
export function reference(source: Source): string {
  const parts = [shortAuthors(source), source.title, published(source)].filter(Boolean);
  return [...parts.map((part) => part.replace(/[.?!]?$/, (end) => end || ".")), source.url].filter(Boolean).join(" ");
}

const LATEX: Record<string, string> = {
  "\\": "\\textbackslash{}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
  "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
  "{": "{\\textbraceleft}", "}": "{\\textbraceright}",         // BibTeX counts the braces, also after a backslash
};
/** What pdfLaTeX stops at, or prints as another sign, outside of a formula. */
const MATH: Record<string, string> = {
  α: "\\alpha", β: "\\beta", γ: "\\gamma", δ: "\\delta", ε: "\\varepsilon", ϵ: "\\epsilon", ζ: "\\zeta", η: "\\eta", θ: "\\theta",
  ι: "\\iota", κ: "\\kappa", λ: "\\lambda", μ: "\\mu", µ: "\\mu", ν: "\\nu", ξ: "\\xi", π: "\\pi", ρ: "\\rho", σ: "\\sigma", ς: "\\varsigma",
  τ: "\\tau", υ: "\\upsilon", φ: "\\varphi", ϕ: "\\phi", χ: "\\chi", ψ: "\\psi", ω: "\\omega", Γ: "\\Gamma", Δ: "\\Delta", "∆": "\\Delta",
  Θ: "\\Theta", Λ: "\\Lambda", Ξ: "\\Xi", Π: "\\Pi", Σ: "\\Sigma", Φ: "\\Phi", Ψ: "\\Psi", Ω: "\\Omega", "\u2126": "\\Omega",
  "−": "-", "±": "\\pm", "×": "\\times", "·": "\\cdot", "⋅": "\\cdot", "∙": "\\cdot", "°": "^{\\circ}", "′": "'", "″": "''", "∼": "\\sim",
  "≈": "\\approx", "≃": "\\simeq", "≤": "\\leq", "≥": "\\geq", "<": "<", ">": ">", "|": "|", "∞": "\\infty", "√": "\\surd",
  "→": "\\rightarrow", "←": "\\leftarrow", "↔": "\\leftrightarrow", "∥": "\\parallel", "⊥": "\\perp", "∂": "\\partial",
};
const RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ";
const LOWERED = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₓ";
const plainly = (text: string, among: string, as: string) => [...text].map((sign) => as[among.indexOf(sign)] ?? sign).join("");

/** For pdfLaTeX, which knows accents, dashes and quotation marks, but no "₂" and no "α" in a text. */
const latex = (text: string) => text
  .replace(/[\u00ad\u200b-\u200d\u2060\ufeff]/g, "").replace(/[\u2000-\u200a\u202f\u205f]/g, " ").replace(/[\u2010\u2011]/g, "-").replace(/\u212b/g, "Å")
  .replace(new RegExp(`[${LOWERED}]+(?:\\.[${LOWERED}]+)*|[${RAISED}]+|[^\\x00-\\x7f]|[\\\\~^&%$#_{}<>|]`, "gu"), (sign) =>
    LOWERED.includes(sign[0]) ? `{$_{${plainly(sign, LOWERED, "0123456789+-=()x")}}$}`
      : RAISED.includes(sign[0]) ? `{$^{${plainly(sign, RAISED, "0123456789+-=()n")}}$}`
        : MATH[sign] ? `{$${MATH[sign]}$}` : LATEX[sign] ?? sign);

/** Styles write titles in small letters: MoS2, c-Si and Raman stay as they are. The first letter is a capital in any case. */
const title = (text: string) => text.split(" ").map((word, i) =>
  (i > 0 ? /\p{Lu}/u : /.\p{Lu}/u).test(word) ? `{${latex(word)}}` : latex(word)).join(" ");

/** A group has one name, and no first names to look for in it. */
const author = (name: string) => (name.includes(",") || !name.includes(" ") ? latex(name) : `{${latex(name)}}`);

/** "Lee2010", with a letter after it when two papers would have the same key. */
function keys(sources: Source[]): string[] {
  const letters = (text = "") => text.normalize("NFD").replace(/[^A-Za-z]/g, "");
  const plain = sources.map((source) =>
    (letters(authorsOf(source)[0]?.split(",")[0]) || letters(source.title.split(" ").find(letters)) || "source") + (source.year ?? ""));
  return plain.map((key, i) => {
    const same = plain.reduce<number[]>((all, other, j) => (other === key ? [...all, j] : all), []);
    return same.length > 1 ? key + String.fromCharCode(97 + same.indexOf(i)) : key;
  });
}

export function bibtex(sources: Source[]): string {
  return sources.map((source, i) => {
    const fields: [string, string][] = [
      ["author", authorsOf(source).map(author).join(" and ")],
      ["title", title(source.title)],
      ["journal", latex(source.journal)],
      ["year", String(source.year ?? "")],
      ["volume", latex(source.volume)],
      ["number", latex(source.issue)],
      ["pages", latex(source.pages).replace(/\s*[-–]\s*/, "--")],
      ["doi", source.doi],
      ["url", source.url],
    ];
    const lines = fields.filter(([, value]) => value).map(([name, value]) => `  ${name} = {${value}}`);
    return `@article{${keys(sources)[i]},\n${lines.join(",\n")}\n}\n`;
  }).join("\n");
}

export function ris(sources: Source[]): string {
  return sources.map((source) => {
    const [first, last] = source.pages.split(/\s*[-–]\s*/, 2);
    const fields: [string, string | undefined][] = [
      ["TY", "JOUR"],
      ...authorsOf(source).map((name): [string, string] => ["AU", name]),
      ["TI", source.title], ["JO", source.journal], ["PY", String(source.year ?? "")],
      ["VL", source.volume], ["IS", source.issue], ["SP", first], ["EP", last],
      ["DO", source.doi], ["UR", source.url],
    ];
    const lines = fields.filter(([, value]) => value).map(([tag, value]) => `${tag}  - ${value}`);
    return [...lines, "ER  - ", ""].join("\r\n");
  }).join("\r\n");
}
