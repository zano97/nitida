import { describe, expect, it } from "vitest";
import { bibtex, reference, ris, shortAuthors } from "@/lib/bibliography";
import type { Source } from "@/api/assistant";

const lee: Source = {
  authors: "Lee, Changgu; Yan, Hugen; Brus, Louis E.; Heinz, Tony F.; Hone, James; Ryu, Sunmin",
  title: "Anomalous Lattice Vibrations of Single- and Few-Layer MoS2",
  journal: "ACS Nano", year: 2010, volume: "4", issue: "5", pages: "2695-2700",
  doi: "10.1021/nn1003937", url: "https://doi.org/10.1021/nn1003937", notes: [],
};
const bare: Source = {
  authors: "Šimůnek, Jan-Peter; de la Cruz, Ana", title: "50% of A_1g & more?", journal: "", year: null, volume: "", issue: "",
  pages: "e12", doi: "", url: "https://example.org/a_b", notes: [],
};

describe("the bibliography of an answer", () => {
  it("is one line per paper in a text", () => {
    expect(reference(lee)).toBe("Lee, C.; Yan, H.; Brus, L. E. et al. Anomalous Lattice Vibrations of Single- and Few-Layer "
      + "MoS2. ACS Nano, 4, 2695-2700 (2010). https://doi.org/10.1021/nn1003937");
    expect(reference(bare)).toBe("Šimůnek, J.-P.; de la Cruz, A. 50% of A_1g & more? https://example.org/a_b");
    expect(reference({ ...bare, year: 2020 })).toContain("more? 2020. https");
  });

  it.each([
    ["Lu, J.-Q.", "Lu, J.-Q."], ["Takahashi, Jun-ichi", "Takahashi, J.-I."], ["Wen, Y.Y.", "Wen, Y. Y."],
    ["Koehler, M R", "Koehler, M. R."], ["Shen, Ze Xiang", "Shen, Z. X."], ["O'Brien, Seán", "O'Brien, S."],
    ["The LIGO Team", "The LIGO Team"], ["Wang, ‐", "Wang, ‐"], ["", ""],
  ])("shortens the first names of %s", (authors, short) => {
    expect(shortAuthors({ ...lee, authors })).toBe(short);
  });

  it("is an entry per paper for LaTeX, with the capitals of the title kept", () => {
    expect(bibtex([lee])).toBe(`@article{Lee2010,
  author = {Lee, Changgu and Yan, Hugen and Brus, Louis E. and Heinz, Tony F. and Hone, James and Ryu, Sunmin},
  title = {Anomalous {Lattice} {Vibrations} of {Single-} and {Few-Layer} {MoS2}},
  journal = {ACS Nano},
  year = {2010},
  volume = {4},
  number = {5},
  pages = {2695--2700},
  doi = {10.1021/nn1003937},
  url = {https://doi.org/10.1021/nn1003937}
}
`);
    const text = bibtex([bare, lee, lee]);
    expect(text).toContain("@article{Simunek,");
    expect(text).toContain("50\\% of {A\\_1g} \\& more");
    expect(text).toContain("@article{Lee2010a,");
    expect(text).toContain("@article{Lee2010b,");
  });

  // Every line was compiled with pdfLaTeX, in the styles plain, unsrt and ieeetr.
  it.each([
    ["Mo₀.₅W₀.₅S₂ at 10⁻³ cm⁻¹", "{Mo{$_{0.5}$}W{$_{0.5}$}S{$_{2}$}} at 10{$^{-3}$} cm{$^{-1}$}"],
    ["α-Fe2O3 and ε‐WO3 at 5\u2009K", "{{$\\alpha$}-Fe2O3} and {{$\\varepsilon$}-WO3} at {5 K}"],
    ["Ag−TiO2, G′ and x < 1", "{Ag{$-$}TiO2,} {G{$'$}} and x {$<$} 1"],
    ["In situ micro-Raman of c-Si at high pH", "In situ {micro-Raman} of {c-Si} at high {pH}"],
    ["{a} ~ \\ alone {", "{\\textbraceleft}a{\\textbraceright} \\textasciitilde{} \\textbackslash{} alone {\\textbraceleft}"],
  ])("writes %s so that LaTeX prints it", (title, written) => {
    expect(bibtex([{ ...lee, title }])).toContain(`  title = {${written}},\n`);
  });

  it("knows a group, and papers without a name for their key", () => {
    expect(bibtex([{ ...lee, authors: "The LIGO Team; Lee, Ann" }])).toContain("@article{TheLIGOTeam2010,\n  author = {{The LIGO Team} and Lee, Ann}");
    expect(bibtex([{ ...lee, authors: "王, 小明" }])).toContain("@article{Anomalous2010,");
    expect(bibtex([{ ...lee, authors: "", title: "2D", year: null }, { ...lee, authors: "", title: "3" }])).toMatch(/@article\{D,[^]*@article\{source2010,/);
  });

  it("is a record per paper for Zotero, Mendeley and EndNote", () => {
    const lines = ris([lee, bare]).split("\r\n");
    expect(lines.slice(0, 2)).toEqual(["TY  - JOUR", "AU  - Lee, Changgu"]);
    expect(lines).toEqual(expect.arrayContaining(["SP  - 2695", "EP  - 2700", "DO  - 10.1021/nn1003937", "SP  - e12"]));
    expect(lines.filter((line) => line.startsWith("ER  - "))).toHaveLength(2);
    expect(lines.filter((line) => line.startsWith("PY"))).toHaveLength(1);
  });
});
