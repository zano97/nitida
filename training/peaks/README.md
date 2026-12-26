# How often the search in papers names a peak rightly

The program has its own table for 18 materials (`backend/ai/bands.py`). For any other one the assistant looks up what
papers call each peak: first in abstracts (OpenAlex, or Europe PMC), then, after one more click, in whole articles that are
open to everybody (PubMed Central). Sentences and tables are read by rules (`backend/ai/peak_names.py`), not by a language
model, so every name comes with its sentence and its paper.

A name in at least two papers by different authors is printed in bold. A name in one paper is a hint, and is called one.

| Blind test | Names in bold | Hints of one paper | No name | Wrong names at trick places |
|---|---|---|---|---|
| `blind_1.json`: 12 materials, 36 peaks | 17 of 18 right, 1 half right | 6 of 8 right | 10 | 3 of 8, all in bold |
| `blind_2.json`: 20 materials, 60 peaks | 26 of 26 right | 16 of 20 right | 14 | 2 of 12, both hints |

At a trick place the material has no band, but something that is often found with it has one: silicon under a flake, the
carbon in a battery electrode. There the right answer is no name, or the name of the other material.

How to read these numbers:

- The materials were new to the program. What to expect was written down first, from papers found without it. Every answer
  was judged against that, and a second time by somebody who tried to refute the judgement. The first name shown counts;
  at two peaks of the second test a wrong hint stood next to it.
- The second test measured the version that came out of the first one, and has led to corrections too. With them the same
  60 peaks get 48 right names, no wrong one and 12 none, and no trick place gets a wrong name. But they were made while
  looking at these materials: what the version of today does with others takes a new test.
- The abstracts alone gave a right name to 7 of the 60 peaks of the second test. The whole articles are what counts.
- Only Europe PMC answered during both tests: OpenAlex allows about 100 searches a day for one internet address.
- Two papers that agree do not prove that the peak of a sample is the band they describe.

## Files

- `known.json`: 74 materials with 113 peaks and 42 trick places. For the daily work on the rules.
- `blind_1.json`, `blind_2.json`: have been used, and are for the daily work now.
- `measure.py`: asks the catalogues for the places of a file and prints what is expected next to what the user sees. It
  keeps every reply in a folder, so that another version of the rules can read the same articles with `--again`.

## A wrong name, or none

Keep the replies with `measure.py`, change the rule, read them again, and compare all three files before and after: a rule
that repairs one sentence easily breaks two others. Then write a test with a sentence of your own in
`backend/tests/test_assistant_peaks.py`. No rule may know a material by name, except for the lists of names and elements in
`backend/ai/materials.py` and `backend/ai/chemistry.py`.

## A new blind test

1. Take materials that are in none of the files, of many kinds: layers, oxides, minerals, polymers, molecules.
2. Write for each peak what papers or a database call it, with the source, and for every second material or so a trick
   place. Do this before the program has seen the material, and change nothing afterwards.
3. Run `measure.py` once. Right is any name that the sheet allows, also a more general one: "stretching" for a "C–C
   stretching". When several names are shown, the first one counts. Write down the wrong ones next to it.
4. Let somebody else try to refute the judgement. Then write the numbers here, with the wrong ones.
