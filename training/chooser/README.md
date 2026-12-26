# How the assistant learned to understand questions

The assistant never writes free text. A question becomes one of 14 **functions**, the program computes the result and
shows it. When it is about the program itself ("how do I add a peak?", "crop to 200-1800"), it becomes one or more of 28
**tasks**, and the program says on which page this is done. Both choices are made by a small neural network,
`backend/ai/chooser.npz`, that runs in numpy inside the program: 77 MB, ready in 0.3 s, some hundredths of a second
for a question, no graphics card, nothing to install. Its last five layers are there twice, once for each choice. The
second choice is between the tasks and the functions together: when its first guess is a task, the question is about the
program. An order with several parts ("remove the background, then crop") is also read part by part.

| Questions never seen in the training | Right function at the first choice | Within the first three |
|---|---|---|
| `questions_a.json`, 140, looked at while the settings were chosen | 132 (94 %) | 139 |
| `questions_b.json`, 140, opened once, at the end | 130 (93 %, 95 % interval 87 to 96 %) | 136 |
| the same with a chat model of 2 billion parameters (Qwen 3.5) | 88 and 87 (62 %) | |

On `questions_b.json` the program answered 117 questions at once, 115 of them rightly. For the other 23 it
showed the two or three most likely functions as buttons, and the right one was there 19 times.

| `tasks_b.json`: 240 messages, half about the program | Right page | Another page | Not found | Not about it, taken for it |
|---|---|---|---|---|
| When it was opened, once | 110 of 120 (92 %, 95 % interval 85 to 95 %) | 7 | 3 | 1 of 120 |
| With the network as it is now | 108 of 120 | 8 | 4 | 1 of 120 |

Only the first row is a blind test: "undo" got an answer of its own afterwards, because of a mistake seen there. Six short
messages ("dark mode", "good morning") happen to stand in the training too. The messages about something else use the same
words ("is the crop wide enough?"). Of the ten that want two things, both were found in eight. Below an answer about the
program stand the functions that the question may have meant instead.

## Files

- `questions/*.json`: 8,820 questions for the functions, one file for each writer, in the languages of Europe.
- `tasks/*.json`: 10,593 messages for the tasks, one file for each writer. Under `other` stand those that are about
  something else, under `several` those that want two or three things.
- `questions_a.json`, `tasks_a.json`: the tests of every new version. Never train on them. The tests of the program
  (`backend/tests/test_assistant_chooser.py` and `test_assistant_howto.py`) check its file against them. They tell when
  something got worse, not how good it is: what was wrong in them told what to write more of.
- `questions_b.json`, `tasks_b.json`: have been used. For a new blind test write new questions.
- `train.py`: `check` leaves out one writer at a time and measures on their questions, `make` trains on all of
  them and writes `chooser.npz`, `measure` runs the file on the tests. `check-tasks` and `make-tasks` do the same for the
  tasks alone, and leave the choice of the function as it is.

`make` takes about four minutes on an M4 Max, `make-tasks` two. The starting point is
[bekko-embedding-v1-a25m](https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m) by Yuichi Tateno (MIT licence),
of which only the pieces of words of the European languages stay (120,548 of 256,000).

## A new function, or a question that goes wrong

Add questions to `questions/`, with the same file name for the same writer, then `check`, `make` and the tests.
A new function also needs its name in `FUNCTIONS` of `train.py` and an entry in `backend/ai/reports.py`.
The label is the one a careful person gives after reading this:

- `identify_peaks`: what each fitted peak is (which vibration, which material).
- `describe_sample`: what the values tell about the sample: number of layers, defects, strain, doping, quality.
- `compare_material`: whether the peaks belong to another material, phase or polytype that the question names.
- `check_fit`: whether the fit can be trusted, what is wrong with it, how to improve it.
- `list_values`: numbers of the fitted peaks: positions, widths, heights, distances, ratios.
- `describe_maps`: what changes across the sample, what changes together, whether it is uniform.
- `show_map`: the map of one quantity, or where on the sample it is high or low.
- `describe_groups`: the result of the multivariate analysis: groups of similar points, components, classes.
- `show_spectrum`: the plot of the spectrum with its fit.
- `describe_data`: which file is loaded and how it was prepared (range, pixels, crop, background, cosmic rays).
- `find_papers`: papers on a subject, and questions of physics that only the literature answers.
- `write_summary`: a summary, a report, a text for a thesis or an email about the whole analysis.
- `explain_word`: the meaning of a technical word, a quantity or a method, or the difference between two.
- `none`: what the program cannot do by itself: small talk, and orders that change the analysis.

Where two functions touch:

- A number of a peak is `list_values`, what the peak is `identify_peaks`, what the number says about the sample
  `describe_sample`.
- The same everywhere, patchy, or changing from the edge to the centre is `describe_maps`. The picture of one named
  quantity, or the place where it is high, is `show_map`.
- The clusters and components of this sample are `describe_groups`. What k-means or a loading is in general is
  `explain_word`.
- A doubt about the curve, the limits or the number of peaks is `check_fit`. A doubt about the file or its
  preparation is `describe_data`.
- An order that changes something is `none`, also when it is about peaks or the background.

## A new page or button, or a "how do I" that goes wrong

The tasks and their answers are in `backend/ai/howto.py`. Change the answer there when a page changes; a test compares
its words with those on the pages. For a new task add it there, write messages for it in `tasks/`, then `check-tasks`,
`make-tasks` and the tests. The labels:

- `add_peak`, `remove_peak`: put a peak into the table of the fit, take it out or leave it out for a while.
- `start_values`: the position or width a peak starts from, the fitted values as a new start, the order of the table.
- `limits`: minimum and maximum of position, width and height, for one or all peaks; a value that is held fixed.
- `name_peak`: write or change the name of a peak. What a peak *is* ("name that peak", "assign the bands") is `other`.
- `peak_shape`: Gaussian, Lorentzian, Voigt, and the engine that fits.
- `fit_spectrum`, `fit_map`, `one_pixel`: fit one spectrum, all of them, or a single pixel of a map again.
- `map_look`: colours, scale, outliers, 3D, profile. The map of a quantity ("show me the width") is `other`.
- `map_quantity`: where a formula of one's own is typed. "Make a map of the ratio" is `other`: the assistant makes it.
- `save_values`, `save_figure`: numbers to a file, pictures to a file, with their titles, axes and fonts.
- `background`, `exclude_region`, `cosmic_rays`, `crop`: change the spectrum, or take that back. How it *was* changed is
  `other`.
- `undo`: take back the last step, without a word on what it was.
- `normalise`, `calibrate`: what somebody wants to do to the intensities or to the axis.
- `load_file`: open data, which formats and columns, very big files.
- `multivariate`: start a method, set its number of components, tell the classes. What came out is `other`.
- `workspaces`: find, open, rename, copy, delete a saved analysis; whether one has to save.
- `presets`: keep peaks, limits and preparation together, and use them on other data.
- `theme`, `references`, `program`: light or dark; the search in papers and the citations; licence, version, language.
- `not_offered`: something for the program that it does not have: smoothing, sharing online, moving the stage.
- `other`: everything that one of the functions answers, advice ("should I add a peak?"), science, small talk.
