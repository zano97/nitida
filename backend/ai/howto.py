"""
Where in the program something is done.

The assistant reads an analysis and changes nothing in it: "how do I add a peak?", or an order such as "crop to 200-1800",
is answered with the page and the words on it where this is done. The network of ``chooser`` says which task is meant.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from ai import chooser


class Task(NamedTuple):
    how: str
    pages: Tuple[str, ...] = ()         # that a button opens


WORKSPACES = "workspaces"               # the page with all saved analyses has no address
NOTHING = "not_offered"                 # the task for which there is no page
ALSO = 0.2                              # how likely a second task of a question must be
PART, TRACE = 0.35, 0.02                # how likely that of a part of it must be, for the part and for the whole

TASKS: Dict[str, Task] = {
    "add_peak": Task(
        "**Peaks are added on the Fit page**: “Auto-detect” looks for them, with “Click to add” a click on the spectrum puts one "
        "there, and “Type one” takes a position. Then fit again.", ("/fit",)),
    "remove_peak": Task(
        "**Peaks are removed on the Fit page**: “×” takes one out of the table and “Remove every peak” empties it. Without the tick "
        "at the start of its row a peak stays there, but it is left out of the fit. “Undo” brings a peak back. Then fit again.",
        ("/fit",)),
    "start_values": Task(
        "**Where a peak starts is written on the Fit page**, in the table of the peaks: type another position or width there, or take "
        "the fitted ones with “Use as start values”. The buttons above the table take back the last change (“Undo”) and sort the "
        "peaks (“Order by position”).", ("/fit",)),
    "limits": Task(
        "**Limits are set on the Fit page**, under the table of the peaks: switch on “Rigid limits” and type a minimum and a maximum "
        "for each peak, or fill them all in with “Limits for all peaks at once”. Without rigid limits it says there how far a peak may "
        "move from its start.", ("/fit",)),
    "name_peak": Task(
        "**A peak gets its name on the Fit page**, in the field “Name” of its row in the table of the peaks.", ("/fit",)),
    "peak_shape": Task(
        "**The shape of the peaks is chosen on the Fit page**, under “Model”: Lorentzian, Gaussian or Pseudo-Voigt, the same one for "
        "all peaks. The “Fitting engine” is chosen there as well.", ("/fit",)),
    "fit_spectrum": Task(
        "**A spectrum is fitted on the Fit page**, with the peaks of the table there. A new fit takes the place of the last one. Which "
        "spectrum of a file it is, is chosen in the “Quick viewer” at the bottom left, with “Use as sample”.", ("/fit",)),
    "fit_map": Task(
        "**All the pixels of a map are fitted on the Map page**, with the peaks and the limits of the Fit page; “Cancel” stops it. "
        "The spectra of a file without places on the sample are fitted one at a time, on the Fit page.", ("/map",)),
    "one_pixel": Task(
        "**A click on a pixel of the map opens its spectrum**, on the Map page. There “Refit this pixel” fits it again, with peaks and "
        "limits of its own if you change them, and “Restore the value of the map” takes that back.", ("/map",)),
    "map_look": Task(
        "**How a map is shown is chosen beside it, on the Map page**: the colours and their lowest and highest value under “Colour "
        "scale”, with a button that leaves out the pixels that stand out, and the box “Hide the pixels where the peak is not above the "
        "noise”. “3D Surface” and “Profile cut” stand next to “2D Heatmap”.", ("/map",)),
    "map_quantity": Task(
        "**A formula of your own is typed on the Map page**, under “Add custom parameter”: the sum, the ratio or the distance of any "
        "values of the peaks. The program then makes a map of it.", ("/map",)),
    "save_values": Task(
        "**Values are saved next to where they are shown**: those of a fit below them on the Fit page, as CSV, JSON or Excel, those of "
        "all pixels on the Map page under “Export”, and the groups and components of all spectra on the Multivariate page, as Excel.",
        ("/fit", "/map", "/multivariate")),
    "save_figure": Task(
        "**Figures are saved below them**, as PNG, SVG or HTML: that of the fit on the Fit page, those of the map on the Map page "
        "under “Export”. Titles, axes and sizes of the letters are changed there too, before saving.", ("/fit", "/map")),
    "background": Task(
        "**The background is subtracted on the Background page**: choose a method and its settings, look at the “Live preview”, and "
        "press “Apply”. “Reset” brings the measured spectra back.", ("/background",)),
    "exclude_region": Task(
        "**Parts of the spectrum are left out of the background on the Background page**, under “Excluded regions”: draw one on the "
        "spectrum with “Draw exclusion”, or type its two ends. The peaks in it stay in the spectrum.", ("/background",)),
    "cosmic_rays": Task(
        "**Cosmic rays are removed on the Background page**, with the tick “Remove cosmic rays”. Then press “Apply”.", ("/background",)),
    "crop": Task(
        "**The spectrum is cut on the Crop page**: type the two ends of the range to keep, or press “Select on chart” and click them, "
        "then press “Apply crop”. “Reset” brings the whole spectrum back.", ("/crop",)),
    "undo": Task(
        "**Each page takes its own steps back.** On the Fit page “Undo” above the table of the peaks does it, or Ctrl/Cmd+Z. A fit "
        "itself is not undone: bring the table back and fit again. “Reset” on the Background and Crop pages brings the measured "
        "spectra back, and “Restore the value of the map” on the Map page a pixel that was fitted again.",
        ("/fit", "/background", "/crop", "/map")),
    "normalise": Task(
        "**A fit and a map use the intensities as they were measured.** The height of a peak relative to another one, such as "
        "that of silicon, is a map of its own: “Add custom parameter” on the Map page. The methods of the Multivariate page can "
        "normalise every spectrum before they compare them.", ("/map", "/multivariate")),
    "calibrate": Task(
        "**The program does not move the axis of the spectra.** Fit a peak whose place is known as well, such as that of silicon at "
        "520.5 cm⁻¹: the distance of the others from it does not depend on the calibration. “Add custom parameter” on the Map "
        "page makes a map of it.", ("/fit", "/map")),
    "load_file": Task(
        "**Files are loaded on the Data page**, where it also says which ones can be read. For a very big one there is “Type the path "
        "of the file instead”, and “Advanced options” can leave out some of its spectra. The analysis that is open stays saved.", ("/",)),
    "multivariate": Task(
        "**PCA, NMF, clusters, correlations and classes are calculated on the Multivariate page**, each with its settings, such as the "
        "number of components or groups. Which spectrum belongs to which class is told under “Classes”.", ("/multivariate",)),
    "workspaces": Task(
        "**Every analysis is saved by itself** and waits in “Workspaces”, at the top of the window: open, rename, copy or delete it "
        "there. Several can be open at once, and closing a tab loses nothing.", (WORKSPACES,)),
    "presets": Task(
        "**Peaks, limits and preparation are kept together as a preset**, in “Presets” on the Fit and Settings pages: save them under a "
        "name or to a file, and use them there again on other data. Those of the last fit or map are there by themselves, as "
        "“Last used settings”, and those for some materials under “Start from a known material”.", ("/fit", "/settings")),
    "theme": Task(
        "**The button at the top right of the window** changes between the light theme, the dark one and that of the computer."),
    "references": Task(
        "**Papers are looked for after a tick at “Search papers on the internet”**, under the question on this page. Those an answer "
        "takes something from stand below it, under “Sources”: copy them there, or save them for LaTeX, Zotero, Mendeley or EndNote."),
    "program": Task(
        "**The licence, the version and the licences of the components are on the Settings page**, with the button “Quit Nitida”. A new "
        "version is offered by itself, at the bottom left. The program speaks English, but it reads questions in other languages too.",
        ("/settings",)),
    "not_offered": Task(
        "**It seems that the program has nothing for this.** It loads spectra (Data), subtracts their background and removes cosmic rays "
        "(Background), cuts them (Crop), fits their peaks (Fit) and those of whole maps (Map), compares many spectra (Multivariate) and "
        "answers questions about all this here."),
}


# Between two orders: "remove the background, then crop to 200-1800".
_THEN = (r"(?:and(?: then| also)?|then|ed?(?: poi| dopo| anche)?|poi|und(?: dann)?|dann|sowie|et(?: puis| ensuite)?|puis|ensuite|"
         r"y(?: luego| después)?|luego|después)")
_BETWEEN = re.compile(rf"\s*[,;.:!?]+\s+(?:{_THEN}\s+)?|\s+{_THEN}\s+", re.I)


def parts(question: str) -> List[str]:
    found = [part for part in _BETWEEN.split(question) if len(part) > 3]
    return found[:8] if len(found) > 1 else []


def asked(question: str, read: Optional[Callable[[str], chooser.Likely]] = None) -> List[str]:
    """The tasks a question is about: none for one about the data. ``read``: instead of the network of the program."""
    read = read or chooser.tasks
    likely = read(question)
    if not likely or likely[0][0] not in TASKS:
        return []
    whole = dict(likely)
    each = [guess for part in parts(question) for guess in read(part)[:1]]
    several = list(dict.fromkeys(name for name, sure in each if name in TASKS and sure >= PART and whole[name] >= TRACE))
    if len(several) > 1:
        return several
    found = [name for i, (name, sure) in enumerate(likely) if i == 0 or name in TASKS and sure >= ALSO]
    return [name for name in found if name != NOTHING] or found      # a page where it may be done says more
