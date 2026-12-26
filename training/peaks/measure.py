"""
What the search in papers says about peaks whose names are known.

    python training/peaks/measure.py training/peaks/blind_2.json <folder>           asks the catalogues, keeps their replies
    python training/peaks/measure.py training/peaks/blind_2.json <folder> --again   the kept replies, read by another version

For every place: what is expected, then what the user sees after the abstracts and after the whole articles.
Whether the names are right is for a person to judge: papers call the same vibration by many names.
"""

import argparse
import asyncio
import hashlib
import json
import pathlib
import sys

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "backend"))
from ai import literature, peak_lookup, reports  # noqa: E402


def keep_replies(folder: pathlib.Path, again: bool) -> list:
    """The replies that were needed and not kept are in the list that comes back."""
    ask, missing = literature._get, []

    async def get(service, path="", **params):
        question = json.dumps([service, path, sorted(params.items())])
        kept = folder / hashlib.sha256(question.encode()).hexdigest()[:24]
        if not again:
            kept.write_bytes(await ask(service, path, **params))
        elif not kept.exists():
            missing.append(question)
            raise httpx.RequestError("not kept")
        return kept.read_bytes()

    literature._get = get
    return missing


async def look_up(entry: dict) -> None:
    look = peak_lookup.of(entry["material"])
    known = {peak["position"]: peak["expected"] for peak in entry.get("peaks", [])}
    known |= {trap["position"]: f"NOT OF THIS MATERIAL: {trap['belongs_to']}" for trap in entry.get("traps", [])}
    seen = lambda: {place: reports._what_papers_say(look.told(place), place in look.unread(list(known)), look.material.below) for place in known}
    problem = ""
    try:
        await look.in_abstracts(list(known))
        first = seen()
        await look.in_articles(look.unread(list(known)))
    except literature.LiteratureUnavailable as reason:
        problem, first = str(reason), seen()
    print(f"\n{entry['material']}  ({len(look.readings)} papers, {' and '.join(look.catalogues)}) {problem}")
    for place, now in seen().items():
        print(f"  {place:7}  {known[place]}\n           abstracts: {first[place]}\n           articles:  {now}")
        for quote in look.told(place).quotes:
            print(f"             \"{quote.text}\" ({quote.reference.authors.split(',')[0]} {quote.reference.year})")


async def main() -> None:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("places", type=pathlib.Path)
    options.add_argument("folder", type=pathlib.Path)
    options.add_argument("--again", action="store_true")
    options = options.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    missing = keep_replies(options.folder, options.again)
    for entry in json.loads(options.places.read_text(encoding="utf-8")):
        await look_up(entry)
    if missing:
        print(f"\nNot in the folder: {len(missing)} replies. The service did not answer then, or this version asks something else.")


asyncio.run(main())
