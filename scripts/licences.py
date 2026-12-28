"""
Write frontend/public/licences.txt: the licence of Nitida, what it is made of, and the licences of that.

    python scripts/licences.py        with the Python of the backend, after "npm install" in frontend

Settings shows the text. Run it again when a component is added or removed.
"""

import html
import json
import re
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "frontend" / "public" / "licences.txt"
OWN = ROOT / "scripts" / "licences"         # texts of what comes from neither pip nor npm
# npm packages without the text, and one of the same authors that has it.
SAME_AUTHORS = {"@radix-ui": "@radix-ui/react-dialog", "react-remove-scroll-bar": "react-remove-scroll"}
NITIDA = """\
Nitida
Copyright (C) 2026 Michele Zanotti

Nitida is free software: you can redistribute it and/or modify it under the terms of version 3 of the GNU Affero
General Public License as published by the Free Software Foundation.

Nitida is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the license below for more details.

The source code of Nitida is at https://github.com/zano97/nitida
"""
A_LICENCE = re.compile(r"(licen[cs]e|copying|notice|copyright)[^/]*$", re.I)


def normal(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def text_of(files):
    return "\n\n".join(dict.fromkeys(file.read_text("utf-8", "replace").strip() for file in files))


def of_python():
    """(name and version, address, licence, text) of the requirements and of what they require."""
    wanted = [line.split("#")[0].strip() for line in (ROOT / "backend/requirements.txt").read_text("utf-8").split("# --- Testing")[0].splitlines()]
    left, seen = [Requirement(line) for line in wanted if line], {}
    while left:
        wish = left.pop()
        name = normal(wish.name)
        if name in seen and wish.extras <= seen[name]:
            continue
        seen[name] = {*seen.get(name, ()), *wish.extras}
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            if not (OWN / f"{name}.txt").is_file():
                print("not installed here:", name)
            continue
        left += [need for line in package.requires or () if not (need := Requirement(line)).marker
                 or any(need.marker.evaluate({"extra": extra}) for extra in {"", *wish.extras})]
    for name in sorted(seen):
        try:
            package = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        if (OWN / f"{name}.txt").is_file():
            continue
        info = package.metadata
        files = [Path(package.locate_file(file)) for file in package.files or ()
                 if ".dist-info/" in str(file).replace("\\", "/") and (A_LICENCE.search(file.name) or "/licenses/" in str(file))]
        links = dict(line.lower().split(", ", 1) for line in info.get_all("Project-URL") or ())
        address = next((links[name] for name in ("homepage", "home", "source", "source code", "repository") if name in links),
                       info.get("Home-page") or next(iter(links.values()), ""))
        kinds = [c.split(" :: ")[-1] for c in info.get_all("Classifier") or () if c.startswith("License ::")]
        licence = info.get("License-Expression") or ", ".join(kinds) or info.get("License", "").split("\n")[0][:80]
        yield f"{info['Name']} {package.version}", address, licence, text_of(files)


def in_readme(folder):
    """The text of a package that has it only at the end of its README, before the addresses of the links."""
    readme = folder / "README.md"
    parts = re.split(r"^(?:#+ *)?licen[cs]e *\n(?:-+ *\n)?", readme.read_text("utf-8") if readme.is_file() else "", flags=re.I | re.M)
    return html.unescape(re.split(r"^\[.+\]: ", parts[-1], flags=re.M)[0]).strip() if len(parts) > 1 else ""


def of_npm():
    page = ROOT / "frontend"
    modules = page / "node_modules"
    left, seen = [(page, name) for name in json.loads((page / "package.json").read_text("utf-8"))["dependencies"]], {}
    while left:
        inside, name = left.pop()
        # Where Node looks for it: next to the package that needs it, then in every folder around that.
        around = [inside, *(folder for folder in inside.parents if folder.is_relative_to(page))]
        folder = next((f for a in around if ((f := a / "node_modules" / name) / "package.json").is_file()), None)
        if folder is None or folder in seen:
            continue
        package = seen[folder] = json.loads((folder / "package.json").read_text("utf-8"))
        left += [(folder, need) for need in package.get("dependencies", {})]
    for folder, package in sorted(seen.items(), key=lambda item: item[1]["name"]):
        where = package.get("homepage") or package.get("repository") or ""
        where = re.sub(r"^git\+|\.git$", "", where if isinstance(where, str) else where.get("url", ""))
        for place in (folder, modules / SAME_AUTHORS.get(package["name"].split("/")[0], "")):
            files = [f for f in sorted(place.iterdir()) if f.is_file() and A_LICENCE.search(f.stem) and not f.name.startswith(".")]
            if files:
                break
        yield f"{package['name']} {package['version']}", where, package.get("license", ""), text_of(files) or in_readme(folder)


def of_others():
    """Each file starts with name, address and licence, one per line."""
    for file in sorted(OWN.glob("[!.]*.txt")):
        name, address, licence, text = file.read_text("utf-8").split("\n", 3)
        yield name, address, licence, text.strip()
    python = Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt"
    yield f"Python {sys.version.split()[0]}", "https://www.python.org", "PSF-2.0", text_of([python] if python.is_file() else [])


def main():
    components = [*of_others(), *of_python(), *of_npm()]
    same = {}                               # many share the very same text
    for name, address, licence, text in components:
        same.setdefault(re.sub(r"\s+", " ", text) or name, (text, []))[1].append(f"{name}   {licence}   {address}".rstrip())
    line = "=" * 100 + "\n"
    parts = [NITIDA, line + (ROOT / "LICENSE").read_text("utf-8"),
             line + "Nitida contains these components. Thank you to everybody who made them.\n"]
    for text, names in same.values():
        parts.append(line + "\n".join(names) + (f"\n\n{text}\n" if text else "\n"))
    FILE.write_text("\n".join(parts), "utf-8")
    without = [name for name, _, _, text in components if not text]
    print(f"{len(components)} components, {len(same)} texts, {FILE.stat().st_size / 1000:.0f} kB; without a text: {', '.join(without) or 'none'}")


if __name__ == "__main__":
    main()
