# Contributing to Nitida

Thank you for helping. You can report a mistake, propose something, or send code.

## Report a mistake

Open an [issue](https://github.com/zano97/nitida/issues) and say:

- what you did, what you expected, and what happened;
- the version of Nitida (*Settings → About*) and your system;
- if it is about a file, which instrument or program wrote it.

Issues are public. Attach a file only if everybody may see it. For a file that has to stay private, a question, or a
security problem, write to **support.nitida@gmail.com** instead.

## Propose something

Open an issue too. Tell what you want to learn from your data, not only which button is missing: often there is more than
one way to get there.

## Send code

1. For more than a small correction open an issue first, so that nobody works in vain.
2. Start Nitida from the source code, as the [README](README.md#run-it-from-the-source-code) says.
3. Add a test that fails without your change: in `backend/tests` for the engine, next to the file for the page.
4. Run `make test`, or on Windows the [commands in the README](README.md#how-it-is-made).
5. Open a pull request to `main`. GitHub runs the tests of the engine on Linux and Windows and those of the page on
   Linux, and checks that the desktop app compiles.

Two things to know:

- **A new library** needs a license that allows both the AGPL and a commercial license: MIT, BSD, Apache-2.0 and MPL-2.0
  do, GPL and AGPL do not. Name it in `backend/requirements.txt` or `frontend/package.json`, install it, run
  `.venv/bin/python scripts/licences.py`, and commit the new `frontend/public/licences.txt`.
- **A reference value of the assistant** (`backend/ai/bands.py`) needs the paper it comes from, with its DOI, in
  `backend/ai/references.py`.

## Terms for contributions

Nitida is open source under the [AGPL-3.0](LICENSE). Michele Zanotti also offers commercial licenses to those who cannot
publish their source code. For both to stay possible, by sending a contribution you agree to this:

1. You wrote it yourself, or you have the right to give it on the terms below. If a part comes from somebody else, name
   the author and the license in the pull request; code under the GPL or AGPL of others cannot go in. If you wrote it as
   part of your job, your employer agrees.
2. It becomes part of Nitida under the GNU Affero General Public License, version 3.
3. You give Michele Zanotti a permanent, irrevocable, worldwide, free and non-exclusive right to use, copy, change and
   distribute it, and to license it to others under other terms too, commercial ones included. This covers your copyright
   and those patents of yours that the contribution needs, and the right can be passed on together with Nitida.

What you wrote stays yours: you keep its copyright and may use it as you like.
