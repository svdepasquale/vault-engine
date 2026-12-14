#!/usr/bin/env python3
"""consolidate-units.py — the old pages as files, and the `args` for consolidate.workflow.js.

A consolidation agent must read the whole old page. Printed through the shell
(`git show <base>:<path>`), a page over about 30,000 characters reaches the agent
as a saved-file notice and a 2 KB preview, with no error; a file opened with Read
comes whole or as an announced first part. So the caller writes each page's blob at
the base commit to a file first, with this script, and the agents read the files:

  <out>/old/<base>/<unit>/<path>   one copy per page, readable by its owner only
                                   and outside <out>/<unit>/, the only directory a
                                   unit's agents may write; <base> is the commit's
                                   first 12 characters, so the args of an earlier
                                   run keep naming the version they were built on

It prints the whole `args` object for the Workflow call:

  {"vault", "base" (full commit), "out", "date",
   "units": [{"id", "pages": [{"path", "kb", "old_file", "lines"}], "notes": ""}]}

`lines` is the number of the last non-empty line, which the workflow compares with
the last line each agent says it read. No model, no network; it reads the vault
through git and writes only under --out. --out may not be inside the vault or this
repository, nor contain either (page text has no place in the code's checkout, and
nothing here writes the vault); the directories are compared by identity, since on
a volume that ignores case two spellings name one directory. A symlink anywhere on
the way to a copy is refused, because an existing copy is replaced.

Usage:
  consolidate-units.py --out DIR [--base COMMIT] [--date YYYY-MM-DD] UNIT [UNIT ...]
    UNIT   id=wiki/a.md[,wiki/b.md]   or a bare wiki/a.md (the id is the file's stem)
Exit: 0 printed, 2 a bad argument or a page missing at the base (nothing written),
      4 WIKI_VAULT has no wiki/ directory (nothing written).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

# Data and code are separate repos: this file belongs to vault-engine, the vault
# it works on is WIKI_VAULT (default ~/projects/knowledge-vault).
VAULT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
ENGINE = Path(__file__).resolve().parent.parent
UNIT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
OLD_DIR = "old"        # <out>/old/: a unit may not take this name
LEDGER = "ledger.md"   # each unit's ledger is written beside its drafts


class BadArgument(Exception):
    pass


def git(*args):
    return subprocess.run(["git", "-C", str(VAULT), *args], capture_output=True, check=False)


def last_line(text):
    """Number of the last non-empty line, counted as Read numbers them (from 1)."""
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    return len(lines)


def parse_unit(spec):
    uid, sep, rest = spec.partition("=")
    paths = [p for p in (rest if sep else spec).split(",") if p]
    if not sep:
        uid = Path(spec).stem
    if not UNIT_ID.match(uid) or uid.lower() == OLD_DIR:
        raise BadArgument(f"unit id {uid!r}: letters, digits, '.', '_' and '-', and not '{OLD_DIR}'")
    if not paths:
        raise BadArgument(f"unit {uid!r} names no page")
    for p in paths:
        parts = Path(p).parts
        if Path(p).is_absolute() or parts[:1] != ("wiki",) or ".." in parts or not p.endswith(".md"):
            raise BadArgument(f"{p!r}: a page is a path under wiki/ ending in .md, relative to the vault")
    # The agents write each draft as <out>/<unit>/<file name>, beside the unit's
    # ledger; names are compared without case, as the usual macOS volume does.
    names = [Path(p).name.lower() for p in paths]
    if LEDGER in names:
        raise BadArgument(f"unit {uid!r}: a page named {LEDGER} would collide with the unit's ledger")
    if len(set(names)) != len(names):
        raise BadArgument(f"unit {uid!r} has two pages with the same file name")
    return uid, paths


def within(path: Path, root: Path) -> bool:
    """True when path is root or lies under it, by identity and not by spelling:
    resolve() keeps the case it was given, so on a volume that ignores case a string
    comparison lets the same directory through. path need not exist yet; any
    other error while looking is raised, so that an unreadable directory stops the
    run instead of passing as a different one."""
    missing = (FileNotFoundError, NotADirectoryError)
    try:
        target = os.stat(root)
    except missing:
        return False
    for p in (path, *path.parents):
        try:
            if os.path.samestat(os.stat(p), target):
                return True
        except missing:        # p does not exist yet
            continue
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("units", nargs="+", metavar="UNIT", help="id=wiki/a.md[,wiki/b.md] or wiki/a.md")
    ap.add_argument("--out", required=True, help="scratch directory of the run (outside the vault)")
    ap.add_argument("--base", default="HEAD", help="commit whose versions are consolidated (default HEAD)")
    ap.add_argument("--date", default=datetime.date.today().isoformat(), help="the pass's date (default today)")
    args = ap.parse_args(argv)

    if not (VAULT / "wiki").is_dir():
        print(f"no wiki/ under {VAULT}: check WIKI_VAULT", file=sys.stderr)
        return 4
    out = Path(args.out).expanduser().resolve()
    try:
        for root, why in ((VAULT, "the vault: nothing here writes the vault"),
                          (ENGINE, "the vault-engine checkout: page text has no place in the code's repository")):
            if within(out, root):
                raise BadArgument(f"--out {out} is inside {why}")
            if within(root, out):
                raise BadArgument(f"--out {out} contains {why}")
        units = [parse_unit(u) for u in args.units]
        ids = [uid.lower() for uid, _ in units]
        if len(set(ids)) != len(ids):
            raise BadArgument("two units share an id (compared without case: each id is a directory)")
        rev = git("rev-parse", "--verify", "--quiet", f"{args.base}^{{commit}}")
        if rev.returncode != 0:
            raise BadArgument(f"--base {args.base!r} is not a commit of {VAULT}")
        base = rev.stdout.decode().strip()
        # Read every blob before writing any file: a missing page leaves nothing behind.
        blobs = {}
        for _, paths in units:
            for p in paths:
                blob = git("cat-file", "blob", f"{base}:{p}")
                if blob.returncode != 0:
                    raise BadArgument(f"{p} does not exist at {base[:12]}")
                if not blob.stdout.strip():
                    raise BadArgument(f"{p} is empty at {base[:12]}")
                blobs[p] = blob.stdout
        # Where each copy goes. An existing copy is replaced and <out>/old is made
        # the owner's alone, so no part of the way there may be a symlink: one into
        # the vault would replace a page, one elsewhere would change what it points at.
        dests = {}
        for uid, paths in units:
            for p in paths:
                dest = out / OLD_DIR / base[:12] / uid / p
                for part in (dest, *dest.parents):
                    if part == out:         # out itself is already resolved
                        break
                    if part.is_symlink():   # lstat: a link to itself or to nothing counts too
                        raise BadArgument(f"{dest} passes through a symlink ({part}): remove it")
                dests[uid, p] = dest
    except BadArgument as e:
        print(str(e), file=sys.stderr)
        return 2

    result = []
    for uid, paths in units:
        pages = []
        for p in paths:
            data = blobs[p]
            old = dests[uid, p]
            old.parent.mkdir(parents=True, exist_ok=True)
            (out / OLD_DIR).chmod(0o700)    # page text: the owner's only, whatever the umask
            if old.exists():
                old.unlink()                # a second run on the same base: the copy is read-only
            with os.fdopen(os.open(old, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400), "wb") as fh:
                fh.write(data)
            pages.append({"path": p, "kb": round(len(data) / 1024, 1), "old_file": str(old),
                          "lines": last_line(data.decode("utf-8", errors="replace"))})
        result.append({"id": uid, "pages": pages, "notes": ""})
    json.dump({"vault": str(VAULT), "base": base, "out": str(out), "date": args.date, "units": result},
              sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
