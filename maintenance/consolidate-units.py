#!/usr/bin/env python3
"""consolidate-units.py — the old pages as files, and the `args` for consolidate.workflow.js.

A consolidation agent must read the whole old page. Printed through the shell
(`git show <base>:<path>`), a page over about 30,000 characters reaches the agent
as a saved-file notice and a 2 KB preview, with no error; a file opened with Read
comes whole or as an announced first part. So the caller writes each page's blob at
the base commit to a file first, with this script, and the agents read the files:

  <out>/old/<unit>/<path>     one read-only copy per page, outside <out>/<unit>/,
                              the only directory a unit's agents may write

It prints the whole `args` object for the Workflow call:

  {"vault", "base" (full commit), "out", "date",
   "units": [{"id", "pages": [{"path", "kb", "old_file", "lines"}], "notes": ""}]}

`lines` is the number of the last non-empty line, which the workflow compares with
the last line each agent says it read. No model, no network; it reads the vault
through git and writes only under --out.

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
UNIT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
OLD_DIR = "old"   # <out>/old/: a unit may not take this name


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
    if not UNIT_ID.match(uid) or uid == OLD_DIR:
        raise BadArgument(f"unit id {uid!r}: letters, digits, '.', '_' and '-', and not '{OLD_DIR}'")
    if not paths:
        raise BadArgument(f"unit {uid!r} names no page")
    for p in paths:
        parts = Path(p).parts
        if Path(p).is_absolute() or parts[:1] != ("wiki",) or ".." in parts or not p.endswith(".md"):
            raise BadArgument(f"{p!r}: a page is a path under wiki/ ending in .md, relative to the vault")
    names = [Path(p).name for p in paths]
    if len(set(names)) != len(names):
        # The agents write each draft as <out>/<unit>/<file name>: two would collide.
        raise BadArgument(f"unit {uid!r} has two pages with the same file name")
    return uid, paths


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
        if out == VAULT or VAULT in out.parents:
            raise BadArgument(f"--out {out} is inside the vault: nothing here writes the vault")
        units = [parse_unit(u) for u in args.units]
        ids = [uid for uid, _ in units]
        if len(set(ids)) != len(ids):
            raise BadArgument("two units share an id")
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
    except BadArgument as e:
        print(str(e), file=sys.stderr)
        return 2

    result = []
    for uid, paths in units:
        pages = []
        for p in paths:
            data = blobs[p]
            old = out / OLD_DIR / uid / p
            old.parent.mkdir(parents=True, exist_ok=True)
            if old.exists():
                old.unlink()            # a second run for the same unit: the copy is read-only
            old.write_bytes(data)
            old.chmod(0o444)
            pages.append({"path": p, "kb": round(len(data) / 1024, 1), "old_file": str(old),
                          "lines": last_line(data.decode("utf-8", errors="replace"))})
        result.append({"id": uid, "pages": pages, "notes": ""})
    json.dump({"vault": str(VAULT), "base": base, "out": str(out), "date": args.date, "units": result},
              sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
