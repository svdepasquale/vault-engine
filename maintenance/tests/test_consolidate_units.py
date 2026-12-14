"""consolidate-units.py: the old pages as files and the workflow's args, from a
scratch git repo. It reads the base commit, not the working tree, writes only under
--out, and writes nothing at all when an argument is wrong."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "consolidate-units.py"
V1 = "# A\n\nfirst — perché\n\nlast line of v1\n\n\n"      # last non-empty line: 5
V2 = "# A\n\nsecond version\n"


def git(vault, *args):
    r = subprocess.run(["git", "-C", str(vault), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


@pytest.fixture
def vault(tmp_path):
    v = tmp_path / "vault"
    (v / "wiki" / "entities").mkdir(parents=True)
    (v / "wiki" / "sources").mkdir()
    git(v, "init", "-q")
    (v / "wiki" / "entities" / "a.md").write_text(V1, encoding="utf-8")
    git(v, "add", "-A"); git(v, "commit", "-qm", "one")
    first = git(v, "rev-parse", "HEAD")
    (v / "wiki" / "entities" / "a.md").write_text(V2, encoding="utf-8")
    (v / "wiki" / "sources" / "b.md").write_text("# B\nno newline at the end", encoding="utf-8")
    (v / "wiki" / "sources" / "a.md").write_text("# another a\n", encoding="utf-8")
    git(v, "add", "-A"); git(v, "commit", "-qm", "two")
    (v / "wiki" / "entities" / "a.md").write_text("# A\n\nuncommitted\n", encoding="utf-8")
    return v, first, git(v, "rev-parse", "HEAD")


def run(vault, *args):
    env = {**os.environ, "WIKI_VAULT": str(vault)}
    return subprocess.run([sys.executable, str(SCRIPT), *args], env=env, capture_output=True, text=True, check=False)


def test_it_writes_the_base_version_and_prints_the_args(vault, tmp_path):
    v, first, _ = vault
    out = tmp_path / "out"
    r = run(v, "--out", str(out), "--base", first[:10], "--date", "2026-01-02", "u1=wiki/entities/a.md")
    assert r.returncode == 0, r.stderr
    args = json.loads(r.stdout)
    old = out / "old" / "u1" / "wiki" / "entities" / "a.md"
    assert args == {"vault": str(v.resolve()), "base": first, "out": str(out.resolve()), "date": "2026-01-02",
                    "units": [{"id": "u1", "notes": "", "pages": [
                        {"path": "wiki/entities/a.md", "kb": round(len(V1.encode()) / 1024, 1),
                         "old_file": str(old.resolve()), "lines": 5}]}]}
    assert old.read_bytes() == V1.encode()                       # the commit, not the working tree
    assert stat.S_IMODE(old.stat().st_mode) == 0o444
    assert not (out / "u1").exists()                             # the unit's own directory is the agents'


def test_default_base_is_head_and_a_bare_path_names_its_unit(vault, tmp_path):
    v, _, head = vault
    r = run(v, "--out", str(tmp_path / "out"), "wiki/entities/a.md", "s=wiki/sources/b.md,wiki/sources/a.md")
    assert r.returncode == 0, r.stderr
    args = json.loads(r.stdout)
    assert args["base"] == head and [u["id"] for u in args["units"]] == ["a", "s"]
    assert Path(args["units"][0]["pages"][0]["old_file"]).read_text(encoding="utf-8") == V2
    assert [p["lines"] for p in args["units"][1]["pages"]] == [2, 1]     # no final newline: still two lines


def test_a_second_run_replaces_the_read_only_copy(vault, tmp_path):
    v, first, _ = vault
    out = tmp_path / "out"
    assert run(v, "--out", str(out), "--base", first, "u1=wiki/entities/a.md").returncode == 0
    r = run(v, "--out", str(out), "u1=wiki/entities/a.md")
    assert r.returncode == 0, r.stderr
    assert (out / "old" / "u1" / "wiki" / "entities" / "a.md").read_text(encoding="utf-8") == V2


@pytest.mark.parametrize("units", [
    ["u1=wiki/entities/a.md", "u2=wiki/sources/b.md"],     # b.md does not exist at the first commit
    ["old=wiki/entities/a.md"],                            # the old files' own directory
    ["bad id=wiki/entities/a.md"],
    ["u1="],
    ["u1=entities/a.md"],
    ["u1=wiki/../wiki/entities/a.md"],
    ["u1=wiki/entities/a.txt"],
    ["u1=wiki/entities/a.md,wiki/sources/a.md"],           # both drafts would be <out>/u1/a.md
    ["u1=wiki/entities/a.md", "u1=wiki/entities/a.md"],
])
def test_a_bad_argument_writes_nothing(vault, tmp_path, units):
    v, first, _ = vault
    out = tmp_path / "out"
    r = run(v, "--out", str(out), "--base", first, *units)
    assert r.returncode == 2 and r.stdout == "" and r.stderr.strip()
    assert not out.exists()


def test_an_absolute_page_path_is_refused(vault, tmp_path):
    v, first, _ = vault
    r = run(v, "--out", str(tmp_path / "out"), "--base", first, f"u1={v}/wiki/entities/a.md")
    assert r.returncode == 2 and not (tmp_path / "out").exists()


def test_an_unknown_base_or_an_out_inside_the_vault_is_refused(vault, tmp_path):
    v, _, _ = vault
    r = run(v, "--out", str(tmp_path / "out"), "--base", "no-such-commit", "wiki/entities/a.md")
    assert r.returncode == 2 and not (tmp_path / "out").exists()
    r = run(v, "--out", str(v / "scratch"), "wiki/entities/a.md")
    assert r.returncode == 2 and "inside the vault" in r.stderr and not (v / "scratch").exists()


def test_a_wrong_vault_path_fails_and_creates_nothing(tmp_path):
    (tmp_path / "not-a-vault").mkdir()
    for v in (tmp_path / "absent", tmp_path / "not-a-vault"):
        r = run(v, "--out", str(tmp_path / "out"), "wiki/entities/a.md")
        assert r.returncode == 4 and "WIKI_VAULT" in r.stderr
        assert not (tmp_path / "out").exists() and not (v / "wiki").exists()
