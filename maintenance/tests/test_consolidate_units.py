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
    (v / "wiki" / "sources" / "ledger.md").write_text("# a page with the ledger's name\n", encoding="utf-8")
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
    old = out / "old" / first[:12] / "u1" / "wiki" / "entities" / "a.md"
    assert args == {"vault": str(v.resolve()), "base": first, "out": str(out.resolve()), "date": "2026-01-02",
                    "units": [{"id": "u1", "notes": "", "pages": [
                        {"path": "wiki/entities/a.md", "kb": round(len(V1.encode()) / 1024, 1),
                         "old_file": str(old.resolve()), "lines": 5}]}]}
    assert old.read_bytes() == V1.encode()                       # the commit, not the working tree
    assert stat.S_IMODE(old.stat().st_mode) == 0o400            # page text: the owner's, read-only
    assert stat.S_IMODE((out / "old").stat().st_mode) == 0o700
    assert not (out / "u1").exists()                             # the unit's own directory is the agents'


def test_default_base_is_head_and_a_bare_path_names_its_unit(vault, tmp_path):
    v, _, head = vault
    r = run(v, "--out", str(tmp_path / "out"), "wiki/entities/a.md", "s=wiki/sources/b.md,wiki/sources/a.md")
    assert r.returncode == 0, r.stderr
    args = json.loads(r.stdout)
    assert args["base"] == head and [u["id"] for u in args["units"]] == ["a", "s"]
    assert Path(args["units"][0]["pages"][0]["old_file"]).read_text(encoding="utf-8") == V2
    assert [p["lines"] for p in args["units"][1]["pages"]] == [2, 1]     # no final newline: still two lines


def test_a_second_run_keeps_the_copies_of_another_base(vault, tmp_path):
    # The args of an earlier run must keep naming the version they were built on.
    v, first, head = vault
    out = tmp_path / "out"
    one = json.loads(run(v, "--out", str(out), "--base", first, "u1=wiki/entities/a.md").stdout)
    for _ in range(2):                                           # the same base twice: the copy is replaced
        r = run(v, "--out", str(out), "u1=wiki/entities/a.md")
        assert r.returncode == 0, r.stderr
    two = json.loads(r.stdout)
    assert Path(one["units"][0]["pages"][0]["old_file"]).read_text(encoding="utf-8") == V1
    assert Path(two["units"][0]["pages"][0]["old_file"]).read_text(encoding="utf-8") == V2
    assert two["base"] == head


# Every page named here exists at the base (the second commit), except where the
# case is the missing page: each case fails for the reason its message gives.
@pytest.mark.parametrize("units, message", [
    (["u1=wiki/entities/a.md", "u2=wiki/sources/missing.md"], "does not exist at"),
    (["old=wiki/entities/a.md"], "unit id 'old'"),         # the old files' own directory
    (["OLD=wiki/entities/a.md"], "unit id 'OLD'"),         # the same directory where case is ignored
    (["bad id=wiki/entities/a.md"], "unit id 'bad id'"),
    (["u1="], "names no page"),
    (["u1=entities/a.md"], "under wiki/"),
    (["u1=wiki/../wiki/entities/a.md"], "under wiki/"),
    (["u1=wiki/entities/a.txt"], "under wiki/"),
    (["u1=wiki/entities/a.md,wiki/sources/a.md"], "same file name"),     # both drafts would be <out>/u1/a.md
    (["u1=wiki/entities/a.md,wiki/sources/A.md"], "same file name"),
    (["u1=wiki/sources/ledger.md"], "the unit's ledger"),                # <out>/u1/ledger.md is the ledger
    (["u1=wiki/entities/a.md", "u1=wiki/sources/b.md"], "share an id"),
    (["u1=wiki/entities/a.md", "U1=wiki/sources/b.md"], "share an id"),
])
def test_a_bad_argument_writes_nothing(vault, tmp_path, units, message):
    v, _, head = vault
    out = tmp_path / "out"
    r = run(v, "--out", str(out), "--base", head, *units)
    assert r.returncode == 2 and r.stdout == "" and message in r.stderr
    assert not out.exists()


def test_an_absolute_page_path_is_refused(vault, tmp_path):
    v, first, _ = vault
    r = run(v, "--out", str(tmp_path / "out"), "--base", first, f"u1={v}/wiki/entities/a.md")
    assert r.returncode == 2 and not (tmp_path / "out").exists()


def test_an_unknown_base_is_refused(vault, tmp_path):
    v, _, _ = vault
    r = run(v, "--out", str(tmp_path / "out"), "--base", "no-such-commit", "wiki/entities/a.md")
    assert r.returncode == 2 and "is not a commit" in r.stderr and not (tmp_path / "out").exists()


def test_an_out_inside_the_vault_or_this_repo_is_refused(vault):
    v, _, _ = vault
    r = run(v, "--out", str(v / "scratch"), "wiki/entities/a.md")
    assert r.returncode == 2 and "inside the vault" in r.stderr and not (v / "scratch").exists()
    # Page text in the code's checkout is one `git add` away from a public repository.
    inside = SCRIPT.parent / "tests" / "no-such-scratch"
    r = run(v, "--out", str(inside), "wiki/entities/a.md")
    assert r.returncode == 2 and "vault-engine checkout" in r.stderr and not inside.exists()


def test_a_symlink_under_out_cannot_carry_a_copy_into_the_vault(vault, tmp_path):
    # An existing copy is replaced: through a link into the vault that would be a page.
    v, first, _ = vault
    out = tmp_path / "out"
    (out / "old" / first[:12]).mkdir(parents=True)
    (out / "old" / first[:12] / "u1").symlink_to(v, target_is_directory=True)
    live = v / "wiki" / "entities" / "a.md"
    before = live.read_bytes()                                   # the uncommitted version
    r = run(v, "--out", str(out), "--base", first, "u1=wiki/entities/a.md")
    assert r.returncode == 2 and "passes through a symlink" in r.stderr and r.stdout == ""
    assert live.read_bytes() == before


def test_a_symlinked_old_directory_is_refused_before_its_target_is_touched(vault, tmp_path):
    # <out>/old is made the owner's alone: through a link that would be another directory.
    v, first, _ = vault
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir(mode=0o755)
    elsewhere.chmod(0o755)
    (out / "old").symlink_to(elsewhere, target_is_directory=True)
    r = run(v, "--out", str(out), "--base", first, "u1=wiki/entities/a.md")
    assert r.returncode == 2 and "passes through a symlink" in r.stderr
    assert stat.S_IMODE(elsewhere.stat().st_mode) == 0o755 and not list(elsewhere.iterdir())


def test_a_link_to_itself_is_refused_before_any_copy_is_written(vault, tmp_path):
    # resolve() leaves a looping link as it is on newer Pythons: the check is an lstat.
    v, first, _ = vault
    out = tmp_path / "out"
    (out / "old" / first[:12]).mkdir(parents=True)
    (out / "old" / first[:12] / "u2").symlink_to("u2")
    r = run(v, "--out", str(out), "--base", first, "u1=wiki/entities/a.md", "u2=wiki/entities/a.md")
    assert r.returncode == 2 and "passes through a symlink" in r.stderr and r.stdout == ""
    assert not (out / "old" / first[:12] / "u1").exists()


def test_an_out_that_contains_the_vault_is_refused(vault, tmp_path):
    # With the vault below --out, a link under <out>/old into it would still resolve under --out.
    v, _, _ = vault
    r = run(v, "--out", str(tmp_path), "wiki/entities/a.md")
    assert r.returncode == 2 and "contains the vault" in r.stderr and not (tmp_path / "old").exists()


def test_the_vault_is_recognised_under_another_spelling(vault):
    # On a volume that ignores case the same directory has many spellings, and
    # resolve() keeps the one it was given: only an identity check sees through it.
    v, _, _ = vault
    shouted = v.parent / v.name.upper()
    if not shouted.exists():
        pytest.skip("this volume distinguishes case")
    r = run(v, "--out", str(shouted / "scratch"), "wiki/entities/a.md")
    assert r.returncode == 2 and "inside the vault" in r.stderr and not (v / "scratch").exists()


def test_a_wrong_vault_path_fails_and_creates_nothing(tmp_path):
    (tmp_path / "not-a-vault").mkdir()
    for v in (tmp_path / "absent", tmp_path / "not-a-vault"):
        r = run(v, "--out", str(tmp_path / "out"), "wiki/entities/a.md")
        assert r.returncode == 4 and "WIKI_VAULT" in r.stderr
        assert not (tmp_path / "out").exists() and not (v / "wiki").exists()
