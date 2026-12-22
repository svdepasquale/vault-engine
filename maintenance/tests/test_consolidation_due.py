"""Pytest suite for consolidation-due.py (synthetic git repo only)."""
from __future__ import annotations
import importlib.util, os, subprocess, sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "consolidation-due.py"


@pytest.fixture
def due(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("consolidation_due", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "VAULT", tmp_path)
    monkeypatch.setattr(mod, "DUE_FILE", tmp_path / ".git" / "wiki-consolidate.due")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return mod, tmp_path


def commit(repo: Path, rel: str, text: str, when: str):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    env = dict(os.environ, GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(git + ["add", rel], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "c"], check=True, env=env)


def test_baseline_is_the_consolidating_commit_body(due):
    """The consolidated version is committed the day after the date it
    declares: the baseline must be that version's body, not the journal that
    was still on disk at the end of the declared day."""
    mod, repo = due
    rel = "wiki/entities/p.md"
    commit(repo, rel, "---\nname: p\n---\n" + "journal line\n" * 1500, "2026-01-05T20:00:00")
    body = "current state\n" * 400
    fm = "---\nname: p\ndescription: " + "d" * 200 + "\nconsolidated: '2026-01-05'\n---\n"
    commit(repo, rel, fm + body, "2026-01-06T07:00:00")
    commit(repo, rel, fm + body + "one more line\n", "2026-01-08T10:00:00")
    assert mod.size_at(rel, "2026-01-05") == len(body.encode())


def test_falls_back_to_the_day_when_no_commit_wrote_the_line(due):
    mod, repo = due
    rel = "wiki/entities/q.md"
    commit(repo, rel, "---\nname: q\n---\nbody\n", "2026-01-05T20:00:00")
    assert mod.size_at(rel, "2026-01-05") == len(b"body\n")
    assert mod.size_at(rel, "2025-12-31") == 0


def page(kb: float, fm: str = "", extra: str = "") -> str:
    """A page whose body is `kb` KB long and opens with `extra`."""
    return f"---\nname: p\n{fm}---\n{extra}" + "x" * (int(kb * 1024) - len(extra) - 1) + "\n"


def dated(*days: str) -> str:
    return "".join(f"## Session of {d}\n\ntext\n\n" for d in days)


CONSOLIDATED = "consolidated: 2026-01-05\n"
JOURNAL = dated("2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-06")


@pytest.mark.parametrize("then, now, named", [
    (10, 15, True),        # half again and 5 KB more
    (10, 14.9, False),
    (4, 8, False),         # doubled, but 4 KB
    (100, 120, True),      # 20 KB more, far from half again
    (100, 119.9, False),
])
def test_a_consolidated_page_is_due_on_its_growth(due, then, now, named):
    mod, repo = due
    rel = "wiki/entities/p.md"
    commit(repo, rel, page(then, CONSOLIDATED), "2026-01-05T20:00:00")
    commit(repo, rel, page(now, CONSOLIDATED), "2026-02-01T10:00:00")
    [row] = mod.scan()
    assert row["reason"] == (f"grew {then:.0f}->{now:.0f} KB since consolidated 2026-01-05" if named else "")


def test_a_consolidated_page_is_due_on_new_dated_sections(due):
    # Counted from the consolidation on: the five it already had are history the pass kept.
    mod, repo = due
    old = page(30, CONSOLIDATED, JOURNAL.replace("2026-01-06", "2026-01-05"))
    commit(repo, "wiki/entities/two.md", old, "2026-01-05T20:00:00")
    commit(repo, "wiki/entities/three.md", old, "2026-01-05T20:00:00")
    (repo / "wiki/entities/two.md").write_text(old + dated("2026-01-08", "2026-01-09"), encoding="utf-8")
    (repo / "wiki/entities/three.md").write_text(old + dated("2026-01-08", "2026-01-09", "2026-01-10"), encoding="utf-8")
    assert {r["page"]: r["reason"] for r in mod.scan()} == {
        "wiki/entities/two.md": "", "wiki/entities/three.md": "3 dated sections since consolidated 2026-01-05"}


@pytest.mark.parametrize("text, named", [
    (page(15, extra=JOURNAL), True),
    (page(15, extra="~~gone~~ " * 10), True),
    (page(14.9, extra=JOURNAL), False),                          # small: cheap to read as it is
    (page(140, extra=dated("2026-01-01", "2026-01-02")), False), # large, and no journal
    (page(35, extra="~~gone~~ " * 9 + "#### 2026-01-01\n" * 9), False),
    (page(15, "status: Archived\n", JOURNAL), None),             # not scanned at all
    (page(15, "index: false\n", JOURNAL), None),
])
def test_a_page_never_consolidated_is_due_when_it_reads_as_a_journal(due, text, named):
    mod, repo = due
    path = repo / "wiki/runbooks/p.md"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    reason = "journal-shaped, never consolidated" if named else ""
    assert [r["reason"] for r in mod.scan()] == ([] if named is None else [reason])


def test_only_current_state_pages_are_scanned(due):
    mod, repo = due
    for rel in ("entities/a", "sources/b", "runbooks/c", "entities/_index", "meta/2026-01-06-notes", "d"):
        path = repo / "wiki" / f"{rel}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page(15, extra=JOURNAL), encoding="utf-8")
    assert [r["page"] for r in mod.scan()] == ["wiki/entities/a.md", "wiki/sources/b.md", "wiki/runbooks/c.md"]


def test_write_lists_the_due_pages_for_the_hook_and_empties_the_list_after(due, monkeypatch, capsys):
    mod, repo = due
    pages = repo / "wiki/entities"
    pages.mkdir(parents=True)
    # Largest first, not in path order: the SessionStart hook shows only the top of the list.
    (pages / "a-small.md").write_text(page(16, extra=JOURNAL), encoding="utf-8")
    (pages / "b-large.md").write_text(page(40, extra=JOURNAL + "~~gone~~"), encoding="utf-8")
    (pages / "fine.md").write_text(page(40), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["consolidation-due.py", "--write"])
    assert mod.main() == 0
    assert mod.DUE_FILE.read_text(encoding="utf-8") == (
        "wiki/entities/b-large.md\t40\t5\t1\tjournal-shaped, never consolidated\n"
        "wiki/entities/a-small.md\t16\t5\t0\tjournal-shaped, never consolidated\n")
    assert "fine.md" not in capsys.readouterr().out
    for name in ("a-small", "b-large"):
        (pages / f"{name}.md").unlink()
    assert mod.main() == 0
    assert capsys.readouterr().out == "nothing due\n" and mod.DUE_FILE.read_text(encoding="utf-8") == ""
