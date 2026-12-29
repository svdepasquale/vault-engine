"""Pytest suite for scripts/contextual-prefix.py: the prefix's title, status and
scheme, and the struck text the index leaves out."""
from __future__ import annotations
import importlib.util
import json
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "contextual-prefix.py"


def load(monkeypatch, tmp_path):
    monkeypatch.setenv("WIKI_VAULT", str(tmp_path / "vault"))
    spec = importlib.util.spec_from_file_location("ctxprefix_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def page(tmp_path, name, frontmatter, body="# Heading\n\nThe thing does one job. More text."):
    path = tmp_path / "vault" / "wiki" / "things" / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{frontmatter}\n---\n\n{body}\n", encoding="utf-8")
    return path


def records(mod, path):
    out = mod.process_page(path)
    chunk_dir = mod.CHUNKS_DIR / out["address"]
    return out, [json.loads(f.read_text(encoding="utf-8")) for f in sorted(chunk_dir.glob("chunk-*.json"))]


def test_a_page_without_title_gets_its_file_name(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    _, recs = records(mod, page(tmp_path, "some-thing", "name: Some thing\ntype: entity"))
    assert recs[0]["prefix"].startswith('This passage is from the wiki page "some-thing".')
    assert "(untitled)" not in recs[0]["contextualized_text"]


def test_an_explicit_title_wins(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    _, recs = records(mod, page(tmp_path, "some-thing", 'name: Some thing\ntitle: "Chosen title"\ntype: entity'))
    assert recs[0]["prefix"].startswith('This passage is from the wiki page "Chosen title".')


@pytest.mark.parametrize("fm, tail", [
    ("status: archived", " Page status: archived."),
    ("status: Closed", " Page status: closed."),
    ('status: superseded\nrelations:\n  replaced_by: ["[[new-thing]]", "[[other|alias]]"]',
     " Page status: superseded. Replaced by: new-thing, other."),
])
def test_every_chunk_of_a_stale_page_says_so(monkeypatch, tmp_path, fm, tail):
    # A chunk is read without its page: unlabelled, a retired tool reads as current.
    mod = load(monkeypatch, tmp_path)
    body = "\n\n".join("One more sentence of the page. " * 80 for _ in range(2))
    _, recs = records(mod, page(tmp_path, "some-thing", f"name: Some thing\n{fm}\ntype: entity", body))
    assert len(recs) == 2
    for r in recs:
        assert r["prefix"].endswith(tail) and r["contextualized_text"].startswith(r["prefix"])


@pytest.mark.parametrize("fm", ["status: active", "description: no status here"])
def test_a_living_page_carries_no_status(monkeypatch, tmp_path, fm):
    mod = load(monkeypatch, tmp_path)
    _, recs = records(mod, page(tmp_path, "some-thing", f"name: Some thing\n{fm}\ntype: entity"))
    assert "Page status:" not in recs[0]["contextualized_text"]


def test_blank_lines_in_a_frontmatter_take_no_time(monkeypatch, tmp_path):
    # recall.py reads the pages it points at on every prompt, and the time went with the square of these
    mod = load(monkeypatch, tmp_path)
    started = time.process_time()
    fm, _ = mod.parse_frontmatter("---\nstatus: closed\n" + "\n" * 400_000 + "title: A\n---\n")
    assert (fm["status"], fm["title"], fm["replaced_by"]) == ("closed", "A", [])
    assert time.process_time() - started < 5


def test_struck_text_is_shown_but_not_indexed(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    body = ("The job runs ~~on the old box~~ on the new box. More text.\n\n"
            "It keeps ~~seven\ndays~~ thirty days. A stray ~~pair of marks.\n\nIt ends~~ in another paragraph.")
    _, [rec] = records(mod, page(tmp_path, "some-thing", "name: Some thing\ntype: entity", body))
    assert rec["raw_text"] == body                                   # what a retrieved chunk shows
    indexed = rec["contextualized_text"]
    assert "old box" not in indexed and "seven" not in indexed       # the page's first sentence, in the prefix, included
    assert indexed.count("on the new box.") == 2
    assert indexed.endswith("thirty days. A stray ~~pair of marks.\n\nIt ends~~ in another paragraph.")


def test_a_record_of_another_prefix_scheme_is_rewritten(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    path = page(tmp_path, "some-thing", "name: Some thing\ntype: entity")
    out, recs = records(mod, path)
    assert recs[0]["prefix_scheme"] == mod.PREFIX_SCHEME
    again, _ = records(mod, path)
    assert again["written"] == [] and again["skipped"] == 1          # unchanged page, same scheme
    chunk = mod.CHUNKS_DIR / out["address"] / "chunk-000.json"
    old = json.loads(chunk.read_text(encoding="utf-8"))
    old.pop("prefix_scheme")                                           # a record from before the field
    old["prefix"] = 'This passage is from the wiki page "(untitled)".'
    chunk.write_text(json.dumps(old), encoding="utf-8")
    third, recs = records(mod, path)
    assert third["written"] == ["chunk-000.json"]
    assert "(untitled)" not in recs[0]["prefix"]


def test_no_final_chunk_that_only_repeats_the_previous_one(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    paras = [f"Paragraph {i}: a sentence of the page that fills the chunk up to its target. " * 9 for i in range(4)]
    closes_at_the_end = mod.chunk_body("\n\n".join(paras[:3]), target_chars=2000, overlap=200)
    assert len(closes_at_the_end) == 1                      # the overlap seed alone is not a chunk
    longer = mod.chunk_body("\n\n".join(paras), target_chars=2000, overlap=200)
    assert len(longer) == 2 and longer[1].endswith(paras[3].strip())   # real text after the seed stays
