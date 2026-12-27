"""Pytest suite for eval/run-eval.py: a fused rerank that lost a model is
reported, not read as a fused measurement (a stub retrieve.py, no index)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

RUN_EVAL = Path(__file__).resolve().parent.parent.parent / "eval" / "run-eval.py"

STUB = '''import json, sys
print("bm25: 1 hits", file=sys.stderr)
print("model(s) model-b not available \\u2014 reranking with model-a", file=sys.stderr)
print(json.dumps({"strategy": "bm25+rerank:cosine:model-a",
                  "candidates": [{"page": "wiki/x.md", "text": "t", "score": 0.5}]}))
'''


def test_a_fused_run_that_lost_a_model_says_so(tmp_path):
    engine = tmp_path / "engine"
    (engine / "eval").mkdir(parents=True)
    (engine / "scripts").mkdir()
    shutil.copy(RUN_EVAL, engine / "eval" / "run-eval.py")
    (engine / "scripts" / "retrieve.py").write_text(STUB, encoding="utf-8")
    vault = tmp_path / "vault"
    (vault / "eval").mkdir(parents=True)
    (vault / "eval" / "goldset.json").write_text(
        json.dumps([{"q": "where is x", "gold": ["wiki/x.md"]}]), encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py")],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True)
    assert "WARN: the rerank ran without a configured model" in out.stdout
    assert "model(s) model-b not available" in out.stdout
    assert "strategy=bm25+rerank:cosine:model-a" in out.stdout


def _indexed_vault(tmp_path, pages, gold_sets):
    """A vault whose BM25 index holds one chunk per page, and its gold sets."""
    vault = tmp_path / "vault"
    (vault / "eval").mkdir(parents=True)
    (vault / "wiki").mkdir()
    (vault / ".vault-meta" / "bm25").mkdir(parents=True)
    docs = {}
    for i, (name, created) in enumerate(pages):
        fm = f"---\nname: {name}\n" + (f"created: {created}\n" if created else "") + "---\n\nbody\n"
        (vault / "wiki" / f"{name}.md").write_text(fm, encoding="utf-8")
        cdir = vault / ".vault-meta" / "chunks" / f"syn-{i:06d}"
        cdir.mkdir(parents=True)
        (cdir / "chunk-000.json").write_text(json.dumps({"page_path": f"wiki/{name}.md"}), encoding="utf-8")
        docs[f"syn-{i:06d}:0"] = {"path": f".vault-meta/chunks/syn-{i:06d}/chunk-000.json", "dl": 1, "input_hash": f"h{i}"}
    (vault / ".vault-meta" / "bm25" / "index.json").write_text(json.dumps({"docs": docs}), encoding="utf-8")
    for fname, items in gold_sets.items():
        (vault / "eval" / fname).write_text(json.dumps(items), encoding="utf-8")
    return vault


PAGES = [("x", "2026-01-01"), ("y", "2026-02-01"), ("z", "2026-11-01"), ("w", None), ("v", "2026-11-01")]
SETS = {"goldset.json": [{"q": "where is x", "gold": ["wiki/x.md"]}],
        "goldset-multi.json": [{"id": "m1", "q": "x and y", "required": ["wiki/y.md"]}]}
LINE = "coverage: 1 of 5 indexed pages are a target of this set, 2 of any gold set in eval/"


def test_uncovered_lists_the_pages_no_set_targets_newest_first(tmp_path):
    vault = _indexed_vault(tmp_path, PAGES, SETS)
    out = subprocess.run([sys.executable, str(RUN_EVAL), "--uncovered"],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True).stdout
    assert out.startswith(LINE + "; 3 pages no set targets")
    listed = [ln.split()[-1] for ln in out.splitlines()[1:]]
    assert listed == ["wiki/v.md", "wiki/z.md", "wiki/w.md"]     # newest first, the undated last
    assert "undated" in out.splitlines()[-1]


def test_every_run_prints_the_coverage_line(tmp_path):
    engine = tmp_path / "engine"
    (engine / "eval").mkdir(parents=True)
    (engine / "scripts").mkdir()
    shutil.copy(RUN_EVAL, engine / "eval" / "run-eval.py")
    (engine / "scripts" / "retrieve.py").write_text(STUB, encoding="utf-8")
    vault = _indexed_vault(tmp_path, PAGES, SETS)
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py")],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True).stdout
    assert "  " + LINE in out


FAILING_STUB = '''import json, sys
q = sys.argv[1]
if q == "where is b":
    print("retrieve exploded", file=sys.stderr)
    sys.exit(10)
print(json.dumps({"strategy": "bm25+rerank:cosine:model-a",
                  "candidates": [{"page": "wiki/a.md", "text": "the new fact", "score": 0.5}]}))
'''


MARKER_STUB = '''import json, sys
open(__MARKER__, "w").write("retrieve ran")
print(json.dumps({"strategy": "bm25+rerank:cosine:model-a",
                  "candidates": [{"page": "wiki/x.md", "text": "t", "score": 0.5}]}))
'''


def _stub_engine(tmp_path, stub):
    """An engine copy whose scripts/retrieve.py is `stub`, plus a one-item gold set."""
    engine = tmp_path / "engine"
    (engine / "eval").mkdir(parents=True)
    (engine / "scripts").mkdir()
    shutil.copy(RUN_EVAL, engine / "eval" / "run-eval.py")
    (engine / "scripts" / "retrieve.py").write_text(stub, encoding="utf-8")
    vault = tmp_path / "vault"
    (vault / "eval").mkdir(parents=True)
    (vault / "eval" / "goldset.json").write_text(
        json.dumps([{"q": "where is x", "gold": ["wiki/x.md"]}]), encoding="utf-8")
    return engine, vault


def test_a_mistyped_compare_path_fails_before_the_run(tmp_path):
    engine, vault = _stub_engine(tmp_path, MARKER_STUB.replace("__MARKER__", repr(str(tmp_path / "ran"))))
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"),
                          "--save", str(tmp_path / "out.json"),
                          "--compare", str(tmp_path / "missing.json")],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True)
    assert out.returncode != 0
    assert not (tmp_path / "ran").exists()          # no query was run
    assert not (tmp_path / "out.json").exists()     # --save was never reached


def test_compare_against_the_file_this_run_saves(tmp_path):
    engine, vault = _stub_engine(tmp_path, STUB)
    same = tmp_path / "same.json"
    env = {**os.environ, "WIKI_VAULT": str(vault)}
    subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"), "--save", str(same)],
                   env=env, capture_output=True, text=True, check=True)
    # For the second run another page ranks above the gold one: rank 1 -> 2.
    (engine / "scripts" / "retrieve.py").write_text(STUB.replace(
        '"candidates": [', '"candidates": [{"page": "wiki/other.md", "text": "t", "score": 0.9}, '),
        encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"),
                          "--save", str(same), "--compare", str(same)],
                         env=env, capture_output=True, text=True, check=True)
    assert "CHANGED vs same.json" in out.stdout
    assert "1 of 1 queries" in out.stdout
    assert "rank 1 → 2" in out.stdout
    assert "better 0, worse 1 at R@1 (sign test p = 1.000)" in out.stdout
    assert [r["rank"] for r in json.loads(same.read_text(encoding="utf-8"))["rows"]] == [2]
    # A third run gives what the second one saved: no query is listed as changed.
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"), "--compare", str(same)],
                         env=env, capture_output=True, text=True, check=True)
    assert "0 of 1 queries" in out.stdout
    assert "better 0, worse 0 at R@1 (sign test p = 1.000)" in out.stdout


def test_a_failed_retrieve_counts_in_every_metric_and_fails_the_run(tmp_path):
    engine = tmp_path / "engine"
    (engine / "eval").mkdir(parents=True)
    (engine / "scripts").mkdir()
    shutil.copy(RUN_EVAL, engine / "eval" / "run-eval.py")
    (engine / "scripts" / "retrieve.py").write_text(FAILING_STUB, encoding="utf-8")
    vault = tmp_path / "vault"
    (vault / "eval").mkdir(parents=True)
    (vault / "eval" / "goldset.json").write_text(json.dumps([
        {"q": "where is a", "gold": ["wiki/a.md"], "current": ["new fact"], "stale": ["old fact"]},
        {"q": "where is b", "gold": ["wiki/b.md"], "current": ["new fact"], "stale": ["old fact"]},
    ]), encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py")],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True)
    assert out.returncode != 0
    assert "failed=1" in out.stdout
    assert "WARN: 1 queries failed" in out.stdout
    assert "R@1=0.50  R@3=0.50  MRR=0.500" in out.stdout     # R@3 once: the window is 3
    assert "KU@1=0.50  KU-order=0.50  (n=2;" in out.stdout
    misses = out.stdout.split("MISSES:", 1)[1]
    assert "where is b" in misses


RANK_STUB = '''import json, sys
q = sys.argv[1]
n = int(q.split()[-1])
pages = ["wiki/q%d.md" % n] if n < 4 else ["wiki/other.md", "wiki/q%d.md" % n]
print(json.dumps({"strategy": "bm25+rerank:cosine:model-a",
                  "candidates": [{"page": p, "text": "t", "score": 0.5} for p in pages]}))
'''


def test_compare_tallies_the_moves_at_each_cut_with_a_sign_test(tmp_path):
    engine, vault = _stub_engine(tmp_path, RANK_STUB)
    gold = [{"q": f"query {i}", "gold": [f"wiki/q{i}.md"]} for i in range(10)]
    (vault / "eval" / "goldset.json").write_text(json.dumps(gold), encoding="utf-8")
    # Saved run: queries 0-3 at rank 2, 4-9 at rank 1. This run: 0-3 at 1, 4-9 at 2.
    saved = tmp_path / "before.json"
    saved.write_text(json.dumps({"top": 3, "rows": [
        {"q": f"query {i}", "rank": 2 if i < 4 else 1, "labels": None, "scores": [0.5]}
        for i in range(10)]}), encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"), "--compare", str(saved)],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True).stdout
    assert "10 of 10 queries" in out
    # 2 * (C(10,0) + ... + C(10,4)) / 2**10 = 772 / 1024
    assert ("better 4, worse 6 at R@1 (sign test p = 0.754); "
            "better 0, worse 0 at R@3 (sign test p = 1.000)") in out


WINDOW_STUB = '''import json, sys
top = int(sys.argv[sys.argv.index("--top") + 1])
n = int(sys.argv[1].split()[-1])                    # the gold page's rank, and the answer's
cands = [{"page": "wiki/q%d.md" % n if i == n else "wiki/other.md",
          "text": "the answer" if i == n else "t", "score": 0.5} for i in range(1, top + 1)]
print(json.dumps({"strategy": "bm25+rerank:cosine:model-a", "candidates": cands}))
'''


@pytest.mark.parametrize("top, recall, answers", [
    ("1", "R@1=0.20  MRR=", "A@1=0.20  (n=5"),
    ("2", "R@1=0.20  R@2=0.40  MRR=", "A@1=0.20  A@2=0.40  (n=5"),
    ("3", "R@1=0.20  R@3=0.60  MRR=", "A@1=0.20  A@3=0.60  (n=5"),
    ("5", "R@1=0.20  R@3=0.60  R@5=1.00  MRR=", "A@1=0.20  A@5=1.00  (n=5"),
])
def test_a_cut_is_printed_once_and_only_inside_the_window(tmp_path, top, recall, answers):
    """Below 3 results a rank 3 cannot show, so R@3 would be R@TOP under the wrong name."""
    engine, vault = _stub_engine(tmp_path, WINDOW_STUB)
    (vault / "eval" / "goldset.json").write_text(json.dumps(
        [{"q": f"query {i}", "gold": [f"wiki/q{i}.md"], "current": ["the answer"]} for i in range(1, 6)]),
        encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "run-eval.py"), top],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert [line for line in out if line.startswith(f"  {recall}")]
    assert [line for line in out if line.startswith(f"  {answers}")]


def test_sign_test_keeps_three_decimals_near_the_usual_cut():
    # run-eval.py runs on import, so the function is taken from its source.
    src = RUN_EVAL.read_text(encoding="utf-8")
    ns = {}
    exec(src[src.index("def sign_test"):src.index("\n\n\ndef ku_labels")], {"math": __import__("math")}, ns)
    assert f"{ns['sign_test'](13, 4):.3f}" == "0.049"      # two decimals would print 0.05
    assert ns["sign_test"](0, 0) == 1.0
