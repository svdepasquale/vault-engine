"""Pytest suite for scripts/recall.py's hook: a failed retrieve is logged."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "recall.py"


def load(monkeypatch, tmp_path):
    vault = tmp_path / "vault"
    (vault / ".git").mkdir(parents=True)
    monkeypatch.setenv("WIKI_VAULT", str(vault))
    monkeypatch.delenv("WIKI_RECALL", raising=False)
    spec = importlib.util.spec_from_file_location("recall_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("failure", [RuntimeError("retrieve.py exit 10"),
                                     subprocess.TimeoutExpired(cmd="retrieve.py", timeout=8)])
def test_a_failed_retrieve_leaves_an_error_line(monkeypatch, tmp_path, capsys, failure):
    mod = load(monkeypatch, tmp_path)

    def boom(query):
        raise failure

    monkeypatch.setattr(mod, "retrieve", boom)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"prompt": "how is the backup scheduled every night"})))
    assert mod.hook() == 0
    assert capsys.readouterr().out == ""                    # nothing injected, the prompt goes on
    rec = json.loads(mod.LOG_PATH.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["action"] == "error"
    assert rec["reason"] == type(failure).__name__
    assert rec["pages"] == [] and isinstance(rec["ms"], int)


def test_a_retrieve_timeout_kills_the_child_process_too(monkeypatch, tmp_path):
    """retrieve.py's rerank spawns a grandchild (llama-embedding); a timeout
    kills the whole process group, so no orphan keeps holding the model."""
    mod = load(monkeypatch, tmp_path)
    marker = "recall-timeout-grandchild"
    stub = tmp_path / "stub-retrieve.py"
    stub.write_text("import subprocess, time\n"
                    "subprocess.Popen(['bash', '-c', 'exec -a " + marker + " sleep 30'])\n"
                    "time.sleep(30)\n", encoding="utf-8")
    monkeypatch.setattr(mod, "RETRIEVE", stub)
    monkeypatch.setattr(mod, "RETRIEVE_TIMEOUT_SEC", 1)
    with pytest.raises(subprocess.TimeoutExpired):
        mod.retrieve("how is the backup scheduled every night")
    for _ in range(50):                      # reaping the killed group takes a moment
        running = subprocess.run(["pgrep", "-f", marker], capture_output=True, check=False)
        if running.returncode != 0:
            break
        time.sleep(0.1)
    assert running.returncode != 0           # no process left with that argv0


def test_the_eval_prints_the_ranking_ceiling(monkeypatch, tmp_path, capsys):
    """A positive whose expected page ranks third among distinct pages is
    outside the ceiling whatever the threshold; one ranked second is inside."""
    monkeypatch.delenv("WIKI_RECALL_FEATURE", raising=False)
    mod = load(monkeypatch, tmp_path)

    def cand(page, cos):
        return {"page": page, "text": "t", "cosine": {mod.QWEN: cos}}

    pool = [cand("wiki/a.md", 0.60), cand("wiki/a.md", 0.55), cand("wiki/b.md", 0.50), cand("wiki/c.md", 0.40)]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([
        {"id": "p1", "kind": "positive", "prompt": "where does the alpha service run", "expected_pages": ["wiki/b.md"]},
        {"id": "p2", "kind": "positive", "prompt": "how is the gamma job scheduled", "expected_pages": ["wiki/c.md"]},
    ]), encoding="utf-8")
    assert mod.evaluate(str(gold)) == 0
    out = capsys.readouterr().out
    assert "ranking ceiling (expected page among the top 2 distinct pages, no threshold, feature qwen): 1/2" in out


def sweep_gold(tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps([{"id": "p1", "kind": "positive", "prompt": "where does the alpha service run",
                                  "expected_pages": ["wiki/a.md"]}]), encoding="utf-8")
    return str(gold)


@pytest.mark.parametrize("feature", ["qwen", "mean"])
def test_the_sweep_prints_only_the_features_that_can_differ(monkeypatch, tmp_path, capsys, feature):
    """With only the qwen cosine in the results, nomic is silent at every threshold
    and mean repeats qwen: neither gets rows."""
    monkeypatch.setenv("WIKI_RECALL_FEATURE", feature)
    mod = load(monkeypatch, tmp_path)
    pool = [{"page": "wiki/a.md", "text": "t", "cosine": {mod.QWEN: 0.60}}]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    out = capsys.readouterr().out
    assert sum(1 for line in out.splitlines() if line.startswith("qwen")) == 21
    assert not [line for line in out.splitlines() if line.startswith(("nomic", "mean"))]


@pytest.mark.parametrize("feature, silent", [("nomic", True), ("mean", False)])
def test_the_feature_warning_says_silent_only_when_the_feature_scores_nothing(monkeypatch, tmp_path, capsys, feature, silent):
    """nomic has no pointer at all; mean still scores the one model that is there."""
    monkeypatch.setenv("WIKI_RECALL_FEATURE", feature)
    mod = load(monkeypatch, tmp_path)
    pool = [{"page": "wiki/a.md", "text": "t", "cosine": {mod.QWEN: 0.60}}]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    err = capsys.readouterr().err
    assert ("stays silent" in err) is silent


def test_an_unexpected_feature_value_sweeps_like_qwen(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("WIKI_RECALL_FEATURE", "qwen3")
    mod = load(monkeypatch, tmp_path)
    pool = [{"page": "wiki/a.md", "text": "t", "cosine": {mod.QWEN: 0.60}}]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    out = capsys.readouterr().out
    assert sum(1 for line in out.splitlines() if line.startswith("qwen")) == 21
