"""Pytest suite for eval/neighbors.py: what ranked the chunks is part of the
report (a stub retrieve.py, no index)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

NEIGHBORS = Path(__file__).resolve().parent.parent.parent / "eval" / "neighbors.py"
COSINE = "bm25+rerank:cosine:model-a"
NOOP = "bm25+rerank:noop-embed-error"
NO_HITS = "bm25+rerank:unknown"        # retrieve.py's label when no chunk matched at all

# The query names the strategy the stub answers with.
STUB = '''import json, sys
strategy = sys.argv[1].split()[-1]
cands = [] if strategy.endswith("unknown") else [{"page": "wiki/x.md", "text": "the answer"}]
print(json.dumps({"strategy": strategy, "candidates": cands}))
'''


@pytest.mark.parametrize("strategies, warning", [
    ([COSINE, COSINE], None),
    ([NOOP, NOOP], "BM25 order"),
    ([COSINE, NOOP], "BM25 order"),                                  # the embedder failed half-way
    ([COSINE, "bm25+rerank:cosine:model-b"], "more than one"),
    ([COSINE, NO_HITS], None),                                      # nothing to rank is not another ranking
])
def test_the_report_names_what_ranked_the_chunks(tmp_path, strategies, warning):
    engine, vault = tmp_path / "engine", tmp_path / "vault"
    (engine / "eval").mkdir(parents=True)
    (engine / "scripts").mkdir()
    shutil.copy(NEIGHBORS, engine / "eval" / "neighbors.py")
    (engine / "scripts" / "retrieve.py").write_text(STUB, encoding="utf-8")
    (vault / "eval").mkdir(parents=True)
    (vault / "eval" / "goldset.json").write_text(json.dumps(
        [{"q": f"where is x {s}", "gold": ["wiki/x.md"], "current": ["the answer"]} for s in strategies]),
        encoding="utf-8")
    out = subprocess.run([sys.executable, str(engine / "eval" / "neighbors.py"), "--gold", "goldset.json"],
                         env={**os.environ, "WIKI_VAULT": str(vault)},
                         capture_output=True, text=True, check=True)
    head = out.stdout.splitlines()[0]
    assert head.startswith("index none -> none")
    assert all(s in head for s in strategies)
    if warning:
        assert "WARN" in out.stderr and warning in out.stderr
    else:
        assert out.stderr == ""
