"""bm25-index.py build prunes the embed cache of entries whose chunk is gone.

The cache key is `<model>:<EMBED_SCHEME>:<input_hash>` and input_hash itself
carries a colon ("sha256:<hex>"), so the hash is the last two colon-separated
segments. A model name may also contain a colon (Ollama's `nomic-embed-text:v1.5`),
and the local backend prefixes the model with a tag. The GC must keep every live
key under all of these shapes."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent.parent
SCRIPTS = ENGINE / "scripts"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_keeps_every_live_cache_key_and_prunes_the_dead_one(tmp_path):
    vault = tmp_path / "vault"
    text = "walrus seen once on a beach"
    chunk = vault / ".vault-meta" / "chunks" / "c-000001"
    chunk.mkdir(parents=True)
    (chunk / "chunk-000.json").write_text(json.dumps({
        "page_path": "wiki/things/walrus.md", "page_address": "c-000001",
        "chunk_index": 0, "raw_text": text, "contextualized_text": text}),
        encoding="utf-8")

    bm25 = load("bm25_gc_under_test", SCRIPTS / "bm25-index.py")
    rerank = load("rerank_gc_under_test", SCRIPTS / "rerank.py")
    live = bm25.input_hash(text)
    scheme = rerank.EMBED_SCHEME
    ollama = "nomic-embed-text:v1.5"   # a model name that itself carries a colon
    cache = {
        # the local backend's tagged key, a plain HTTP key, and the Ollama one
        f"{rerank.LOCAL_TAG}{rerank.DEFAULT_MODEL}:{scheme}:{live}": [0.1, 0.2],
        f"{rerank.DEFAULT_MODEL}:{scheme}:{live}": [0.1, 0.2],
        f"{ollama}:{scheme}:{live}": [0.1, 0.2],
        # a chunk that is no longer on disk
        f"{rerank.DEFAULT_MODEL}:{scheme}:sha256:deaddead": [0.1, 0.2],
    }
    cache_path = vault / ".vault-meta" / "embed-cache.json"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")

    env = {**os.environ, "WIKI_VAULT": str(vault)}
    out = subprocess.run([sys.executable, str(SCRIPTS / "bm25-index.py"), "build"],
                         env=env, capture_output=True, text=True, check=True)
    assert "embed-cache GC: pruned 1 orphan entry" in out.stderr

    after = json.loads(cache_path.read_text(encoding="utf-8"))
    live_keys = [k for k in cache if "dead" not in k]
    assert all(k in after for k in live_keys)      # tagged, plain and colon-named all survive
    assert not any("dead" in k for k in after)     # only the orphan was pruned
