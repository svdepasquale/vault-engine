"""Pytest suite for scripts/rerank.py's dense candidates and cross-encoder arm (fakes, no model)."""
from __future__ import annotations
import importlib.util, json, socket, stat, subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "rerank.py"

# Stands in for llama-embedding: records its argv, scores each pair by the
# length of its document, and prints the rows the way --pooling rank does —
# n_embd wide, the pair's score first.
FAKE = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
open(sys.argv[0] + ".args", "w").write(json.dumps(args))
text = open(args[args.index("-f") + 1], encoding="utf-8").read()
sep, cls = args[args.index("--embd-separator") + 1], args[args.index("--cls-separator") + 1]
sys.stderr.write(os.environ.get("FAKE_STDERR", ""))
print(json.dumps([[float(len(p.split(cls)[1]))] + [0.0] * 7 for p in text.split(sep)]))
'''

# The embedding path: [0.6, 0.8] per text, all zeros for a text containing "zero".
FAKE_EMBED = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
text = open(args[args.index("-f") + 1], encoding="utf-8").read()
sys.stderr.write(os.environ.get("FAKE_STDERR", ""))
print(json.dumps([[0.0, 0.0] if "zero" in t else [0.6, 0.8]
                  for t in text.split(args[args.index("--embd-separator") + 1])]))
'''

# What llama.cpp 1.0.0's Metal backend logged when a command buffer ran out of
# GPU memory; llama-embedding still exited 0, with an all-zero vector per text.
METAL_OOM = ("ggml_metal_synchronize: error: command buffer 0 failed with status 5\n"
             "error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n")
QWEN = "text-embedding-qwen3-embedding-0.6b"


def load(monkeypatch, tmp_path, mode):
    # mode None leaves WIKI_CE out of the environment, so the module's own default applies.
    fake = tmp_path / "llama-embedding"
    fake.write_text(FAKE)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "ce.gguf").write_bytes(b"")
    monkeypatch.setenv("WIKI_LLAMA_EMBEDDING", str(fake))
    monkeypatch.setenv("WIKI_GGUF_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("WIKI_CE_GGUF", "ce.gguf")
    if mode is None:
        monkeypatch.delenv("WIKI_CE", raising=False)
    else:
        monkeypatch.setenv("WIKI_CE", mode)
    monkeypatch.setenv("WIKI_VAULT", str(tmp_path / "vault"))
    spec = importlib.util.spec_from_file_location("rerank_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, fake


def test_wiki_ce_off_disables_the_cross_encoder(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")
    assert not mod.ce_enabled()


def test_cross_encoder_is_off_when_wiki_ce_is_unset(monkeypatch, tmp_path):
    # The off-by-default decision lives in the module: with no WIKI_CE in the
    # environment the recall-hook path runs no cross-encoder stage.
    mod, _ = load(monkeypatch, tmp_path, None)
    assert mod.CE_MODE == "off"
    assert not mod.ce_enabled()


def test_score_is_the_first_value_of_each_row(monkeypatch, tmp_path):
    mod, fake = load(monkeypatch, tmp_path, "fuse")
    assert mod.ce_enabled()
    assert mod.cross_encode("query", ["a", "bbb", "cc"]) == [1.0, 3.0, 2.0]
    args = json.loads(Path(str(fake) + ".args").read_text())
    assert args[args.index("--pooling") + 1] == "rank"
    assert args[args.index("--embd-normalize") + 1] == "-1"


def test_separators_in_a_chunk_cannot_split_a_pair(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "only")
    doc = "x" + mod.LOCAL_SEP + "y" + mod.CE_SEP + "z"
    assert mod.cross_encode("q", [doc, ""]) == [5.0, 1.0]  # "x y z"; an empty chunk is sent as " "


def test_dense_pick_takes_the_nearest_chunks_the_caller_missed(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")
    tag, scheme = mod.LOCAL_TAG, mod.EMBED_SCHEME
    vecs = {"m": {"h1": [1.0, 0.0], "h2": [0.8, 0.6], "h3": [0.0, 1.0]},
            "n": {"h1": [1.0, 0.0], "h2": [0.0, 1.0], "h3": [0.6, 0.8]}}
    cache = {f"{tag}{m}:{scheme}:{h}": v for m, by in vecs.items() for h, v in by.items()}
    pool = {f"c{i}": {"path": f"p{i}", "input_hash": f"h{i}"} for i in (1, 2, 3)}
    q = [1.0, 0.0]
    assert mod.dense_pick({"m": q}, cache, tag, pool, {"p1"}, 1) == [("c2", "p2")]
    assert mod.dense_pick({"m": q}, cache, tag, pool, set(), 2) == [("c1", "p1"), ("c2", "p2")]
    # k counts all models together, taking their nearest lists in turn, never one already taken
    assert mod.dense_pick({"m": q, "n": [0.6, 0.8]}, cache, tag, pool, set(), 2) == [("c1", "p1"), ("c3", "p3")]
    assert mod.dense_pick({"m": q, "n": [0.6, 0.8]}, cache, tag, pool, set(), 3) == [
        ("c1", "p1"), ("c3", "p3"), ("c2", "p2")]


def test_a_changed_prefix_is_a_cache_miss(monkeypatch, tmp_path):
    # The key hashes the text that is embedded, not the raw chunk: a chunk whose
    # own text is unchanged but whose page prefix changed must not get its old vector.
    mod, _ = load(monkeypatch, tmp_path, "off")
    old = {"raw_text": "body", "contextualized_text": "old prefix\n\nbody"}
    new = {"raw_text": "body", "contextualized_text": "new prefix\n\nbody"}
    assert mod.input_hash(old) != mod.input_hash(new)
    assert mod.input_hash({"raw_text": "body"}) == mod.input_hash({"contextualized_text": "body"})
    # bm25-index.py records the same hash for the dense pool and the cache GC
    spec = importlib.util.spec_from_file_location("bm25_under_test", SCRIPT.parent / "bm25-index.py")
    bm25 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm25)
    assert bm25.input_hash(new["contextualized_text"]) == mod.input_hash(new)


def fake_backend(monkeypatch, mod, vecs, ce_scores=None):
    chunks = {p: {"contextualized_text": p} for p in vecs}
    cache = {f"{mod.LOCAL_TAG}m:{mod.EMBED_SCHEME}:{mod.input_hash(chunks[p])}": v
             for p, v in vecs.items()}
    monkeypatch.setattr(mod, "pick_backend", lambda allow_remote: ("local", ["m"], None))
    monkeypatch.setattr(mod, "prefix_scheme", lambda model: ("", ""))
    monkeypatch.setattr(mod, "load_chunk", lambda path: chunks.get(path))
    monkeypatch.setattr(mod, "load_cache", lambda: (dict(cache), 0))
    monkeypatch.setattr(mod, "save_cache", lambda c: None)
    monkeypatch.setattr(mod, "local_embed_batch", lambda model, texts: [[1.0, 0.0]])
    if ce_scores:
        monkeypatch.setattr(mod, "cross_encode", lambda q, docs: [ce_scores[d] for d in docs])


def test_rerank_adds_dense_candidates(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")
    fake_backend(monkeypatch, mod, {"a": [0.0, 1.0], "b": [1.0, 0.0]})
    out = mod.rerank("q", [{"path": "a"}], top_k=None, dense_k=5,
                     dense_pool={"x:0": {"path": "b",
                                         "input_hash": mod.input_hash({"contextualized_text": "b"})}},
                     make_candidate=lambda cid, path: {"chunk_id": cid, "path": path})
    assert [(c["path"], c.get("dense", False)) for c in out] == [("b", True), ("a", False)]


def test_a_dense_candidate_whose_text_changed_since_the_index_is_left_out(monkeypatch, tmp_path):
    # its vector was picked by the index's hash, and the chunk file now holds another text
    mod, _ = load(monkeypatch, tmp_path, "off")
    fake_backend(monkeypatch, mod, {"a": [0.0, 1.0], "b": [1.0, 0.0]})
    monkeypatch.setattr(mod, "load_chunk", lambda path: {"contextualized_text": "a" if path == "a" else "edited"})
    out = mod.rerank("q", [{"path": "a"}], top_k=None, dense_k=5,
                     dense_pool={"x:0": {"path": "b",
                                         "input_hash": mod.input_hash({"contextualized_text": "b"})}},
                     make_candidate=lambda cid, path: {"chunk_id": cid, "path": path})
    assert [c["path"] for c in out] == ["a"]


def test_only_the_query_carries_the_instruction(monkeypatch, tmp_path):
    """Dropping it, or adding it to the chunks, only shifts the scores: nothing else would show it."""
    mod, _ = load(monkeypatch, tmp_path, "off")
    sent = []
    monkeypatch.setattr(mod, "pick_backend", lambda allow_remote: ("local", [QWEN], None))
    monkeypatch.setattr(mod, "load_chunk", lambda path: {"contextualized_text": f"text of {path}"})
    monkeypatch.setattr(mod, "local_embed_batch",
                        lambda model, texts: sent.append(texts) or [[1.0, 0.0] for _ in texts])
    mod.rerank("where is it", [{"path": "a"}], top_k=None)
    texts = [t for batch in sent for t in batch]
    queries = [t for t in texts if "where is it" in t]
    assert len(queries) == 1
    assert queries[0].startswith("Instruct: ") and queries[0].endswith("\nQuery: where is it")
    assert [t for t in texts if t not in queries] == ["text of a"]


def test_save_cache_keeps_what_another_writer_added(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")
    mine, theirs = (f"{mod.LOCAL_TAG}m:{mod.EMBED_SCHEME}:sha256:{h}" for h in ("aa", "bb"))
    old = f"{mod.LOCAL_TAG}m:v0-superseded:sha256:cc"
    mod.META_DIR.mkdir(parents=True)
    # written after this process loaded the cache
    mod.EMBED_CACHE_PATH.write_text(json.dumps({theirs: [0.0, 1.0], old: [1.0, 1.0]}), encoding="utf-8")
    mod.save_cache({mine: [1.0, 0.0]})
    assert json.loads(mod.EMBED_CACHE_PATH.read_text(encoding="utf-8")) == {
        mine: [1.0, 0.0], theirs: [0.0, 1.0]}


def test_cross_encoder_reorders_only_the_fused_top(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "only")
    monkeypatch.setattr(mod, "CE_TOP", 2)
    fake_backend(monkeypatch, mod, {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [0.0, 1.0]},
                 ce_scores={"a": 0.0, "b": 5.0, "c": 9.0})
    out = mod.rerank("q", [{"path": p} for p in "abc"], top_k=None)
    # b overtakes a inside the shortlist; c, outside it, cannot climb whatever its score
    assert [c["path"] for c in out] == ["b", "a", "c"]


def test_an_empty_pool_stays_empty(monkeypatch, tmp_path):
    # retrieve.py fills a short BM25 pool but not an empty one (small talk in the hook)
    mod, _ = load(monkeypatch, tmp_path, "off")
    fake_backend(monkeypatch, mod, {"b": [1.0, 0.0]})
    assert mod.rerank("q", [], top_k=None, dense_k=20,
                      dense_pool={"x:0": {"path": "b",
                                          "input_hash": mod.input_hash({"contextualized_text": "b"})}},
                      make_candidate=lambda cid, path: {"chunk_id": cid, "path": path}) == []


def test_a_requested_cross_encoder_that_cannot_run_says_so(monkeypatch, tmp_path, capsys):
    mod, _ = load(monkeypatch, tmp_path, "fuse")
    (tmp_path / "models" / "ce.gguf").unlink()
    fake_backend(monkeypatch, mod, {"a": [1.0, 0.0], "b": [0.0, 1.0]})
    out = mod.rerank("q", [{"path": "a"}, {"path": "b"}], top_k=None)
    assert [c["path"] for c in out] == ["a", "b"]
    assert "WIKI_CE=fuse but the cross-encoder cannot run (no reranker GGUF" in capsys.readouterr().err


def test_a_cache_that_cannot_be_saved_does_not_cost_the_ranking(monkeypatch, tmp_path, capsys):
    mod, _ = load(monkeypatch, tmp_path, "off")
    fake_backend(monkeypatch, mod, {"a": [0.0, 1.0]})
    chunks = {p: {"contextualized_text": p} for p in ("a", "b")}     # b has no vector yet
    monkeypatch.setattr(mod, "load_chunk", lambda path: chunks.get(path))
    monkeypatch.setattr(mod, "local_embed_batch", lambda model, texts: [[1.0, 0.0]] * len(texts))

    def read_only(cache):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(mod, "save_cache", read_only)               # a vault the caller cannot write
    out = mod.rerank("q", [{"path": "a"}, {"path": "b"}], top_k=None)
    assert [c["path"] for c in out] == ["b", "a"]                   # ranked on the vector it could not keep
    assert "embed-cache not saved" in capsys.readouterr().err


def test_save_cache_leaves_nothing_the_vault_would_commit(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")

    def contended(fd, op):
        raise BlockingIOError

    monkeypatch.setattr(mod.fcntl, "flock", contended)      # lock never free: the unlocked path
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    seen = []

    def failing_replace(src, dst):
        seen.append(Path(src).name)
        raise OSError("disk full")

    monkeypatch.setattr(mod.os, "replace", failing_replace)
    with pytest.raises(OSError):
        mod.save_cache({"k": [0.1]})
    meta = mod.META_DIR
    assert seen and seen[0].startswith("embed-cache.json.tmp.")    # matches the vault's *.tmp.* rule
    assert not list(meta.glob("*.tmp*"))                            # and is gone after a failed write
    assert not (meta / "hook.log").exists()


def embedder(monkeypatch, tmp_path):
    mod, fake = load(monkeypatch, tmp_path, "off")
    fake.write_text(FAKE_EMBED)
    return mod


@pytest.mark.parametrize("platform,sandbox,device,expected", [
    ("darwin", "seatbelt", None, "none"),
    ("darwin", "seatbelt", "Metal0", "Metal0"),
    ("darwin", None, None, None),
    ("linux", "landlock", None, None),
])
def test_llama_device_is_scoped_to_the_child(monkeypatch, tmp_path, platform, sandbox, device, expected):
    mod = embedder(monkeypatch, tmp_path)
    monkeypatch.setattr(mod.sys, "platform", platform)
    for key, value in (("CODEX_SANDBOX", sandbox), ("LLAMA_ARG_DEVICE", device)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    seen = []

    def run(argv, *, env=None, **kwargs):
        seen.append((mod.os.environ if env is None else env).get("LLAMA_ARG_DEVICE"))
        return subprocess.CompletedProcess(argv, 0, stdout=b"[[1.0]]", stderr=b"")

    monkeypatch.setattr(mod.subprocess, "run", run)
    mod._run_llama_embedding(QWEN, ["query"])
    mod.cross_encode("query", ["doc"])
    assert seen == [expected, expected]
    assert mod.os.environ.get("LLAMA_ARG_DEVICE") == device


# Records what it was given to read and on its command line, then answers for one text.
FAKE_INPUT = r'''#!/usr/bin/env python3
import json, os, stat, sys
args = sys.argv[1:]
with open(args[args.index("-f") + 1], "rb") as fh:
    piped = stat.S_ISFIFO(os.fstat(fh.fileno()).st_mode)
    data = fh.read()
open(sys.argv[0] + ".input", "w").write(json.dumps([piped, data.decode("utf-8"), args]))
print("[[0.6, 0.8]]")
'''


@pytest.mark.parametrize("call", [lambda mod, text: mod._llama_embedding_at(QWEN, [text], 512),
                                  lambda mod, text: mod.cross_encode("query", [text])],
                         ids=["embedder", "cross-encoder"])
def test_the_text_reaches_llama_embedding_through_a_pipe_only(monkeypatch, tmp_path, call):
    mod, fake = load(monkeypatch, tmp_path, "off")
    fake.write_text(FAKE_INPUT)
    call(mod, "private passage è\n\udcff")       # a lone surrogate is sent as "?"
    piped, text, args = json.loads(Path(str(fake) + ".input").read_text())
    assert piped, "llama-embedding was given the text in a file"
    assert text.endswith("private passage è\n?")
    assert not [a for a in args if "private passage" in a]


def test_a_zero_vector_or_a_logged_metal_failure_fails_the_run(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    assert mod._run_llama_embedding(QWEN, ["one", "two"]) == [[0.6, 0.8], [0.6, 0.8]]
    with pytest.raises(RuntimeError, match="1 zero or non-finite vector"):
        mod._run_llama_embedding(QWEN, ["one", "zero"])
    monkeypatch.setenv("FAKE_STDERR", METAL_OOM)
    with pytest.raises(RuntimeError, match="exited 0 but logged: .*command buffer 0 failed"):
        mod._run_llama_embedding(QWEN, ["one"])


# Records the context of each run and exits like an abort below FAKE_MIN_CTX,
# as a build with a higher floor would.
FAKE_CTX = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
ctx = int(args[args.index("-c") + 1])
assert ctx == int(args[args.index("-b") + 1]) == int(args[args.index("-ub") + 1])
open(sys.argv[0] + ".ctx", "a").write(f"{ctx}\n")
if ctx < int(os.environ.get("FAKE_MIN_CTX", "0")):
    sys.exit(134)
text = open(args[args.index("-f") + 1], encoding="utf-8").read()
print(json.dumps([[0.6, 0.8] for _ in text.split(args[args.index("--embd-separator") + 1])]))
'''


def test_the_context_is_sized_to_the_bytes_of_the_whole_batch(monkeypatch, tmp_path):
    monkeypatch.delenv("WIKI_LOCAL_CTX_MIN", raising=False)
    mod = embedder(monkeypatch, tmp_path)
    assert (mod.LOCAL_CTX_MIN, mod.LOCAL_CTX) == (512, 4096)
    assert mod.local_ctx(["q" * 100]) == 512
    assert mod.local_ctx(["q" * 504]) == 512 and mod.local_ctx(["q" * 505]) == 1024   # 8 spare tokens a text
    assert mod.local_ctx(["è" * 300]) == 1024                   # bytes, not characters
    assert mod.local_ctx(["q" * 300, "d" * 300]) == 1024        # the batch, not its longest text
    assert mod.local_ctx(["q" * 1500]) == 2048
    assert mod.local_ctx(["q" * 3000]) == 4096 and mod.local_ctx(["q" * 9000] * 64) == 4096


def test_the_context_floor_comes_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("WIKI_LOCAL_CTX_MIN", "4096")            # the switch back to one context for all
    mod = embedder(monkeypatch, tmp_path)
    assert mod.local_ctx(["q"]) == 4096 and mod.local_ctx(["q" * 9000]) == 4096
    monkeypatch.setattr(mod, "LOCAL_CTX_MIN", 0)                # a floor of zero still terminates
    assert mod.local_ctx(["q" * 100]) == 128 and mod.local_ctx(["q" * 9000]) == 4096


def test_a_run_that_fails_below_the_full_context_is_repeated_there(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("WIKI_LOCAL_CTX_MIN", raising=False)
    mod, fake = load(monkeypatch, tmp_path, "off")
    fake.write_text(FAKE_CTX)

    def contexts():
        return [int(c) for c in Path(str(fake) + ".ctx").read_text().split()]

    assert mod._run_llama_embedding(QWEN, ["a query"]) == [[0.6, 0.8]]
    assert contexts() == [512]
    monkeypatch.setenv("FAKE_MIN_CTX", "1024")
    assert mod._run_llama_embedding(QWEN, ["a query"]) == [[0.6, 0.8]]
    assert contexts() == [512, 512, 4096]
    assert "embed at context 512 failed" in capsys.readouterr().err
    assert mod._run_llama_embedding(QWEN, ["x" * 5000]) == [[0.6, 0.8]]
    assert contexts() == [512, 512, 4096, 4096]                 # already at the full context: one run
    monkeypatch.setenv("FAKE_MIN_CTX", "8192")
    with pytest.raises(RuntimeError, match="exit 134"):
        mod._run_llama_embedding(QWEN, ["a query"])
    assert contexts()[-2:] == [512, 4096]                       # one repeat, then the error


def test_a_logged_metal_failure_fails_the_cross_encoder_too(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "fuse")
    assert mod.cross_encode("q", ["doc"]) == [3.0]
    monkeypatch.setenv("FAKE_STDERR", METAL_OOM)
    with pytest.raises(RuntimeError, match=r"llama-embedding \(rank\) exited 0 but logged"):
        mod.cross_encode("q", ["doc"])


def test_a_failed_batch_keeps_its_good_vectors(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    assert mod.local_embed_batch(QWEN, ["one", "zero", "two"]) == [[0.6, 0.8], None, [0.6, 0.8]]
    assert not mod.usable([0.0, 0.0]) and not mod.usable([]) and not mod.usable(None)
    assert not mod.usable([float("nan"), 1.0]) and not mod.usable(["x"])
    assert mod.usable([0.0, 1.0])


def timed_out(timeout=1):
    return subprocess.TimeoutExpired(cmd="llama-embedding", timeout=timeout)


def test_a_timed_out_batch_costs_one_run_and_is_raised(monkeypatch, tmp_path):
    # a batch that timed out is a hung backend: retrying its texts one by one
    # would only pay the timeout again, N + 1 times
    mod = embedder(monkeypatch, tmp_path)
    runs = []

    def hung(model, texts):
        runs.append(list(texts))
        raise timed_out()

    monkeypatch.setattr(mod, "_run_llama_embedding", hung)
    with pytest.raises(subprocess.TimeoutExpired):
        mod.local_embed_batch(QWEN, ["query", "a", "b", "c", "d"])
    assert runs == [["query", "a", "b", "c", "d"]]


def test_a_batch_that_only_errors_is_still_retried_text_by_text(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    runs = []

    def rejects_the_batch(model, texts):
        runs.append(list(texts))
        if len(texts) > 1:
            raise RuntimeError("llama-embedding returned 2 vectors for 3 texts")
        return [[0.6, 0.8] for _ in texts]

    monkeypatch.setattr(mod, "_run_llama_embedding", rejects_the_batch)
    assert mod.local_embed_batch(QWEN, ["query", "a", "b"]) == [[0.6, 0.8], [0.6, 0.8], [0.6, 0.8]]
    assert runs == [["query", "a", "b"], ["query"], ["a"], ["b"]]


def test_a_single_text_timing_out_mid_retry_is_raised(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    runs = []

    def hangs_on_b(model, texts):
        runs.append(list(texts))
        if texts[0] == "b":
            raise timed_out()
        raise RuntimeError("llama-embedding returned 1 zero or non-finite vector(s) of 1")

    monkeypatch.setattr(mod, "_run_llama_embedding", hangs_on_b)
    with pytest.raises(subprocess.TimeoutExpired):
        mod.local_embed_batch(QWEN, ["a", "b", "c"])
    assert runs == [["a", "b", "c"], ["a"], ["b"]]    # "c" is never re-embedded


def test_a_timed_out_batch_stops_the_model_but_keeps_the_vectors_so_far(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    pages = mod.META_DIR / "chunks" / "wiki"
    pages.mkdir(parents=True)
    for name in ("a", "hung", "z"):
        (pages / f"{name}.json").write_text(json.dumps({"contextualized_text": f"text {name}"}),
                                            encoding="utf-8")
    monkeypatch.setattr(mod, "pick_backend", lambda allow_remote: ("local", [QWEN], None))
    saved = {}
    monkeypatch.setattr(mod, "load_cache", lambda: ({}, 0))
    monkeypatch.setattr(mod, "save_cache", lambda c: saved.update(c))
    runs = []

    def embeds(model, texts):
        runs.append(list(texts))
        if any("hung" in t for t in texts):
            raise timed_out()
        return [[0.6, 0.8] for _ in texts]

    monkeypatch.setattr(mod, "local_embed_batch", embeds)
    assert mod.embed_all(False, batch=1) == mod.EXIT_OK
    # "a" embeds, "hung" times out, "z" after it is never attempted
    assert runs == [["text a"], ["text hung"]]
    assert len(saved) == 1                            # and what was embedded is saved


def vault_of_chunks(monkeypatch, mod, names):
    pages = mod.META_DIR / "chunks" / "wiki"
    pages.mkdir(parents=True)
    for name in names:
        (pages / f"{name}.json").write_text(json.dumps({"contextualized_text": f"text {name}"}),
                                            encoding="utf-8")
    monkeypatch.setattr(mod, "pick_backend", lambda allow_remote: ("local", [QWEN], None))


def test_a_killed_embed_all_keeps_its_vectors_and_the_next_one_goes_on(monkeypatch, tmp_path):
    # the caller runs it under a time limit: a pass that saved only at its end
    # would keep nothing, and every later one would start over
    mod = embedder(monkeypatch, tmp_path)
    vault_of_chunks(monkeypatch, mod, "abcd")
    runs = []

    def killed_at_c(model, texts):
        runs.append(list(texts))
        if texts == ["text c"] and runs.count(texts) == 1:
            raise SystemExit(143)
        return [[0.6, 0.8] for _ in texts]

    monkeypatch.setattr(mod, "local_embed_batch", killed_at_c)
    with pytest.raises(SystemExit):
        mod.embed_all(False, batch=1)
    assert len(mod.load_cache()[0]) == 2                        # a and b, on disk
    assert mod.embed_all(False, batch=1) == mod.EXIT_OK
    assert runs == [["text a"], ["text b"], ["text c"], ["text c"], ["text d"]]
    assert len(mod.load_cache()[0]) == 4


def test_an_embed_all_with_nothing_new_writes_nothing(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    vault_of_chunks(monkeypatch, mod, ["a", "zero"])
    assert mod.embed_all(False, batch=1) == mod.EXIT_OK
    assert len(mod.load_cache()[0]) == 1                        # the zero vector is not kept
    monkeypatch.setattr(mod, "save_cache", lambda c: pytest.fail("the cache was rewritten"))
    assert mod.embed_all(False, batch=1) == mod.EXIT_OK


def test_a_zero_vector_is_never_scored_or_cached(monkeypatch, tmp_path):
    mod = embedder(monkeypatch, tmp_path)
    chunks = {"a": {"contextualized_text": "fine chunk"}, "b": {"contextualized_text": "zero chunk"}}
    saved = {}
    monkeypatch.setattr(mod, "pick_backend", lambda allow_remote: ("local", [QWEN], None))
    monkeypatch.setattr(mod, "load_chunk", lambda path: chunks.get(path))
    monkeypatch.setattr(mod, "load_cache", lambda: ({}, 0))
    monkeypatch.setattr(mod, "save_cache", lambda c: saved.update(c))
    out = mod.rerank("q", [{"path": "b"}, {"path": "a"}], top_k=None)
    # the batch fails on b's zero vector; text by text, a keeps its vector and b has none
    assert [(c["path"], c["rerank_source"]) for c in out] == [
        ("a", f"cosine:{mod.LOCAL_TAG}{QWEN}"), ("b", "missing-chunk")]
    assert list(saved.values()) == [[0.6, 0.8]]
    # a zero query vector leaves the input order, labelled, and caches nothing
    saved.clear()
    out = mod.rerank("zero", [{"path": "a"}], top_k=None)
    assert [c["rerank_source"] for c in out] == ["noop-embed-error"] and not saved
    # a run that logged a Metal failure is no better than a zero vector
    monkeypatch.setenv("FAKE_STDERR", METAL_OOM)
    out = mod.rerank("q", [{"path": "a"}], top_k=None)
    assert [c["rerank_source"] for c in out] == ["noop-embed-error"] and not saved


def test_gguf_lookup_prefers_the_neutral_directory_and_falls_back(monkeypatch, tmp_path):
    """Without WIKI_GGUF_DIR a file is found where it is: the neutral directory first, the old store second."""
    monkeypatch.delenv("WIKI_GGUF_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("WIKI_VAULT", str(tmp_path / "vault"))
    spec = importlib.util.spec_from_file_location("rerank_lookup_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    neutral, old = mod.GGUF_DIRS
    assert neutral != old and len(mod.GGUF_DIRS) == 2
    rel = "org/model-GGUF/model.gguf"
    assert mod.gguf_path(rel) == neutral / rel                      # nowhere yet: the preferred place
    (old / rel).parent.mkdir(parents=True)
    (old / rel).write_bytes(b"")
    assert mod.gguf_path(rel) == old / rel                          # only in the old store
    (neutral / rel).parent.mkdir(parents=True)
    (neutral / rel).write_bytes(b"")
    assert mod.gguf_path(rel) == neutral / rel                      # in both: the neutral one


def test_gguf_dir_variable_is_the_only_place_when_set(monkeypatch, tmp_path):
    mod, _ = load(monkeypatch, tmp_path, "off")
    assert mod.GGUF_DIRS == [tmp_path / "models"]
    assert mod.gguf_path("ce.gguf") == tmp_path / "models" / "ce.gguf"


def test_http_backend_matches_the_ids_it_actually_serves(monkeypatch, tmp_path):
    """Served ids keep their tag: a bare config name stands for that model's Ollama :latest."""
    monkeypatch.setenv("WIKI_EMBED_URL", "http://127.0.0.1:11434")

    def picked(config, served, name):
        root = tmp_path / name
        root.mkdir()
        monkeypatch.setenv("WIKI_EMBED_MODEL", config)
        mod, _ = load(monkeypatch, root, "off")
        monkeypatch.setattr(mod, "backend_alive", lambda url: (True, served))
        return mod.pick_backend(False)[1]

    assert picked(QWEN, [QWEN], "bare") == [QWEN]                    # LM Studio-style id, no tag
    assert picked("nomic-embed-text", ["nomic-embed-text"], "exact") == ["nomic-embed-text"]
    assert picked("nomic-embed-text", ["nomic-embed-text:latest"], "tagged") == ["nomic-embed-text"]
    assert picked("nomic-embed-text:v1.5", ["nomic-embed-text:v1.5"], "own") == ["nomic-embed-text:v1.5"]
    assert picked("nomic-embed-text:latest", ["nomic-embed-text:latest"], "latest") == ["nomic-embed-text:latest"]
    assert picked("nomic-embed-text", ["other-model:latest"], "absent") == []
    assert picked("nomic-embed-text", ["nomic-embed-text:v1.5"], "other-tag") == []
    assert picked("nomic-embed-text:v1.5", ["nomic-embed-text"], "bare-only") == []
    assert picked("nomic-embed-text:v1.5", ["nomic-embed-text:latest"], "latest-only") == []
    assert picked("nomic-embed-text:v1.5", ["nomic-embed-text:v2"], "wrong-tag") == []


def test_an_embedding_host_that_does_not_resolve_is_no_backend(monkeypatch, tmp_path, capsys):
    """The tailnet or its DNS is down: the BM25 order still answers, and nothing is sent."""
    monkeypatch.setenv("WIKI_EMBED_URL", "http://embed-box:1234")
    monkeypatch.delenv("WIKI_ALLOW_PUBLIC_ENDPOINTS", raising=False)
    mod, _ = load(monkeypatch, tmp_path, "off")

    def away(*args, **kwargs):
        raise socket.gaierror(-3, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", away)
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda *a, **k: pytest.fail("a request was made"))
    out = mod.rerank("q", [{"path": "a"}, {"path": "b"}], top_k=None)
    assert [(c["path"], c["rerank_source"]) for c in out] == [("a", "noop-no-backend"), ("b", "noop-no-backend")]
    assert "embed-box" in capsys.readouterr().err
    assert mod.embed_all(False) == mod.EXIT_NO_BACKEND


@pytest.mark.parametrize("url, resolves_to", [
    ("http://embed-box:1234", "8.8.8.8"),       # a public address
    ("ftp://embed-box/x", "10.0.0.5"),          # not a URL a server answers on
    ("http://embed..box:1234", None),           # a name no resolver can take
])
def test_an_embedding_url_the_guard_refuses_still_stops_the_run(monkeypatch, tmp_path, url, resolves_to):
    monkeypatch.setenv("WIKI_EMBED_URL", url)
    monkeypatch.delenv("WIKI_ALLOW_PUBLIC_ENDPOINTS", raising=False)
    mod, _ = load(monkeypatch, tmp_path, "off")
    if resolves_to:
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (resolves_to, 0))])
    with pytest.raises(SystemExit) as stop:
        mod.rerank("q", [{"path": "a"}], top_k=None)
    assert stop.value.code == mod.EXIT_USAGE


def prefetching(monkeypatch, tmp_path, name):
    """(module, chunks by path, every batch sent) with a query vector of [1, 0]
    and one per chunk, which moves with the batch it is in; the stub raises what a
    chunk's or the query's text names."""
    root = tmp_path / name
    root.mkdir()
    monkeypatch.delenv("WIKI_EMBED_URL", raising=False)
    mod = embedder(monkeypatch, root)
    gguf = root / "models" / mod.LOCAL_GGUF[QWEN]
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"")
    chunks = {"a": {"contextualized_text": "chunk a"}, "b": {"contextualized_text": "chunk b"}}
    vecs = {"chunk a": [0.0, 1.0], "chunk b": [1.0, 0.0]}
    sent = []

    def run(model, texts):
        sent.append(texts)
        for t in texts:
            if "hang" in t:
                raise timed_out()
            if "bad" in t:
                raise RuntimeError("1 zero or non-finite vector(s)")
        return [[v + 0.01 * len(texts) for v in vecs[t]] if t in vecs else [1.0, 0.0] for t in texts]

    monkeypatch.setattr(mod, "_run_llama_embedding", run)
    monkeypatch.setattr(mod, "load_chunk", lambda path: chunks.get(path))
    return mod, chunks, sent


def ranked(mod, query, prefetched):
    out = mod.rerank(query, [{"path": "a"}, {"path": "b"}], top_k=None, prefetched=prefetched)
    return [(c["path"], c["rerank_score"], c["rerank_source"]) for c in out]


@pytest.mark.parametrize("query, a_text", [
    ("where", "chunk a"),
    ("where", "a bad chunk"),                               # costs its own vector
    ("bad query", "chunk a"),                               # no query vector: BM25 order
    ("hang", "chunk a"),                                    # a hung backend: the same, after one run
])
@pytest.mark.parametrize("cached", ["", "a", "b", "ab"])
def test_a_prefetched_query_changes_no_ranking(monkeypatch, tmp_path, query, a_text, cached):
    results = []
    for name in ("without", "with"):
        mod, chunks, sent = prefetching(monkeypatch, tmp_path, name)
        chunks["a"]["contextualized_text"] = a_text
        vec = {"a": [0.0, 1.0], "b": [1.0, 0.0]}
        mod.save_cache({f"{mod.LOCAL_TAG}{QWEN}:{mod.EMBED_SCHEME}:{mod.input_hash(chunks[p])}": vec[p]
                        for p in cached})
        prefetched = mod.prefetch_query(query) if name == "with" else None
        results.append((ranked(mod, query, prefetched), mod.load_cache()[0]))
        if name == "with":
            assert len(sent[0]) == 1 and sent[0][0].endswith(f"Query: {query}")
            if cached == "ab":
                assert len(sent) == 1                               # nothing left to embed
    assert results[0] == results[1]


def test_the_query_is_prefetched_only_for_the_local_backend(monkeypatch, tmp_path):
    mod, _, sent = prefetching(monkeypatch, tmp_path, "local")
    assert list(mod.prefetch_query("where")) == [QWEN]
    monkeypatch.setenv("WIKI_EMBED_URL", "http://127.0.0.1:9")   # the HTTP backend was asked for
    assert mod.prefetch_query("where") is None
    monkeypatch.delenv("WIKI_EMBED_URL")
    monkeypatch.setattr(mod, "GGUF_DIRS", [tmp_path / "nowhere"])
    assert mod.prefetch_query("where") is None
