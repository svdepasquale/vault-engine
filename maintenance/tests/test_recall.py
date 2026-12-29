"""Pytest suite for scripts/recall.py: what the hook prints and logs, and the --eval report."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "recall.py"


@pytest.fixture(autouse=True)
def the_hook_s_own_defaults(monkeypatch):
    """Whoever runs the tests may have the hook switched off, another threshold or feature, or stop signals blocked."""
    for name in ("WIKI_RECALL", "WIKI_RECALL_THRESHOLD", "WIKI_RECALL_FEATURE"):
        monkeypatch.delenv(name, raising=False)
    blocked = signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM, signal.SIGHUP))
    yield
    signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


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


@pytest.mark.parametrize("cosine, strategy, printed", [
    (0.60, "bm25+rerank:cosine:x", True),
    (0.40, "bm25+rerank:cosine:x", False),                  # under the threshold
    (0.60, "bm25+rerank:noop-no-backend", False),           # BM25 order says nothing of relevance
])
def test_the_hook_prints_the_envelope_only_for_a_relevant_page(monkeypatch, tmp_path, capsys, cosine, strategy, printed):
    monkeypatch.delenv("WIKI_RECALL_THRESHOLD", raising=False)
    monkeypatch.delenv("WIKI_RECALL_FEATURE", raising=False)
    mod = load(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": strategy, "candidates": [
        {"page": "wiki/things/backup.md", "text": "The backup job runs every night at 03:10.",
         "cosine": {mod.QWEN: cosine}}]})
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"prompt": "how is the backup scheduled every night"})))
    assert mod.hook() == 0
    out = capsys.readouterr().out
    if not printed:
        assert out == ""
        return
    envelope = json.loads(out)["hookSpecificOutput"]
    assert envelope["hookEventName"] == "UserPromptSubmit"
    assert "[[backup]] (`wiki/things/backup.md`)" in envelope["additionalContext"]
    assert "every night at 03:10" in envelope["additionalContext"]


PROMPT = "how is the backup scheduled every night"


def running(pid):
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(stat) and not stat.startswith("Z")    # a zombie has exited: its parent has not collected it


EMBEDDER = "_llama_embedding_at(next(iter(rerank.LOCAL_GGUF)), [sys.stdin.read()], 512)"
CROSS_ENCODER = "cross_encode(sys.stdin.read(), ['a page'])"


def stop_a_search(tmp_path, how, call=EMBEDDER):
    """Run the hook on a search that hangs in `call`, one of the two places where
    rerank.py runs llama-embedding (here a stand-in), and end its wait by `how`:
    the timeout or a signal. The embedder must have the prompt from a pipe.
    Returns the finished hook, which of retrieve.py and the embedder still run,
    and the files under tmp_path that hold the prompt."""
    seen, leader, temp = tmp_path / "seen.json", tmp_path / "retrieve.pid", tmp_path / "temp"
    temp.mkdir()
    (tmp_path / "vault" / ".git").mkdir(parents=True)
    embedder = tmp_path / "llama-embedding"
    embedder.write_text(f"#!{sys.executable}\n"
                        "import json, os, stat, sys, time\n"
                        f"seen = {str(seen)!r}\n"
                        "with open(sys.argv[sys.argv.index('-f') + 1], encoding='utf-8') as fh:\n"
                        "    mode = os.fstat(fh.fileno()).st_mode\n"
                        f"    got = {PROMPT!r} in fh.read()\n"
                        "with open(seen + '.new', 'w') as fh:\n"
                        "    json.dump([os.getppid(), os.getpid(), stat.S_ISFIFO(mode), got], fh)\n"
                        "os.replace(seen + '.new', seen)\n"
                        "time.sleep(30)\n", encoding="utf-8")
    embedder.chmod(0o755)
    stub = tmp_path / "stub-retrieve.py"
    stub.write_text("import importlib.util, os, sys\n"
                    f"open({str(leader)!r}, 'w').write(str(os.getpid()))\n"
                    f"spec = importlib.util.spec_from_file_location('rerank', {str(SCRIPT.parent / 'rerank.py')!r})\n"
                    "rerank = importlib.util.module_from_spec(spec)\n"
                    "spec.loader.exec_module(rerank)\n"
                    f"rerank.LLAMA_EMBEDDING = {str(embedder)!r}\n"
                    f"rerank.{call}\n",
                    encoding="utf-8")
    driver = tmp_path / "hook.py"
    driver.write_text("import importlib.util, pathlib, signal, sys\n"
                      # whatever the test runner ignores, the hook starts with the defaults
                      "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
                      "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
                      "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                      f"spec = importlib.util.spec_from_file_location('recall', {str(SCRIPT)!r})\n"
                      "recall = importlib.util.module_from_spec(spec)\n"
                      "spec.loader.exec_module(recall)\n"
                      f"recall.RETRIEVE = pathlib.Path({str(stub)!r})\n"
                      f"recall.RETRIEVE_TIMEOUT_SEC = {2 if how == 'timeout' else 20}\n"
                      "sys.argv = ['recall.py', '--hook']\n"
                      "sys.exit(recall.main())\n", encoding="utf-8")
    env = dict(os.environ, WIKI_VAULT=str(tmp_path / "vault"), TMPDIR=str(temp))
    env.pop("WIKI_RECALL", None)
    hook = subprocess.Popen([sys.executable, str(driver)], env=env, text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        hook.stdin.write(json.dumps({"prompt": PROMPT}))
        hook.stdin.close()
        for _ in range(100):
            if seen.exists():
                break
            time.sleep(0.05)
        assert seen.exists(), "the embedder never started"
        *pids, piped, got = json.loads(seen.read_text())
        assert got, "the embedder did not get the prompt"
        assert piped, "the embedder was given the prompt in a file"
        if how != "timeout":
            hook.send_signal(how)
        hook.wait(timeout=2.5 if how != "timeout" else 4)      # long before the embedder ends by itself
        for _ in range(20):                          # a killed process takes a moment to go
            left = [pid for pid in pids if running(pid)]
            if not left:
                break
            time.sleep(0.1)
        out = hook.stdout.read()
    finally:
        hook.kill()
        hook.wait()
        # retrieve.py's group holds the embedder too, unless recall.py gave it none
        for pid in (lambda: leader.read_text(), lambda: json.loads(seen.read_text())[1]):
            for kill in (os.killpg, os.kill):
                with contextlib.suppress(OSError, ValueError):      # not started, or gone
                    kill(int(pid()), signal.SIGKILL)
        hook.stdout.close()
        hook.stderr.close()
    kept = [p for p in tmp_path.rglob("*") if p != embedder                  # its source names the prompt
            and stat.S_ISREG(p.lstat().st_mode) and PROMPT.encode() in p.read_bytes()]
    return subprocess.CompletedProcess(hook.args, hook.returncode, out), left, kept


STOPS = pytest.mark.parametrize("how", ["timeout", signal.SIGINT, signal.SIGTERM, signal.SIGHUP],
                                ids=["timeout", "ctrl-c", "sigterm", "sighup"])


@STOPS
def test_a_search_the_hook_stops_waiting_for_leaves_no_process(tmp_path, how):
    """retrieve.py's rerank spawns a grandchild (llama-embedding); the whole
    process group is killed, so no orphan keeps holding the model."""
    hook, left, _ = stop_a_search(tmp_path, how)
    assert left == []
    if how == "timeout":
        assert hook.returncode == 0 and hook.stdout == ""
        line = (tmp_path / "vault" / ".git" / "wiki-recall.log").read_text(encoding="utf-8").splitlines()[-1]
        assert json.loads(line)["action"] == "error"


@STOPS
def test_a_search_the_hook_stops_waiting_for_leaves_no_prompt_on_disk(tmp_path, how):
    _, _, kept = stop_a_search(tmp_path, how)
    assert kept == []
    assert not list((tmp_path / "temp").iterdir())


def test_a_search_stopped_in_the_cross_encoder_leaves_nothing(tmp_path):
    _, left, kept = stop_a_search(tmp_path, signal.SIGTERM, CROSS_ENCODER)
    assert left == []
    assert kept == []
    assert not list((tmp_path / "temp").iterdir())


@pytest.mark.parametrize("first, status", [(signal.SIGINT, -signal.SIGINT), (signal.SIGTERM, 128 + signal.SIGTERM),
                                           (signal.SIGHUP, 128 + signal.SIGHUP)], ids=["ctrl-c", "sigterm", "sighup"])
def test_a_second_signal_does_not_cut_the_clean_up_short(tmp_path, first, status):
    driver = tmp_path / "stopped.py"
    driver.write_text("import importlib.util, os, signal, sys, time\n"
                      "stops = signal.SIGINT, signal.SIGTERM, signal.SIGHUP\n"
                      "for sig in stops:\n"
                      "    signal.signal(sig, signal.SIG_DFL)\n"
                      f"spec = importlib.util.spec_from_file_location('recall', {str(SCRIPT)!r})\n"
                      "recall = importlib.util.module_from_spec(spec)\n"
                      "spec.loader.exec_module(recall)\n"
                      "def search(prompt):\n"
                      "    try:\n"
                      f"        os.kill(os.getpid(), {int(first)})\n"
                      "        time.sleep(5)\n"
                      "    finally:\n"                      # stands for retrieve()'s clean-up
                      "        for sig in stops:\n"
                      "            os.kill(os.getpid(), sig)\n"
                      "            time.sleep(0.02)\n"
                      "        print('clean')\n"
                      "recall.decide = search\n"
                      f"sys.argv = ['recall.py', {PROMPT!r}]\n"
                      "sys.exit(recall.main())\n", encoding="utf-8")
    ended = subprocess.run([sys.executable, str(driver)], env=dict(os.environ, WIKI_VAULT=str(tmp_path)),
                           capture_output=True, text=True, timeout=20)
    assert (ended.stdout, ended.returncode) == ("clean\n", status)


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


def rendered(mod, monkeypatch, text, prompt="when does the backup job run every night"):
    pool = [{"page": "wiki/a.md", "text": text, "cosine": {mod.QWEN: 0.60}}]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    decision = mod.decide(prompt)
    assert decision["action"] == "inject"
    return decision["pointers"][0], mod.render(decision)


FACT = "The backup job runs every night at 03:10 on the storage box."
OTHER = "A cloud copy was too slow and nobody restored from it."


@pytest.mark.parametrize("chunk, section", [
    # the chunk starts mid-section: the heading below belongs to the next one
    (f"{FACT}\n\n## Rejected alternatives\n\n{OTHER}", ""),
    # two headings above and below: the nearest one above, not the first
    (f"# Backups\n\n## Schedule\n\n{FACT}\n\n## Rejected alternatives\n\n{OTHER}", "Schedule"),
    # the quoted line is itself a heading
    (f"## Schedule\n\n{OTHER}\n\n### When the backup job runs every night\n\nAt 03:10.",
     "When the backup job runs every night"),
    # a comment in a code block, and a tag, are not headings
    (f"## Schedule\n\n```sh\n# list the jobs\nbackup --list\n```\n\n#backups\n{FACT}", "Schedule"),
    (f"```sh\n# list the jobs\n# {FACT}\n```", ""),
    # cut inside a code block: the first fence closes it, as the next one's language tells
    (f"# list the jobs\nbackup --list\n```\n\n## Schedule\n\n{FACT}\n\n```sh\n# restore\n```", "Schedule"),
    # cut inside one with no language in sight: which side is code cannot be told, so no section
    (f"# list the jobs\nbackup --list\n```\n\n{FACT}", ""),
    # cut inside a block that opens in this chunk
    (f"## Schedule\n\n{FACT}\n\n```sh\n# restore\nbackup --restore", "Schedule"),
    # a block that shows a fenced example: the other mark, or a shorter fence, does not close it
    (f"## Schedule\n\n~~~markdown\n```\n# list the jobs\n```\n~~~\n\n{FACT}", "Schedule"),
    (f"## Schedule\n\n~~~markdown\n```sh\n# list the jobs\n```\n~~~\n\n{FACT}", "Schedule"),
    (f"## Schedule\n\n````markdown\n```\n# list the jobs\n```\n````\n\n{FACT}", "Schedule"),
    # cut inside such a block, before and after its example
    (f"```sh\n# list the jobs\n```\n~~~\n\n## Schedule\n\n{FACT}\n\n~~~sh\n# restore\n~~~", "Schedule"),
    (f"# list the jobs\n~~~\n\n{FACT}\n\n```sh\n# restore\n```", ""),
    # cut at both ends, in blocks of different marks
    (f"# list the jobs\n~~~\n\n{FACT}\n\n```sh\n# restore", ""),
    (f"## Schedule\n\n{FACT}\n\n~~~\n# list the jobs\n~~~\n\n```sh\n# restore", "Schedule"),
    # a fence with a language is text in a block that a language opened
    (f"## Schedule\n\n~~~markdown\n~~~sh\n```\n# list the jobs\n```\n~~~\n\n{FACT}", "Schedule"),
])
def test_the_section_named_is_the_one_the_quoted_line_is_in(monkeypatch, tmp_path, chunk, section):
    mod = load(monkeypatch, tmp_path)
    pointer, text = rendered(mod, monkeypatch, chunk)
    assert "backup job runs every night" in pointer["excerpt"]
    assert pointer["section"] == section
    assert ("§" in text) is bool(section)


def test_the_eval_measures_the_pointer_the_hook_would_print(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("WIKI_RECALL_FEATURE", raising=False)
    mod = load(monkeypatch, tmp_path)
    prompt = "where does the alpha service run"
    text = "The alpha service runs on the second box.\n\n## Rejected alternatives\n\nNone worth keeping."
    _, shown = rendered(mod, monkeypatch, text, prompt)
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("qwen     0.60"))
    assert int(row.split("|")[-1]) == len(shown)


def cached_eval(mod, monkeypatch, tmp_path, capsys, strategy="bm25+rerank:cosine:x"):
    """One --eval --cache run: (queries retrieved, stdout, stderr)."""
    asked = []

    def retrieve(query):
        asked.append(query)
        return {"strategy": strategy,
                "candidates": [{"page": "wiki/a.md", "text": "t", "cosine": {mod.QWEN: 0.60}}]}

    monkeypatch.setattr(mod, "retrieve", retrieve)
    assert mod.evaluate(sweep_gold(tmp_path), str(tmp_path / "cache.json")) == 0
    out = capsys.readouterr()
    return len(asked), out.out, out.err


def write_index(mod, input_hash):
    path = mod.VAULT_ROOT / ".vault-meta" / "bm25" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"docs": {"c-000001:0": {"input_hash": input_hash, "dl": 3}}}), encoding="utf-8")


def write_vectors(mod, *hashes):
    path = mod.VAULT_ROOT / ".vault-meta" / "embed-cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({f"x:v1:{h}": [1.0] for h in hashes}), encoding="utf-8")


def test_a_reused_cache_answers_only_for_what_made_it(monkeypatch, tmp_path, capsys):
    """The key is the prompt alone, so the file says which retrieval answered it."""
    monkeypatch.delenv("WIKI_DENSE_FILL", raising=False)
    mod = load(monkeypatch, tmp_path)
    engine = tmp_path / "engine"
    engine.mkdir()
    for name in ("retrieve.py", "rerank.py", "bm25-index.py"):
        (engine / name).write_text("v1", encoding="utf-8")
    monkeypatch.setattr(mod, "RETRIEVE", engine / "retrieve.py")
    write_index(mod, "h1")

    def run():
        return cached_eval(mod, monkeypatch, tmp_path, capsys)

    asked, out, _ = run()
    assert asked == 1 and "strategy=bm25+rerank:cosine:x" in out and "index=none" not in out
    asked, again, err = run()
    assert asked == 0 and err == ""
    assert again.splitlines()[1:] == out.splitlines()[1:]
    # what only this script reads leaves the retrieval as it was
    monkeypatch.setenv("WIKI_RECALL_THRESHOLD", "0.50")
    assert run()[0] == 0
    write_index(mod, "h2")
    asked, moved, err = run()
    assert asked == 1 and "index" in err and "discarded" in err
    assert moved.splitlines()[0] != out.splitlines()[0]              # the header names the new index
    assert run()[0] == 0
    write_vectors(mod, "h2")                                         # the dense fill has more to draw from
    asked, _, err = run()
    assert asked == 1 and "vectors" in err and "discarded" in err
    assert run()[0] == 0
    (engine / "rerank.py").write_text("v2", encoding="utf-8")        # same index, other ranking code
    asked, _, err = run()
    assert asked == 1 and "engine" in err
    monkeypatch.setenv("WIKI_DENSE_FILL", "0")                       # and a switch that changes it
    asked, _, err = run()
    assert asked == 1 and "env" in err
    # an index that went away is not the one the answers came from
    (mod.VAULT_ROOT / ".vault-meta" / "bm25" / "index.json").unlink()
    asked, out, _ = run()
    assert asked == 1 and "index=none" in out


def test_a_cache_with_no_record_of_what_made_it_is_not_used(monkeypatch, tmp_path, capsys):
    mod = load(monkeypatch, tmp_path)
    query = mod.query_for("where does the alpha service run")
    old = {mod.hashlib.sha256(query.encode("utf-8")).hexdigest(): {"strategy": "s", "candidates": []}}
    (tmp_path / "cache.json").write_text(json.dumps(old), encoding="utf-8")
    asked, _, err = cached_eval(mod, monkeypatch, tmp_path, capsys)
    assert asked == 1 and "discarded" in err


def test_a_file_that_is_no_cache_is_left_alone(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "s", "candidates": []})
    gold = sweep_gold(tmp_path)
    before = Path(gold).read_bytes()
    with pytest.raises(SystemExit):
        mod.evaluate(gold, gold)                                    # --cache given the gold file
    assert Path(gold).read_bytes() == before


@pytest.mark.parametrize("write, name", [(write_index, "index"), (write_vectors, "vectors")])
def test_a_corpus_that_moved_during_the_run_leaves_no_cache(monkeypatch, tmp_path, capsys, write, name):
    """An index rebuilt meanwhile, or chunks the run's first queries embedded for its later ones."""
    mod = load(monkeypatch, tmp_path)
    write(mod, "h1")

    def retrieve(query):
        write(mod, "h2")
        return {"strategy": "s", "candidates": []}

    monkeypatch.setattr(mod, "retrieve", retrieve)
    assert mod.evaluate(sweep_gold(tmp_path), str(tmp_path / "cache.json")) == 0
    assert f"WARN: {name} changed during the run" in capsys.readouterr().err
    assert not (tmp_path / "cache.json").exists()


def test_an_answer_given_without_an_embedder_is_never_reused(monkeypatch, tmp_path, capsys):
    mod = load(monkeypatch, tmp_path)
    for noop in ("bm25+rerank:noop-no-backend", "bm25+rerank:noop-embed-error"):
        asked, out, _ = cached_eval(mod, monkeypatch, tmp_path, capsys, strategy=noop)
        assert asked == 1 and "0 of 1 retrievals from the cache" in out
    assert cached_eval(mod, monkeypatch, tmp_path, capsys)[0] == 1      # the embedder is back
    assert cached_eval(mod, monkeypatch, tmp_path, capsys)[0] == 0


def write_page(mod, name, data):
    path = mod.VAULT_ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def page_lines_shown(mod, monkeypatch, *pages):
    """The lines render() gives for these pages, picked in this order."""
    pool = [{"page": page, "text": FACT, "cosine": {mod.QWEN: 0.60}} for page in pages]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    return mod.render(mod.decide("when does the backup job run every night")).splitlines()[1:-1]


def plain_line(page):
    return f'- [[{Path(page).stem}]] (`{page}`): "{FACT}"'


def stale_line(page, note):
    return f'- [[{Path(page).stem}]] (`{page}`) [{note}]: "{FACT}"'


SUPERSEDED = '---\nstatus: superseded\nrelations:\n  replaced_by: ["[[new-box]]", "[[cloud|the cloud]]"]\n---\nOld.\n'
SUPERSEDED_NOTE = "status: superseded; replaced by [[new-box]], [[cloud]]"


@pytest.mark.parametrize("data, note", [
    (SUPERSEDED, SUPERSEDED_NOTE),
    ('---\nstatus: "Archived"\n---\n', "status: archived"),
    ('---\nstatus: deprecated\nreplaced_by: "[[new-box]]"\n---\n', "status: deprecated; replaced by [[new-box]]"),
    (SUPERSEDED.replace("\n", "\r\n"), SUPERSEDED_NOTE),
    (SUPERSEDED.encode("utf-8") + b"\xff\n", SUPERSEDED_NOTE),
    ('---\nstatus: closed\nreplaced_by: ["[[a]]", "[[b]]", "[[c]]"]\n---\n', "status: closed; replaced by [[a]], [[b]], [[c]]"),
], ids=["two-replacements", "no-replacement", "one-link", "windows-lines", "not-utf-8", "three-replacements"])
def test_a_stale_page_line_says_its_status_and_replacements(monkeypatch, tmp_path, data, note):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/old.md", data)
    assert page_lines_shown(mod, monkeypatch, "wiki/old.md") == [stale_line("wiki/old.md", note)]


def test_each_of_two_pages_gets_its_own_status(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/old.md", SUPERSEDED)
    write_page(mod, "wiki/shut.md", "---\nstatus: closed\n---\n")
    assert page_lines_shown(mod, monkeypatch, "wiki/old.md", "wiki/shut.md") == [
        stale_line("wiki/old.md", SUPERSEDED_NOTE), stale_line("wiki/shut.md", "status: closed")]


@pytest.mark.parametrize("data", [
    '---\nstatus: active\nreplaced_by: "[[new-box]]"\n---\n',
    '---\nreplaced_by: "[[new-box]]"\n---\n',
    "status: superseded\n",
    None,
], ids=["current", "no-status", "no-frontmatter", "no-file"])
def test_the_line_of_any_other_page_has_no_addition(monkeypatch, tmp_path, data):
    mod = load(monkeypatch, tmp_path)
    if data is not None:
        write_page(mod, "wiki/a.md", data)
    write_page(mod, "wiki/old.md", SUPERSEDED)
    assert page_lines_shown(mod, monkeypatch, "wiki/a.md", "wiki/old.md") == [
        plain_line("wiki/a.md"), stale_line("wiki/old.md", SUPERSEDED_NOTE)]


def test_a_page_that_cannot_be_opened_keeps_its_line_and_the_other(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/locked.md", SUPERSEDED)
    read_text = Path.read_text

    def refuse(path, *args, **kwargs):
        if path.name == "locked.md":
            raise PermissionError(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse)
    write_page(mod, "wiki/old.md", SUPERSEDED)
    assert page_lines_shown(mod, monkeypatch, "wiki/locked.md", "wiki/old.md") == [
        plain_line("wiki/locked.md"), stale_line("wiki/old.md", SUPERSEDED_NOTE)]


def test_the_stale_statuses_are_those_of_contextual_prefix(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/a.md", "---\nstatus: mothballed\n---\n")
    mod.contextual_prefix().STALE_STATUSES.add("mothballed")
    assert page_lines_shown(mod, monkeypatch, "wiki/a.md") == [stale_line("wiki/a.md", "status: mothballed")]


def test_the_eval_measures_a_stale_page_line_with_its_addition(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("WIKI_RECALL_FEATURE", raising=False)
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/a.md", SUPERSEDED)
    _, shown = rendered(mod, monkeypatch, FACT, "where does the alpha service run")
    assert SUPERSEDED_NOTE in shown
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("qwen     0.60"))
    assert int(row.split("|")[-1]) == len(shown)


@pytest.mark.parametrize("data", ['---\nstatus: active\n---\n', None], ids=["current", "no-file"])
def test_the_page_after_a_stale_one_has_no_addition(monkeypatch, tmp_path, data):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/old.md", SUPERSEDED)
    if data is not None:
        write_page(mod, "wiki/a.md", data)
    assert page_lines_shown(mod, monkeypatch, "wiki/old.md", "wiki/a.md") == [
        stale_line("wiki/old.md", SUPERSEDED_NOTE), plain_line("wiki/a.md")]


def test_the_addition_leaves_the_section_and_the_quoted_text_as_they_are(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    chunk = "## Schedule\n\n" + "The backup job runs every night at 03:10 on the storage box. " * 5      # cut at EXCERPT_CHARS
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": [
        {"page": "wiki/old.md", "text": chunk, "cosine": {mod.QWEN: 0.60}}]})

    def lines():
        return mod.render(mod.decide("when does the backup job run every night")).splitlines()[1:-1]

    plain, = lines()                                          # no file yet
    assert " §Schedule: " in plain and plain.endswith('…"')
    write_page(mod, "wiki/old.md", SUPERSEDED)
    assert lines() == [plain.replace(" §Schedule: ", f" §Schedule [{SUPERSEDED_NOTE}]: ")]


def test_a_status_taken_out_of_contextual_prefix_no_longer_counts(monkeypatch, tmp_path):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/old.md", SUPERSEDED)
    mod.contextual_prefix().STALE_STATUSES.clear()
    assert page_lines_shown(mod, monkeypatch, "wiki/old.md") == [plain_line("wiki/old.md")]


def test_the_eval_measures_each_of_two_lines_with_its_addition(monkeypatch, tmp_path, capsys):
    mod = load(monkeypatch, tmp_path)
    write_page(mod, "wiki/a.md", "---\nstatus: closed\n---\n")
    write_page(mod, "wiki/old.md", SUPERSEDED)
    pool = [{"page": page, "text": FACT, "cosine": {mod.QWEN: 0.60}} for page in ("wiki/a.md", "wiki/old.md")]
    monkeypatch.setattr(mod, "retrieve", lambda query: {"strategy": "bm25+rerank:cosine:x", "candidates": pool})
    shown = mod.render(mod.decide("where does the alpha service run"))
    assert "[status: closed]" in shown and SUPERSEDED_NOTE in shown
    assert mod.evaluate(sweep_gold(tmp_path)) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("qwen     0.60"))
    assert int(row.split("|")[-1]) == len(shown)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["sigterm", "sighup"])
def test_a_signal_while_a_page_is_read_still_stops_the_hook(tmp_path, sig):
    """read_page() leaves a missing page by SystemExit, and so does stop(): only the first is a page that cannot be read."""
    vault = tmp_path / "vault"
    (vault / ".git").mkdir(parents=True)
    (vault / "wiki").mkdir()
    (vault / "wiki" / "old.md").write_text(SUPERSEDED, encoding="utf-8")
    driver = tmp_path / "hook.py"
    driver.write_text("import importlib.util, io, json, os, pathlib, signal, sys\n"
                      "for stop in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):\n"
                      "    signal.signal(stop, signal.SIG_DFL)\n"
                      f"spec = importlib.util.spec_from_file_location('recall', {str(SCRIPT)!r})\n"
                      "recall = importlib.util.module_from_spec(spec)\n"
                      "spec.loader.exec_module(recall)\n"
                      "recall.retrieve = lambda query: {'strategy': 'bm25+rerank:cosine:x', 'candidates': [\n"
                      f"    {{'page': 'wiki/old.md', 'text': {FACT!r}, 'cosine': {{recall.QWEN: 0.60}}}}]}}\n"
                      "read_text = pathlib.Path.read_text\n"
                      "def read(path, *args, **kwargs):\n"
                      "    if path.name == 'old.md':\n"
                      f"        os.kill(os.getpid(), {int(sig)})\n"
                      "    return read_text(path, *args, **kwargs)\n"
                      "pathlib.Path.read_text = read\n"
                      f"sys.stdin = io.StringIO(json.dumps({{'prompt': {PROMPT!r}}}))\n"
                      "sys.argv = ['recall.py', '--hook']\n"
                      "sys.exit(recall.main())\n", encoding="utf-8")
    ended = subprocess.run([sys.executable, str(driver)], env=dict(os.environ, WIKI_VAULT=str(vault)),
                           capture_output=True, text=True, timeout=20)
    assert (ended.stdout, ended.returncode) == ("", 128 + sig)
