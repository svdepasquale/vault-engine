"""Pytest suite for semantic-scan.py — pair selection over a synthetic embed cache,
--dump's output, the round's date stamp, how a passage is joined to its neighbouring
chunks, and a judge that fails. The judge itself is a model call, not exercised here.

Run: <engine>/maintenance/run-tests.sh
"""
from __future__ import annotations
import importlib.util, io, json, re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "semantic-scan.py"


def load(monkeypatch, vault):
    monkeypatch.setenv("WIKI_VAULT", str(vault))   # VAULT_ROOT is read at import
    spec = importlib.util.spec_from_file_location("semantic_scan", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def page(vault, name, updated, body):
    (vault / "wiki" / f"{name}.md").write_text(f"---\nupdated: {updated}\n---\n{body}\n", encoding="utf-8")


def test_dump_writes_the_pairs_and_leaves_the_round_undated(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    page(tmp_path, "alpha", "2026-01-02", "The port is 8080, see [[beta]].")
    page(tmp_path, "beta", "2026-01-03", "The port is 9090.")
    page(tmp_path, "gamma", "2026-01-04", "No links here.")
    scan = load(monkeypatch, tmp_path)
    pairs = [(0.91, "wiki/alpha.md", {"_id": "c-1:0", "raw_text": "The port is 8080"},
              "wiki/beta.md", {"_id": "c-2:0", "raw_text": "The port is 9090"}),
             (0.75, "wiki/beta.md", {"_id": "c-2:1", "raw_text": "x"},
              "wiki/gamma.md", {"_id": "c-3:0", "raw_text": "y"})]
    out = tmp_path / "learn.md"

    assert scan.dump(pairs, 1, out) == 0

    text = out.read_text(encoding="utf-8")
    assert "## 1. cos 0.910 — wiki/alpha.md (updated 2026-01-02, links B: yes)" in text
    assert "## 2." not in text   # past the top --pairs a pair is only listed, and only if unlinked
    assert "- 0.750  wiki/beta.md  <>  wiki/gamma.md  [c-2:1 | c-3:0]" in text
    # The round is dated at its end (--stamp), not when its pairs are written out.
    assert not (tmp_path / ".vault-meta" / "last-learning").exists()
    assert not (tmp_path / "wiki" / ".lint" / ".last-learning").exists()   # the old untracked stamp


def test_pairs_are_the_closest_passages_of_two_different_pages(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    scan = load(monkeypatch, tmp_path)
    cache = {}
    def chunk(page, n, vector):
        d = {"page_path": f"wiki/{page}.md", "chunk_index": n, "raw_text": f"{page} {n}",
             "contextualized_text": f"{page} {n}"}
        path = tmp_path / ".vault-meta" / "chunks" / page / f"chunk-{n:03d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d), encoding="utf-8")
        if vector:
            cache[scan.QKEY + scan._rerank.input_hash(d)] = vector
    chunk("alpha", 0, [3.0, 4.0, 0.0])      # not unit length: the cosine is taken on normalized vectors
    chunk("alpha", 1, [3.0, 4.0, 0.0])      # the same page: no pair with its own passages
    chunk("beta", 0, [4.0, 3.0, 0.0])
    chunk("beta", 1, [0.0, 5.0, 0.0])       # the same two pages, less close: the first pair stands
    chunk("gamma", 0, [0.0, 1.0, 1.0])
    chunk("delta", 0, None)                 # no vector yet
    scan.CACHE.write_text(json.dumps(cache), encoding="utf-8")

    def found(limit, floor):
        return [(round(s, 6), a, da["_id"], b, db["_id"]) for s, a, da, b, db in scan.load_pairs(limit, floor)]

    first = (0.96, "wiki/alpha.md", "alpha/chunk-000", "wiki/beta.md", "beta/chunk-000")
    assert found(10, 0.7) == [first, (0.707107, "wiki/beta.md", "beta/chunk-001", "wiki/gamma.md", "gamma/chunk-000")]
    assert [p[0] for p in found(10, 0.5)] == [0.96, 0.707107, 0.565685]
    assert found(1, 0.5) == [first]


def test_a_link_in_a_table_row_counts_as_a_link(tmp_path, monkeypatch):
    # There the alias pipe is escaped, and the page name must not keep the backslash.
    (tmp_path / "wiki").mkdir()
    page(tmp_path, "alpha", "2026-01-02", "| x | [[beta\\|the beta page]] |\n| y | [[things/gamma \\| g]] |\n"
                                          "[[delta|plain]] [[epsilon#part]]")
    page(tmp_path, "beta", "2026-01-03", "No links here.")
    scan = load(monkeypatch, tmp_path)
    assert scan.page_meta("wiki/alpha.md") == ("2026-01-02", {"beta", "gamma", "delta", "epsilon"})
    out = tmp_path / "learn.md"
    pair = (0.91, "wiki/alpha.md", {"_id": "c-1:0", "raw_text": "x"}, "wiki/beta.md", {"_id": "c-2:0", "raw_text": "y"})
    assert scan.dump([pair], 1, out) == 0
    assert "## Page pairs linking neither way (0 of 1)" in out.read_text(encoding="utf-8")


def test_stamp_dates_the_round_without_reading_any_pair(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    scan = load(monkeypatch, tmp_path)
    monkeypatch.setattr(scan, "load_pairs", lambda *a: (_ for _ in ()).throw(AssertionError("pairs read")))
    monkeypatch.setattr("sys.argv", ["semantic-scan.py", "--stamp"])
    assert scan.main() == 0
    stamp = (tmp_path / ".vault-meta" / "last-learning").read_text(encoding="utf-8")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d\n", stamp)


def chunks(folder, texts):
    folder.mkdir(parents=True)
    for i, text in enumerate(texts):
        (folder / f"chunk-{i:03d}.json").write_text(json.dumps({"raw_text": text}), encoding="utf-8")


def test_with_neighbours_shows_the_overlap_between_chunks_once(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    scan = load(monkeypatch, tmp_path)
    tail1 = "The backup job runs at boot behind a reachability wait."
    tail2 = "Its key lives in the password manager and nowhere else."
    first = "First paragraph of the page.\n\n" + tail1
    second = tail1 + "\n\nSecond chunk's own paragraph. " + tail2      # as the chunker writes it: tail, blank line, new text
    third = tail2 + "\n\nThird chunk's own paragraph."
    chunks(tmp_path / "c", [first, second, third])
    d = {"_path": tmp_path / "c" / "chunk-001.json", "raw_text": second}

    text = scan.with_neighbours(d)

    assert text.count(tail1) == 1 and text.count(tail2) == 1
    assert text == ("First paragraph of the page.\n\n" + tail1 + "\n\nSecond chunk's own paragraph. " + tail2
                    + "\n\nThird chunk's own paragraph.")


def test_with_neighbours_leaves_chunks_without_an_overlap_as_they_are(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    scan = load(monkeypatch, tmp_path)
    chunks(tmp_path / "c", ["Alpha paragraph.", "Beta paragraph.", "Gamma paragraph."])
    d = {"_path": tmp_path / "c" / "chunk-000.json", "raw_text": "Alpha paragraph."}

    assert scan.with_neighbours(d) == "Alpha paragraph.\n\nBeta paragraph."
    assert scan.without_overlap("ends with a short tail", "tail and then more") == "tail and then more"   # under 20 characters: not a seed



def scan_with_one_pair(tmp_path, monkeypatch, refusal, body=b'{"error":"no such level"}'):
    """main() over two pairs, with a judge that answers `refusal` (an HTTP status) to every request; None: nobody listens."""
    import io
    import urllib.error
    (tmp_path / "wiki").mkdir()
    page(tmp_path, "alpha", "2026-01-02", "The port is 8080.")
    page(tmp_path, "beta", "2026-01-03", "The port is 9090.")
    monkeypatch.setenv("WIKI_SCAN_URL", "http://127.0.0.1:8080")     # whatever the machine is set to
    scan = load(monkeypatch, tmp_path)
    pair = (0.91, "wiki/alpha.md", {"_id": "c-1:0", "raw_text": "The port is 8080"},
            "wiki/beta.md", {"_id": "c-2:0", "raw_text": "The port is 9090"})
    monkeypatch.setattr(scan, "load_pairs", lambda n, min_cos: [pair, pair])
    monkeypatch.setattr(scan, "with_neighbours", lambda d: d["raw_text"])

    def refuse(prompt, model, max_tokens, reasoning):
        if refusal is None:
            raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        raise urllib.error.HTTPError("http://judge", refusal, "refused", {}, io.BytesIO(body))

    monkeypatch.setattr(scan, "ask", refuse)
    out = tmp_path / "proposals.md"
    out.write_text("the last round's report\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["semantic-scan.py", "--pairs", "2", "--out", str(out)])
    return scan.main(), out.read_text(encoding="utf-8")


def test_a_request_the_server_refuses_stops_the_scan_and_keeps_the_last_report(tmp_path, monkeypatch, capsys):
    code, report = scan_with_one_pair(tmp_path, monkeypatch, 400)
    assert code == 2
    assert report == "the last round's report\n"
    assert "refused the request (HTTP 400)" in capsys.readouterr().err


@pytest.mark.parametrize("status", [308, 401, 403, 404, 405, 422])
def test_any_refusal_that_every_pair_would_get_stops_the_scan(tmp_path, monkeypatch, capsys, status):
    # A wrong path, model or credential: the message says which URL and what it answered.
    code, report = scan_with_one_pair(tmp_path, monkeypatch, status, b"no route here")
    assert code == 2
    assert report == "the last round's report\n"
    err = capsys.readouterr().err
    assert f"(HTTP {status})" in err and "http://127.0.0.1:8080/v1/chat/completions" in err and "no route here" in err


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080", "http://127.0.0.1:8080/", "http://127.0.0.1:8080/v1",
                                 "http://127.0.0.1:8080/v1/"])
def test_the_judge_url_may_carry_the_api_prefix(tmp_path, monkeypatch, url):
    monkeypatch.setenv("WIKI_SCAN_URL", url)
    assert load(monkeypatch, tmp_path).API == "http://127.0.0.1:8080/v1/chat/completions"


@pytest.mark.parametrize("status, body", [
    (400, b'{"error":{"code":400,"type":"exceed_context_size_error"}}'),
    (413, b"too large"),
])
def test_a_pair_too_long_for_the_context_does_not_stop_the_scan(tmp_path, monkeypatch, status, body):
    code, report = scan_with_one_pair(tmp_path, monkeypatch, status, body)
    assert code == 0
    assert report != "the last round's report\n"


@pytest.mark.parametrize("status", [408, 429, 503])
def test_a_passing_error_on_a_pair_is_recorded_and_the_scan_goes_on(tmp_path, monkeypatch, status):
    code, report = scan_with_one_pair(tmp_path, monkeypatch, status)
    assert code == 0
    assert report != "the last round's report\n"


def test_a_scan_with_no_server_listening_keeps_the_last_report(tmp_path, monkeypatch, capsys):
    code, report = scan_with_one_pair(tmp_path, monkeypatch, None)
    assert code == 2
    assert report == "the last round's report\n"
    assert "Connection refused" in capsys.readouterr().err


def test_a_judge_that_dies_after_the_first_pair_is_counted(tmp_path, monkeypatch, capsys):
    import urllib.error
    (tmp_path / "wiki").mkdir()
    page(tmp_path, "alpha", "2026-01-02", "The port is 8080.")
    page(tmp_path, "beta", "2026-01-03", "The port is 9090.")
    monkeypatch.setenv("WIKI_SCAN_URL", "http://127.0.0.1:8080")
    scan = load(monkeypatch, tmp_path)
    pair = (0.91, "wiki/alpha.md", {"_id": "c-1:0", "raw_text": "The port is 8080"},
            "wiki/beta.md", {"_id": "c-2:0", "raw_text": "The port is 9090"})
    monkeypatch.setattr(scan, "load_pairs", lambda n, min_cos: [pair, pair, pair])
    monkeypatch.setattr(scan, "with_neighbours", lambda d: d["raw_text"])
    calls = []

    def dies(prompt, model, max_tokens, reasoning):
        calls.append(1)
        if len(calls) > 1:
            raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        return {"content": '{"relation": "none"}', "finish": "stop", "secs": 1.0}

    monkeypatch.setattr(scan, "ask", dies)
    out = tmp_path / "proposals.md"
    monkeypatch.setattr("sys.argv", ["semantic-scan.py", "--pairs", "3", "--out", str(out)])
    assert scan.main() == 0
    assert "0 of 3 pairs, 2 unanswered: the judge failed)" in out.read_text(encoding="utf-8").splitlines()[0]
    printed = capsys.readouterr().out
    summary = json.loads(printed[printed.index("\n{") + 1:])     # the JSON after the per-pair lines
    assert summary["errors"] == 2


def test_stamp_refuses_to_ride_along_with_a_dump(tmp_path, monkeypatch):
    (tmp_path / "wiki").mkdir()
    scan = load(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.argv", ["semantic-scan.py", "--stamp", "--dump", str(tmp_path / "learn.md")])
    with pytest.raises(SystemExit) as e:
        scan.main()
    assert e.value.code == 2
    assert not (tmp_path / ".vault-meta" / "last-learning").exists()


@pytest.mark.parametrize("model, asked, sent", [
    ("Muse-Glimmer-1.5-30B", "none", "low"),       # cannot switch it off: "none" would mean its highest
    ("Muse-Glimmer-1.5-30B", "high", "high"),
    ("another-model", "none", "none"),
])
def test_no_reasoning_becomes_the_least_effort_of_a_model_that_always_reasons(tmp_path, monkeypatch, model, asked, sent):
    scan = load(monkeypatch, tmp_path)
    seen = {}

    def answer(req, timeout):
        seen.update(json.loads(req.data))
        return io.BytesIO(b'{"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}')
    monkeypatch.setattr(scan.urllib.request, "urlopen", answer)

    scan.ask("a prompt", model, 100, asked)

    assert seen["reasoning_effort"] == sent
    assert seen["chat_template_kwargs"] == {"enable_thinking": sent != "none"}
