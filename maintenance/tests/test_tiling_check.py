"""tiling-check.py against a backend that refuses an over-long input.

Ollama cut an input longer than the embedder's context; llama-server answers
HTTP 500. The check then makes Ollama's cut itself (the first N-1 tokens and the
closing token, sent as a token array), and a page it still cannot embed fails
the run instead of leaving the report silently without it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent.parent
SCRIPT = ENGINE / "scripts" / "tiling-check.py"
MODEL = "stub-embed"
CONTEXT = 16          # tokens, specials included
OPEN, CLOSE = 101, 102


def backend(tokenize: bool, busy: tuple | None = None):
    """A llama-server look-alike: one word is one token, [OPEN] … [CLOSE] around them.

    busy: (status, message) — an over-long text gets that answer, with no word about its length.
    """
    seen: list = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._send(200, {"data": [{"id": MODEL}]}) if self.path == "/v1/models" else self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize" and tokenize:
                words = body["content"].split()
                return self._send(200, {"tokens": [OPEN] + list(range(1000, 1000 + len(words))) + [CLOSE]})
            if self.path == "/v1/embeddings":
                inp = body["input"]
                n = len(inp) if isinstance(inp, list) else len(inp.split()) + 2
                if n > CONTEXT and busy and not isinstance(inp, list):
                    return self._send(busy[0], {"error": {"code": busy[0], "message": busy[1]}})
                if n > CONTEXT:
                    return self._send(500, {"error": {"code": 500, "message": f"input ({n} tokens) is too large to process"}})
                seen.append(inp)
                return self._send(200, {"model": MODEL, "data": [{"embedding": [1.0, float(n), 0.5]}]})
            self._send(404, {})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def vault_with(tmp_path, bodies: dict[str, str]) -> Path:
    vault = tmp_path / "vault"
    (vault / "wiki" / "entities").mkdir(parents=True)
    (vault / ".vault-meta").mkdir()
    for name, body in bodies.items():
        (vault / "wiki" / "entities" / f"{name}.md").write_text(
            f"---\nname: {name}\ntype: entity\n---\n{body}\n", encoding="utf-8")
    return vault


def run(vault: Path, port: int, limit: int = CONTEXT):
    env = dict(os.environ, WIKI_VAULT=str(vault), WIKI_EMBED_URL=f"http://127.0.0.1:{port}",
               WIKI_TILING_MAX_TOKENS=str(limit))
    return subprocess.run([sys.executable, str(SCRIPT), "--model", MODEL],
                          env=env, capture_output=True, text=True, timeout=60)


def test_a_refused_input_is_cut_as_ollama_cut_it(tmp_path):
    server, seen = backend(tokenize=True)
    try:
        long_body = " ".join(f"w{i}" for i in range(40))          # 42 tokens against a context of 16
        r = run(vault_with(tmp_path, {"long": long_body, "short": "a few words only"}), server.server_address[1])
    finally:
        server.shutdown()
    assert r.returncode == 0, r.stderr
    assert "embedded: 2" in r.stdout and "embed_error" not in r.stdout
    cut = [i for i in seen if isinstance(i, list)]
    # The first N-1 tokens of the page, then the closing token; the short page went as text.
    assert cut == [[OPEN] + list(range(1000, 1000 + CONTEXT - 2)) + [CLOSE]]
    as_text = [i for i in seen if isinstance(i, str)]
    assert len(as_text) == 1 and as_text[0].strip() == "a few words only"


def test_a_page_that_cannot_be_embedded_fails_the_run(tmp_path):
    server, _ = backend(tokenize=False)                           # refuses, and offers no /tokenize
    try:
        long_body = " ".join(f"w{i}" for i in range(40))
        r = run(vault_with(tmp_path, {"long": long_body, "short": "a few words only"}), server.server_address[1])
    finally:
        server.shutdown()
    assert r.returncode == 5, (r.returncode, r.stderr)
    assert "embed_error=1" in r.stdout                            # the report still says which pages are missing
    assert "embedded: 1" in r.stdout


@pytest.mark.parametrize("answer", [(503, "Loading model"), (429, "Rate limit exceeded"),
                                    (503, "Maximum concurrent requests exceeded")])
def test_an_error_that_is_not_about_length_gets_no_cut(tmp_path, answer):
    server, seen = backend(tokenize=True, busy=answer)            # that answer for the long page
    try:
        long_body = " ".join(f"w{i}" for i in range(40))
        r = run(vault_with(tmp_path, {"long": long_body, "short": "a few words only"}), server.server_address[1])
    finally:
        server.shutdown()
    assert r.returncode == 5, (r.returncode, r.stderr)
    assert not [i for i in seen if isinstance(i, list)]           # nothing was sent cut


def test_another_token_limit_embeds_again(tmp_path):
    server, seen = backend(tokenize=True)
    try:
        vault = vault_with(tmp_path, {"long": " ".join(f"w{i}" for i in range(40))})
        port = server.server_address[1]
        first = run(vault, port)
        second = run(vault, port, limit=8)                        # the cached vector was cut at 16
    finally:
        server.shutdown()
    assert first.returncode == 0 and second.returncode == 0, (first.stderr, second.stderr)
    assert [len(i) for i in seen if isinstance(i, list)] == [CONTEXT, 8]
