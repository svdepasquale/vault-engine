#!/usr/bin/env python3
"""tiling-check.py — DragonScale Mechanism 3: semantic tiling lint.

Computes per-page embeddings via the embedding backend's OpenAI-compatible
API (WIKI_EMBED_URL, llama-server on this machine by default) and reports
candidate duplicate page pairs. Read-only; never modifies wiki pages.

Security model:
- WIKI_EMBED_URL goes through scripts/endpoint-guard.py: this machine, the
  LAN or the tailnet pass; a public address needs --allow-remote-backend
  (vault bodies are POSTed as embedding input; a hostile env var would
  otherwise exfiltrate content).
- Rejects symlinked page files to prevent escape outside the vault root.

Feature-gated: exits 10 if the backend is unreachable or 11 if it does not
serve the embedding model, so the calling skill can no-op gracefully. Exits 0
on success. Exit 3 on cache corruption. Exit 2 on usage error. Exit 5 when a
page could not be embedded: the report is still written, without that page.

Concurrency:
- Locks `.vault-meta/.tiling.lock` (flock exclusive) around cache I/O.
- Per-PID temp file to avoid shared-tempfile races.

Usage:
  tiling-check.py                      # run; exit 10/11 if backend/model missing
  tiling-check.py --report PATH        # also write report to PATH
  tiling-check.py --rebuild-cache      # ignore cached embeddings
  tiling-check.py --peek               # structured diagnostics; no compute
  tiling-check.py --allow-remote-backend # accept a WIKI_EMBED_URL on a public address
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_EMBED_URL = "http://127.0.0.1:8080"      # llama-server (Ollama on :11434 until 2026-12-14)
DEFAULT_MODEL = "nomic-embed-text-v1.5"          # as the server lists it (Ollama: nomic-embed-text:v1.5)
BACKEND_TIMEOUT_SEC = 3
EMBED_TIMEOUT_SEC = 30
MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MB; embeddings can be ~10 KB each

# Data and code are separate repos since 2026-10-06: this file belongs to vault-engine,
# the vault it works on is WIKI_VAULT (default ~/projects/knowledge-vault).
VAULT_ROOT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
WIKI_DIR = VAULT_ROOT / "wiki"
META_DIR = VAULT_ROOT / ".vault-meta"
CACHE_PATH = META_DIR / "tiling-cache.json"
CACHE_LOCK = META_DIR / ".tiling.lock"
THRESHOLDS_PATH = META_DIR / "tiling-thresholds.json"

EXCLUDE_TYPES = {"meta", "fold"}
EXCLUDE_FILENAMES = {
    "_index.md", "index.md", "log.md", "hot.md", "overview.md",
    "dashboard.md", "Wiki Map.md", "getting-started.md",
}
EXCLUDE_PATH_PREFIXES = ("wiki/folds/", "wiki/meta/", "wiki/.lint/")
MAX_BODY_BYTES = 128 * 1024
SCALE_WARN_PAGES = 500
SCALE_HARD_FAIL_PAGES = 5000

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_CACHE_CORRUPT = 3
EXIT_SCALE_EXCEEDED = 4
EXIT_EMBED_ERRORS = 5
EXIT_NO_BACKEND = 10
EXIT_NO_MODEL = 11

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
TYPE_RE = re.compile(r"^type:\s*(\S+)", re.MULTILINE)


def log(msg: str) -> None:
    print(msg, file=sys.stderr)


_guard_spec = importlib.util.spec_from_file_location(
    "endpoint_guard", Path(__file__).resolve().parent / "endpoint-guard.py")
_guard = importlib.util.module_from_spec(_guard_spec)
_guard_spec.loader.exec_module(_guard)


def _http_get_json(url: str, timeout: float) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("response exceeded size limit")
    return json.loads(raw.decode("utf-8"))


def _http_post_json(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("response exceeded size limit")
    return json.loads(raw.decode("utf-8"))


def detect_backend(url: str) -> bool:
    try:
        _http_get_json(f"{url}/v1/models", BACKEND_TIMEOUT_SEC)
        return True
    except (urllib.error.URLError, OSError, ValueError, TimeoutError, RuntimeError):
        return False


def detect_model(url: str, model: str) -> bool:
    try:
        data = _http_get_json(f"{url}/v1/models", BACKEND_TIMEOUT_SEC)
    except (urllib.error.URLError, OSError, ValueError, TimeoutError, RuntimeError):
        return False
    models = data.get("data")
    if not isinstance(models, list):
        return False
    for entry in models:
        if not isinstance(entry, dict):
            continue
        # LM Studio ids are full names ("text-embedding-...@f16"); Ollama used
        # "<family>:<tag>". Accept an exact id, an Ollama-style tag, or a
        # substring so a quantisation suffix does not read as "model absent".
        name = entry.get("id", "")
        if isinstance(name, str) and (
                name == model or name.startswith(f"{model}:") or model in name):
            return True
    return False


def parse_frontmatter(text: str) -> tuple[dict, str]:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    fm_raw = m.group(1)
    body = text[m.end():]
    fm: dict = {}
    tm = TYPE_RE.search(fm_raw)
    if tm:
        fm["type"] = tm.group(1).strip().strip('"').strip("'")
    return fm, body


def body_hash(body: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(f"model={model}\n".encode("utf-8"))
    # The cut below is part of what a vector means: another limit, another vector.
    h.update(f"max_tokens={MAX_INPUT_TOKENS}\n".encode("utf-8"))
    h.update(body.encode("utf-8"))
    return h.hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"dim mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _lock_cache():
    META_DIR.mkdir(exist_ok=True)
    fd = os.open(str(CACHE_LOCK), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        os.close(fd)
        raise
    return fd


def _unlock_cache(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def load_cache(current_model: str) -> dict:
    if not CACHE_PATH.exists():
        return {"version": 1, "model": current_model, "embeddings": {}}
    try:
        with CACHE_PATH.open() as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        log(f"ERR: cache read failed: {exc}")
        sys.exit(EXIT_CACHE_CORRUPT)
    if data.get("version") != 1:
        log(f"ERR: unknown cache version: {data.get('version')}")
        sys.exit(EXIT_CACHE_CORRUPT)
    cached_model = data.get("model", "")
    if cached_model != current_model:
        log(f"INFO: cached model '{cached_model}' differs from current '{current_model}'; invalidating cache")
        return {"version": 1, "model": current_model, "embeddings": {}}
    if not isinstance(data.get("embeddings"), dict):
        log("ERR: cache.embeddings is not a dict")
        sys.exit(EXIT_CACHE_CORRUPT)
    return data


def save_cache(cache: dict) -> None:
    META_DIR.mkdir(exist_ok=True)
    tmp = CACHE_PATH.with_name(f"{CACHE_PATH.name}.tmp.{os.getpid()}")  # ignored as *.tmp.*
    try:
        with tmp.open("w") as f:
            json.dump(cache, f, indent=2)
        tmp.replace(CACHE_PATH)
    finally:
        tmp.unlink(missing_ok=True)


def load_thresholds() -> dict:
    if not THRESHOLDS_PATH.exists():
        return {
            "version": 1, "model": DEFAULT_MODEL,
            "bands": {"error": 0.90, "review": 0.80},
            "calibrated": False, "calibration_pairs_labeled": 0,
        }
    with THRESHOLDS_PATH.open() as f:
        return json.load(f)


def included(path: Path, fm: dict) -> tuple[bool, str]:
    rel = path.relative_to(VAULT_ROOT).as_posix()
    if path.is_symlink():
        return False, "symlink"
    resolved = path.resolve()
    try:
        resolved.relative_to(VAULT_ROOT.resolve())
    except ValueError:
        return False, "escapes vault"
    if path.name in EXCLUDE_FILENAMES:
        return False, "excluded filename"
    for prefix in EXCLUDE_PATH_PREFIXES:
        if rel.startswith(prefix):
            return False, f"under {prefix}"
    if fm.get("type") in EXCLUDE_TYPES:
        return False, f"type={fm['type']}"
    return True, "included"


CHUNK_CHARS = 5500
# The embedder's context, in tokens (nomic-embed-text v1.5: 2048). A chunk is cut
# by paragraphs, so one long paragraph (a table, a log) can run past it.
MAX_INPUT_TOKENS = int(os.environ.get("WIKI_TILING_MAX_TOKENS") or 2048)
# How a backend words a refusal for length (llama-server: "input (N tokens) is too
# large to process", "exceeds the available context size"). Any other HTTP error
# — a busy server, a failed load — is not answered with a cut.
# Wordings that name the input's size or the context. A bare "exceed" is not one:
# "Rate limit exceeded" (429) and "Maximum concurrent requests exceeded" (503) are
# about load, and a cut made for them would cache a truncated vector.
LENGTH_REFUSALS = ("too large", "too long", "context size", "context length")


def _refused_for_length(exc: urllib.error.HTTPError) -> bool:
    try:
        body = exc.read(4096).decode("utf-8", "replace").lower()
    except (OSError, ValueError):
        return False
    return any(words in body for words in LENGTH_REFUSALS)


def _tokenize(text: str, model: str, url: str) -> list[int]:
    data = _http_post_json(
        f"{url}/tokenize",
        {"model": model, "content": text, "add_special": True},
        EMBED_TIMEOUT_SEC,
    )
    tokens = data.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
        raise RuntimeError(f"backend returned no tokens: {str(data)[:200]}")
    return tokens


def _cut_to_context(text: str, model: str, url: str) -> list[int] | None:
    """The input cut to the embedder's context, as tokens; None when it fits.

    Ollama cut an over-long input itself: the first N-1 tokens and the closing
    token. llama-server refuses it instead (HTTP 500, "too large to process"),
    so the same cut is made here; the two then return the same vector (cosine
    1.000000 on a 17,372-token chunk, 2026-12-14).
    """
    tokens = _tokenize(text, model, url)
    if len(tokens) <= MAX_INPUT_TOKENS:
        return None
    closing = _tokenize("", model, url)[-1:]      # what the tokenizer appends to every input
    if closing and tokens[-1:] == closing:
        return tokens[:MAX_INPUT_TOKENS - 1] + closing
    return tokens[:MAX_INPUT_TOKENS]


def _embed_one(text: str, model: str, url: str) -> list[float]:
    try:
        data = _http_post_json(
            f"{url}/v1/embeddings",
            {"model": model, "input": text},
            EMBED_TIMEOUT_SEC,
        )
    except urllib.error.HTTPError as refused:
        if not _refused_for_length(refused):
            raise
        try:
            cut = _cut_to_context(text, model, url)
        except (urllib.error.URLError, OSError, ValueError, RuntimeError):
            cut = None                              # no /tokenize there: the refusal stands
        if cut is None:
            raise refused
        data = _http_post_json(
            f"{url}/v1/embeddings",
            {"model": model, "input": cut},
            EMBED_TIMEOUT_SEC,
        )
    items = data.get("data")
    emb = items[0].get("embedding") if isinstance(items, list) and items else None
    if not isinstance(emb, list) or not emb:
        raise RuntimeError(f"backend returned no embedding: {str(data)[:200]}")
    for v in emb:
        if not isinstance(v, (int, float)):
            raise RuntimeError("embedding contains non-numeric values")
    return emb


def embed(text: str, model: str, url: str) -> list[float]:
    if len(text) <= CHUNK_CHARS:
        return _embed_one(text, model, url)
    chunks: list[str] = []
    paras = text.split("\n\n")
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 > CHUNK_CHARS and buf:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        chunks.append(buf)
    if not chunks:
        chunks = [text[:CHUNK_CHARS]]
    embs = [_embed_one(c, model, url) for c in chunks]
    dim = len(embs[0])
    pooled = [sum(e[i] for e in embs) / len(embs) for i in range(dim)]
    norm = sum(v * v for v in pooled) ** 0.5
    if norm > 0:
        pooled = [v / norm for v in pooled]
    return pooled


def run_check(
    rebuild: bool,
    report_path: Path | None,
    embed_url: str,
    model: str,
) -> int:
    if not detect_backend(embed_url):
        log(f"embedding backend not reachable at {embed_url}; skipping tiling check")
        return EXIT_NO_BACKEND
    if not detect_model(embed_url, model):
        log(f"model '{model}' not served by {embed_url}; add it there (llama-server: a file in its models folder or a preset section)")
        return EXIT_NO_MODEL

    thresholds = load_thresholds()

    lock_fd = _lock_cache()
    try:
        cache = (load_cache(model) if not rebuild
                 else {"version": 1, "model": model, "embeddings": {}})

        pages: list[tuple[str, list[float]]] = []
        scanned = 0
        computed = 0
        cached_hits = 0
        skipped_counts: dict[str, int] = {}
        live_paths: set[str] = set()

        candidates = sorted(WIKI_DIR.rglob("*.md"))
        scale_n = len(candidates)
        if scale_n > SCALE_HARD_FAIL_PAGES:
            log(f"ERR: {scale_n} pages exceed hard-fail limit {SCALE_HARD_FAIL_PAGES}")
            return EXIT_SCALE_EXCEEDED
        if scale_n > SCALE_WARN_PAGES:
            log(f"WARN: {scale_n} pages; cold-cache embed will issue ~{scale_n} POSTs to the embedding backend")

        for md in candidates:
            scanned += 1
            # Symlink and vault-root guards must run BEFORE read_text so a
            # hostile symlink cannot cause off-vault content to be read and
            # POSTed to the embedding endpoint.
            if md.is_symlink():
                skipped_counts["symlink"] = skipped_counts.get("symlink", 0) + 1
                continue
            try:
                resolved = md.resolve(strict=True)
                resolved.relative_to(VAULT_ROOT.resolve())
            except (OSError, ValueError):
                skipped_counts["escapes vault"] = skipped_counts.get("escapes vault", 0) + 1
                continue
            try:
                text = md.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                skipped_counts["read_error"] = skipped_counts.get("read_error", 0) + 1
                continue
            if len(text.encode("utf-8")) > MAX_BODY_BYTES:
                skipped_counts["too_large"] = skipped_counts.get("too_large", 0) + 1
                continue
            fm, body = parse_frontmatter(text)
            ok, reason = included(md, fm)
            if not ok:
                skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
                continue
            rel = md.relative_to(VAULT_ROOT).as_posix()
            live_paths.add(rel)
            h = body_hash(body, model)
            entry = cache["embeddings"].get(rel)
            if entry and entry.get("hash") == h:
                pages.append((rel, entry["embedding"]))
                cached_hits += 1
                continue
            try:
                emb = embed(body, model, embed_url)
            except Exception as exc:
                log(f"ERR embedding {rel}: {exc}")
                skipped_counts["embed_error"] = skipped_counts.get("embed_error", 0) + 1
                continue
            cache["embeddings"][rel] = {
                "hash": h,
                "embedding": emb,
                "computed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            pages.append((rel, emb))
            computed += 1

        # Orphan GC: drop cache entries for paths that no longer exist.
        orphans = [k for k in cache["embeddings"] if k not in live_paths]
        for k in orphans:
            del cache["embeddings"][k]

        save_cache(cache)
    finally:
        _unlock_cache(lock_fd)

    review = thresholds["bands"]["review"]
    error_ = thresholds["bands"]["error"]
    pairs: list[tuple[float, str, str]] = []
    for i in range(len(pages)):
        for j in range(i + 1, len(pages)):
            a_path, a_emb = pages[i]
            b_path, b_emb = pages[j]
            try:
                sim = cosine(a_emb, b_emb)
            except ValueError as exc:
                log(f"WARN cosine skip ({a_path}, {b_path}): {exc}")
                continue
            if sim >= review:
                pairs.append((sim, a_path, b_path))
    pairs.sort(reverse=True)

    errors = [p for p in pairs if p[0] >= error_]
    reviews = [p for p in pairs if review <= p[0] < error_]

    out_lines: list[str] = []
    out_lines.append("# Semantic Tiling Report")
    out_lines.append("")
    out_lines.append(f"- generated: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
    out_lines.append(f"- model: {model}")
    out_lines.append(f"- embed_url: {embed_url}")
    out_lines.append(f"- thresholds: error>={error_}, review={review}-{error_}")
    out_lines.append(f"- calibrated: {thresholds.get('calibrated', False)}"
                     + (" (using uncalibrated defaults)" if not thresholds.get("calibrated") else ""))
    out_lines.append(f"- pages scanned: {scanned}; embedded: {len(pages)}; skipped: {sum(skipped_counts.values())}")
    if skipped_counts:
        out_lines.append("- skipped reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(skipped_counts.items())))
    out_lines.append(f"- cache hits: {cached_hits}; recomputed: {computed}; orphans pruned: {len(orphans)}")
    out_lines.append("")
    out_lines.append(f"## Errors (similarity >= {error_})")
    out_lines.append("")
    if not errors:
        out_lines.append("- none")
    else:
        for sim, a, b in errors:
            out_lines.append(f"- `{sim:.4f}` {a} -- {b}")
    out_lines.append("")
    out_lines.append(f"## Review ({review} <= similarity < {error_})")
    out_lines.append("")
    if not reviews:
        out_lines.append("- none")
    else:
        for sim, a, b in reviews:
            out_lines.append(f"- `{sim:.4f}` {a} -- {b}")
    report = "\n".join(out_lines) + "\n"

    print(report)
    if report_path is not None:
        # Confine report writes to VAULT_ROOT. A path that resolves outside
        # the vault is refused (prevents `--report /etc/passwd` style
        # accidents or hostile args from writing outside the repo).
        try:
            resolved_report = (
                report_path if report_path.is_absolute() else (Path.cwd() / report_path)
            ).resolve()
            resolved_report.relative_to(VAULT_ROOT.resolve())
        except ValueError:
            log(f"ERR: --report path '{report_path}' escapes vault root {VAULT_ROOT}")
            return EXIT_USAGE
        resolved_report.parent.mkdir(parents=True, exist_ok=True)
        resolved_report.write_text(report, encoding="utf-8")
        log(f"report written: {resolved_report}")

    if skipped_counts.get("embed_error"):
        # A page left out makes every pair with it invisible: say so with the exit
        # code, not only in the report's "skipped" line.
        log(f"ERR: {skipped_counts['embed_error']} page(s) could not be embedded; the report leaves them out")
        return EXIT_EMBED_ERRORS
    return EXIT_OK


def cmd_peek(embed_url: str, model: str) -> int:
    """Structured diagnostics. Prints a JSON object and a plain summary."""
    diag: dict = {}
    script_path = Path(__file__).resolve()
    diag["script_path"] = str(script_path)
    diag["script_executable"] = os.access(script_path, os.X_OK)
    diag["python"] = sys.executable
    diag["vault_root"] = str(VAULT_ROOT)
    diag["embed_url"] = embed_url
    diag["backend_reachable"] = detect_backend(embed_url)
    diag["model_requested"] = model
    diag["model_present"] = detect_model(embed_url, model) if diag["backend_reachable"] else False
    diag["cache_present"] = CACHE_PATH.exists()
    diag["cache_readable"] = False
    diag["cache_entries"] = 0
    diag["cache_model"] = None
    if diag["cache_present"]:
        try:
            with CACHE_PATH.open() as f:
                c = json.load(f)
            diag["cache_readable"] = (c.get("version") == 1
                                      and isinstance(c.get("embeddings"), dict))
            diag["cache_entries"] = len(c.get("embeddings", {}))
            diag["cache_model"] = c.get("model")
        except (OSError, json.JSONDecodeError) as exc:
            diag["cache_readable"] = False
            diag["cache_error"] = str(exc)
    diag["thresholds_present"] = THRESHOLDS_PATH.exists()
    diag["thresholds_readable"] = False
    if diag["thresholds_present"]:
        try:
            with THRESHOLDS_PATH.open() as f:
                t = json.load(f)
            diag["thresholds_readable"] = True
            diag["thresholds_calibrated"] = bool(t.get("calibrated", False))
            diag["thresholds_bands"] = t.get("bands", {})
        except (OSError, json.JSONDecodeError):
            diag["thresholds_readable"] = False
    print(json.dumps(diag, indent=2))
    if not diag["backend_reachable"]:
        return EXIT_NO_BACKEND
    if not diag["model_present"]:
        return EXIT_NO_MODEL
    if diag["cache_present"] and not diag["cache_readable"]:
        return EXIT_CACHE_CORRUPT
    return EXIT_OK


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--peek", action="store_true")
    p.add_argument("--allow-remote-backend", "--allow-remote-ollama",
                   dest="allow_remote_backend", action="store_true",
                   help="allow a WIKI_EMBED_URL on a public address; this machine, "
                        "the LAN and the tailnet pass without it "
                        "(--allow-remote-ollama is a deprecated alias)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args(argv)

    env_url = os.environ.get("WIKI_EMBED_URL")
    embed_url = env_url or DEFAULT_EMBED_URL
    why = _guard.check(embed_url, allow_public=args.allow_remote_backend) if env_url else None
    if why:
        log(f"ERR: WIKI_EMBED_URL={embed_url!r}: {why}. "
            f"Pass --allow-remote-backend to override.")
        return EXIT_USAGE

    if args.peek:
        return cmd_peek(embed_url, args.model)
    return run_check(
        rebuild=args.rebuild_cache,
        report_path=args.report,
        embed_url=embed_url,
        model=args.model,
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
