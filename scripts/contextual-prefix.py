#!/usr/bin/env python3
"""contextual-prefix.py — chunk wiki pages and generate per-chunk contextual prefixes.

Implements the ingest-side of Anthropic's Sept 2024 Contextual Retrieval pattern
(https://www.anthropic.com/news/contextual-retrieval). For each chunk of a wiki
page, generates a 1-2 sentence prefix situating the chunk in its source. The
prefixed text is what gets BM25-indexed and embedded, materially improving
retrieval accuracy (Anthropic measured 35-49% failure reduction).

The prefix is synthetic, not model-written: page title, the page's first
sentence and, for a stale page, its status. It gives every chunk its page's
frame, not the per-chunk context the figure above measured. It is built on
this machine from the page alone, so no page body ever leaves it.

Chunk schema written to .vault-meta/chunks/<page-address>/chunk-NNN.json:
{
  "schema_version": 1,
  "page_path": "wiki/concepts/Foo.md",
  "page_address": "c-000042",
  "chunk_index": 3,
  "raw_text": "...",
  "contextualized_text": "<prefix> <raw_text>",
  "prefix_source": "synthetic",
  "prefix_scheme": 2,            # PREFIX_SCHEME when written; another value = rewrite
  "char_count": 487,
  "body_hash": "sha256:...",     # of raw_text
  "page_body_hash": "sha256:...", # of the WHOLE source page (for invalidation)
  "created_at": "2026-05-17T..."
}

Pages without an `address:` frontmatter field are still chunked (using a
synthetic address derived from the path slug) so this tool works on v1.6 vaults
without DragonScale Mechanism 2 enabled.

Usage:
  contextual-prefix.py PATH               # process a single page
  contextual-prefix.py --all              # process every wiki/*.md
  contextual-prefix.py PATH --rebuild     # ignore existing chunks
  contextual-prefix.py PATH --peek        # print what would happen; write nothing

Exit codes:
  0 — success
  2 — usage error
  3 — page file missing or unreadable
  4 — chunk dir creation failed
  5 — no vault at WIKI_VAULT (no wiki/ directory there); nothing is written
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# Data and code are separate repos since 2026-10-06: this file belongs to vault-engine,
# the vault it works on is WIKI_VAULT (default ~/projects/knowledge-vault).
VAULT_ROOT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
WIKI_DIR = VAULT_ROOT / "wiki"
META_DIR = VAULT_ROOT / ".vault-meta"
CHUNKS_DIR = META_DIR / "chunks"

CHUNK_TARGET_TOKENS = 500  # rough; we approximate via chars/4
# Both sizes can be set from the environment to replay a chunk-size run on the
# gate. Half the target (1000 / 100) was measured on 2026-11-10 and lost answer
# evidence on both standard sets, at three results and at six (equal tokens).
CHUNK_TARGET_CHARS = int(os.environ.get("WIKI_CHUNK_TARGET_CHARS") or CHUNK_TARGET_TOKENS * 4)
CHUNK_OVERLAP_CHARS = int(os.environ.get("WIKI_CHUNK_OVERLAP_CHARS") or 200)

# Pages excluded from --all indexing (explicit single-path runs bypass this).
# log.md: append-only operation log — mentions every topic, so it BM25-matches
# nearly any query, and its 108KB body is exactly what chunk retrieval exists
# to avoid sending to the model. History retrieval goes through wiki/folds/.
# hot.md: already injected verbatim at every SessionStart/PostCompact; indexing
# it can only ever cite text the model already has in context.
EXCLUDE_PAGES = {"wiki/log.md", "wiki/hot.md"}
# Frontmatter `status:` values that mark a page as no longer current; the
# synthetic prefix names them so retrieved chunks self-label as stale.
STALE_STATUSES = {"archived", "superseded", "deprecated", "closed", "decommissioned", "erased"}

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_PAGE_MISSING = 3
EXIT_CHUNK_DIR = 4
EXIT_NO_VAULT = 5

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
ADDRESS_RE = re.compile(r"^address:\s*(c-\d{6})\s*$", re.MULTILINE)
TITLE_RE = re.compile(r"^title:\s*['\"]?(.+?)['\"]?\s*$", re.MULTILINE)
STATUS_RE = re.compile(r"^status:\s*['\"]?([\w-]+)['\"]?\s*$", re.MULTILINE)
# `index: false` opts a page out of --all indexing (2026-09-04): for archived /
# superseded pages that are not the canonical answer to anything, so they stop
# competing in the BM25 candidate pool. Pages that ARE still the gold answer to a
# question (a decommissioned machine, a replaced tool, a closed process) keep indexing and instead
# self-label through the status-aware prefix below.
INDEX_FLAG_RE = re.compile(r"^index:\s*(false|no|off)\s*$", re.MULTILINE | re.IGNORECASE)
# `replaced_by:` inside the typed `relations:` block (indented) or top-level.
# The indent is of one line: across lines a long run of blank ones took the square of its length.
REPLACED_BY_RE = re.compile(r"^[^\S\n]*replaced_by:\s*(.+?)\s*$", re.MULTILINE)
WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
# `~~struck~~` text is superseded by the vault's own convention. Since
# 2026-10-06 it stays in raw_text (what a retrieved chunk shows, so the reader
# still sees what changed) but leaves contextualized_text, the text BM25 and
# the embedder index — superseded versions leave the index, the history stays
# (borrowed from agentmemory's "recall hygiene"; EMBED_SCHEME v6 in rerank.py).
# Never across a paragraph break, so a stray `~~` cannot swallow a page.
STRUCK_RE = re.compile(r"~~(?=\S)(?:(?!~~|\n\n).)+?~~", re.DOTALL)

# Version of the synthetic prefix's wording and inputs, stored in every chunk
# record. A chunk is rewritten when its record carries another value, so a
# change to the prefix reaches the pages nobody edits — on every clone, at its
# next run. Bump it with any such change. 2 (2026-11-10): the title falls back
# to the page's file name instead of "(untitled)".
PREFIX_SCHEME = 2


def strip_struck(text):
    return STRUCK_RE.sub(" ", text)


def log(msg):
    print(msg, file=sys.stderr)


def sha256(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_page(path):
    if not path.is_file():
        raise SystemExit(EXIT_PAGE_MISSING)
    return path.read_text(encoding="utf-8", errors="replace")


def parse_frontmatter(body):
    m = FRONTMATTER_RE.match(body)
    if not m:
        return {}, body
    fm_text = m.group(1)
    rest = body[m.end():]
    addr_m = ADDRESS_RE.search(fm_text)
    title_m = TITLE_RE.search(fm_text)
    status_m = STATUS_RE.search(fm_text)
    repl_m = REPLACED_BY_RE.search(fm_text)
    replaced_by = WIKILINK_RE.findall(repl_m.group(1)) if repl_m else []
    return {
        "address": addr_m.group(1) if addr_m else None,
        "title": title_m.group(1) if title_m else None,
        "status": status_m.group(1) if status_m else None,
        "replaced_by": replaced_by,
        "indexed": not INDEX_FLAG_RE.search(fm_text),
        "raw": fm_text,
    }, rest


def page_is_indexed(path):
    """True unless the page's frontmatter says `index: false`.

    Reads like read_page (errors="replace"): one page with a stray non-UTF-8
    byte must not abort the whole --all run before any page is processed.
    """
    try:
        fm, _ = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return True
    return fm.get("indexed", True)


def derive_synthetic_address(page_path):
    """Stable per-path address-shaped string when no real address is set.
    Format: syn- plus 6 hex digits of a SHA-1 of the relative path (deterministic).
    Distinct from allocator addresses; used only for chunk filing.
    """
    rel = page_path.relative_to(VAULT_ROOT)
    h = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()
    return "syn-" + h[:6]


def hard_split_paragraph(p, target_chars):
    """Line-boundary fallback split for a single paragraph far above target.
    Pages with long runs of lines and no blank-line separators (e.g. append-only
    logs) otherwise produce one paragraph == one 50KB+ chunk, which defeats
    chunk-level retrieval entirely.
    """
    out, cur, cur_len = [], [], 0
    for ln in p.split("\n"):
        cur.append(ln)
        cur_len += len(ln) + 1
        if cur_len >= target_chars:
            out.append("\n".join(cur))
            cur, cur_len = [], 0
    if cur:
        out.append("\n".join(cur))
    return out


def clean_overlap_tail(text, overlap):
    """Trailing ~`overlap` chars of `text`, snapped forward to a clean boundary.

    A raw `text[-overlap:]` slice starts mid-word roughly half the time, so the
    next chunk opened with fragments like "enario rare." or "ts HTTP 401" —
    measured 2026-07-29 at 186/334 chunks (56%). That hurts twice: the model
    synthesizes from a truncated lead-in, and the embedding is computed over
    text that starts with a non-word.

    Searching for the FIRST boundary inside the window discards the least text
    while still starting cleanly. If the only boundary sits at the very end
    (leaving a uselessly short seed) keep the raw slice instead.
    """
    if overlap <= 0 or not text:
        return ""
    tail = text[-overlap:]
    if len(text) <= overlap:
        return tail
    for sep in ("\n\n", ". ", "\n", " "):
        i = tail.find(sep)
        if i != -1 and len(tail) - (i + len(sep)) >= 20:
            return tail[i + len(sep):]
    return tail


def chunk_body(body, target_chars=CHUNK_TARGET_CHARS, overlap=CHUNK_OVERLAP_CHARS):
    """Split body into overlapping chunks on paragraph boundaries when possible.
    Heuristic: walk the body, accumulate paragraphs until len exceeds target,
    flush, then keep the trailing `overlap` chars as the seed of the next chunk.
    Empty paragraphs collapse to single boundaries. Paragraphs more than twice
    the target get a line-boundary hard split first.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    paragraphs = [q for p in paragraphs
                  for q in (hard_split_paragraph(p, target_chars)
                            if len(p) > target_chars * 2 else [p])]
    chunks = []
    cur = []
    cur_len = 0
    fresh = False   # cur holds text of its own, not only the previous chunk's tail
    for p in paragraphs:
        cur.append(p)
        cur_len += len(p) + 2
        fresh = True
        if cur_len >= target_chars:
            chunk_text = "\n\n".join(cur)
            chunks.append(chunk_text)
            # seed next chunk with the tail, snapped to a readable boundary
            tail = clean_overlap_tail(chunk_text, overlap)
            cur = [tail] if tail else []
            cur_len = len(tail)
            fresh = False
    # A page whose last paragraph closed a chunk leaves only the overlap seed
    # behind: emitting it made a final chunk of ~200 characters that repeated
    # the end of the one before and could take a result slot (2026-11-10).
    if cur and fresh and "".join(cur).strip():
        chunks.append("\n\n".join(cur))
    if not chunks and body.strip():
        # tiny page — single chunk
        chunks = [body.strip()]
    return chunks


def synthetic_prefix(fm, body, chunk_text):
    """The chunk's prefix: page title + first sentence of the page body.
    Free, hermetic, deterministic. Provides modest BM25 lift via title-word
    re-injection into the chunk corpus.
    """
    title = (fm.get("title") or "").strip() or "(untitled)"
    # First sentence of the body (not the chunk — gives the chunk a page-level frame)
    first_sentence = re.split(r"(?<=[.!?])\s+", strip_struck(body).strip(), maxsplit=1)
    first = first_sentence[0][:300] if first_sentence else ""
    prefix = f"This passage is from the wiki page \"{title}\". The page opens: {first}"
    # Status-aware tail (2026-09-04): a stale page that stays indexed because it
    # is still the canonical answer to something (a replaced tool, a retired machine) must say
    # so in every chunk, or a retrieved chunk reads as current fact. Bumping
    # EMBED_SCHEME in rerank.py was part of the same change: the embed cache was
    # keyed on the raw chunk then (on the embedded text since 2026-10-21).
    status = (fm.get("status") or "").strip().lower()
    if status in STALE_STATUSES:
        prefix += f" Page status: {status}."
        repl = fm.get("replaced_by") or []
        if repl:
            prefix += " Replaced by: " + ", ".join(repl) + "."
    return prefix


def process_page(page_path, rebuild=False, peek=False, progress_label="", claimed=None):
    """Chunk one page. `claimed` (address -> page path, kept by an --all run)
    catches two pages that carry the same `address:`: they would share one
    chunk dir, and the page processed last would silently push the other out
    of the index. The second one is filed under its synthetic address instead.
    """
    body = read_page(page_path)
    fm, content = parse_frontmatter(body)
    # `title` is optional in the page schema. Without it every chunk's prefix
    # said "(untitled)"; the file name is what most pages carry as title anyway.
    fm["title"] = fm.get("title") or page_path.stem
    address = fm.get("address") or derive_synthetic_address(page_path)
    rel_path = str(page_path.relative_to(VAULT_ROOT))
    if claimed is not None:
        owner = claimed.get(address)
        if owner is not None and owner != rel_path:
            synthetic = derive_synthetic_address(page_path)
            log(f"ERR: {rel_path} has address {address}, already used by {owner}; "
                f"filing its chunks under {synthetic}. Give one of the two pages a new "
                f"address (scripts/allocate-address.sh).")
            address = synthetic
        claimed[address] = rel_path
    page_body_hash = sha256(body)

    chunk_dir = CHUNKS_DIR / address
    if not peek:
        try:
            chunk_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log(f"ERR: cannot create chunk dir {chunk_dir}: {e}")
            raise SystemExit(EXIT_CHUNK_DIR)

    chunks = chunk_body(content)

    # Prune orphan chunk files left over from a previous, longer version of this
    # page (v1.7.3). chunk_body() may now yield fewer chunks than
    # last run; without this, stale chunk-NNN.json files survive on disk and
    # discover_chunks() (bm25-index.py) globs every chunk-*.json — so deleted
    # page content keeps scoring in BM25 + rerank. keep == 0 (empty body) prunes
    # the whole page. peek never deletes.
    if not peek:
        for stale in chunk_dir.glob("chunk-*.json"):
            try:
                stale_idx = int(stale.stem.split("-", 1)[1])
            except (IndexError, ValueError):
                continue
            if stale_idx >= len(chunks):
                stale.unlink(missing_ok=True)

    progress = (progress_label + " ") if progress_label else ""
    if not chunks:
        # v1.7.2 / closes audit M6: previously this logged "chunks=0" with no
        # explanation and silently produced no index entries. Now: explicit WARN
        # so the user notices empty-body pages (often frontmatter-only stubs).
        log(f"{progress}WARN: {page_path.relative_to(VAULT_ROOT)} has no chunkable body content "
            f"(empty after frontmatter strip). Skipping; no chunks written.")
        return {"address": address, "written": [], "skipped": 0}

    log(f"{progress}-> {page_path.relative_to(VAULT_ROOT)}  address={address}  chunks={len(chunks)}")

    written = []
    skipped = 0
    for idx, raw in enumerate(chunks):
        chunk_path = chunk_dir / f"chunk-{idx:03d}.json"
        body_hash = sha256(raw)

        if chunk_path.exists() and not rebuild:
            try:
                existing = json.loads(chunk_path.read_text(encoding="utf-8"))
                # page_path too: a c- address does not follow the path, so a
                # page moved without an edit lands in the same dir and would
                # keep returning its old, dead path.
                if existing.get("body_hash") == body_hash and \
                   existing.get("page_body_hash") == page_body_hash and \
                   existing.get("prefix_scheme", 1) == PREFIX_SCHEME and \
                   existing.get("page_path") == rel_path:
                    skipped += 1
                    continue
            except (json.JSONDecodeError, OSError):
                pass  # corrupted; overwrite

        if peek:
            log(f"   would write {chunk_path.name} ({len(raw)} chars)")
            continue

        prefix = synthetic_prefix(fm, content, raw)
        indexed = strip_struck(raw)
        contextualized = f"{prefix}\n\n{indexed}" if prefix else indexed

        record = {
            "schema_version": 1,
            "page_path": rel_path,
            "page_address": address,
            "chunk_index": idx,
            "raw_text": raw,
            "contextualized_text": contextualized,
            "prefix": prefix or "",
            "prefix_source": "synthetic",
            "prefix_scheme": PREFIX_SCHEME,
            "char_count": len(raw),
            "body_hash": body_hash,
            "page_body_hash": page_body_hash,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        tmp = chunk_path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, chunk_path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        written.append(chunk_path.name)

    log(f"   wrote={len(written)}  skipped(unchanged)={skipped}")
    return {"address": address, "written": written, "skipped": skipped}


def gc_chunk_dirs(live_addresses, dry_run=False):
    """Delete chunk dirs no longer produced by any live page.

    A page that gains an `address:` frontmatter field after it was first
    chunked changes address (syn-XXXXXX → c-NNNNNN). Nothing used to remove
    the old directory, so its chunks stayed on disk AND in the BM25 index:
    stale duplicate text competing for the same top-K slots as the live page.
    Found 2026-07-29: 22 such chunks across 7 pages (356 indexed vs 334 live).

    Only safe to call after a full --all pass, where `live_addresses` is the
    complete set; a single-page run knows nothing about the other 85 pages.
    """
    if not CHUNKS_DIR.is_dir():
        return []
    stale = sorted(d for d in CHUNKS_DIR.iterdir()
                   if d.is_dir() and d.name not in live_addresses)
    for d in stale:
        n = len(list(d.glob("chunk-*.json")))
        log(f"  GC {'(dry-run) ' if dry_run else ''}{d.name} ({n} chunks)")
        if not dry_run:
            shutil.rmtree(d)
    return stale


def collect_pages(target):
    if target == "--all" or target is None:
        return sorted(p for p in WIKI_DIR.rglob("*.md")
                      # Parts relative to the vault: a vault cloned under a
                      # dot-directory must still yield its pages.
                      if not any(part.startswith(".") for part in p.relative_to(VAULT_ROOT).parts)
                      and str(p.relative_to(VAULT_ROOT)) not in EXCLUDE_PAGES
                      and page_is_indexed(p))
    p = Path(target)
    if not p.is_absolute():
        p = VAULT_ROOT / p
    return [p]


def main():
    parser = argparse.ArgumentParser(description="Chunk + contextualize wiki pages.")
    parser.add_argument("path", nargs="?",
                        help="Page path relative to vault root. Omit (or pass --all) "
                             "to process every wiki page.")
    parser.add_argument("--all", action="store_true",
                        help="Process every wiki page (equivalent to omitting path).")
    parser.add_argument("--no-llm", action="store_true",
                        help="No effect: the synthetic prefix is the only one. "
                             "Accepted so older command lines still run.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Re-process chunks even if body_hash matches.")
    parser.add_argument("--peek", action="store_true",
                        help="Print plan, write nothing.")
    parser.add_argument("--no-gc", action="store_true",
                        help="Skip garbage-collection of chunk dirs whose page no "
                             "longer resolves to that address (--all runs only).")
    args = parser.parse_args()

    # A mistyped WIKI_VAULT must fail, not report an empty vault as done
    # ("pages=0" at exit 0) or file chunks where no vault is.
    if not WIKI_DIR.is_dir():
        log(f"ERR: no vault at {VAULT_ROOT} (no wiki/ directory). Check WIKI_VAULT.")
        return EXIT_NO_VAULT

    if args.all and not args.path:
        args.path = "--all"
    elif not args.path:
        # No path and no --all: default to all (matches the help text)
        args.path = "--all"

    pages = collect_pages(args.path)
    # Explicit single-path invocations must point at a readable file inside the
    # vault. --all only ever yields in-vault files, so this guard is explicit-only.
    # Without it a typo'd path exited 0 silently, and an out-of-vault path raised
    # a raw ValueError from relative_to().
    if args.path != "--all":
        target = pages[0].resolve()
        if not target.is_relative_to(VAULT_ROOT):
            log(f"ERR: {args.path} resolves outside the vault ({VAULT_ROOT}).")
            return EXIT_USAGE
        if not target.is_file():
            log(f"ERR: {args.path} is not a readable file.")
            return EXIT_PAGE_MISSING
        # relative_to() compares against the resolved VAULT_ROOT, so an explicit
        # path keeps going only in its resolved form: one that reaches the vault
        # through a symlink, or that carries a '..'.
        pages = [target]
    # Filter to actual files up front so the progress counter is meaningful.
    files = [p for p in pages if p.is_file()]
    skipped_non_files = len(pages) - len(files)
    if skipped_non_files:
        log(f"({skipped_non_files} non-file paths skipped)")
    total = len(files)
    total_written = 0
    total_skipped = 0
    live_addresses = set()
    claimed = {}
    for i, page in enumerate(files, 1):
        result = process_page(
            page,
            rebuild=args.rebuild,
            peek=args.peek,
            progress_label=f"[{i}/{total}]",
            claimed=claimed,
        )
        total_written += len(result["written"])
        total_skipped += result["skipped"]
        if result.get("address"):
            live_addresses.add(result["address"])

    # GC only on a full pass: live_addresses is only complete for --all.
    gc_count = 0
    if args.path == "--all" and not args.no_gc and live_addresses:
        stale = gc_chunk_dirs(live_addresses, dry_run=args.peek)
        gc_count = len(stale)

    log(f"\nDone. pages={total}  chunks_written={total_written}  "
        f"chunks_unchanged={total_skipped}  gc_dirs={gc_count}")
    if gc_count:
        log("NOTE: chunk dirs were removed — rebuild the BM25 index "
            "(`python3 scripts/bm25-index.py build`) so they leave the index too.")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
