#!/usr/bin/env python3
"""semantic-scan.py — semantic consistency scan of the vault: candidate pairs for a judge.

The maintenance round runs it with --dump (no model; Claude judges the pairs) and
closes with --stamp. The local judge of stage 2, a pilot of 2026-09-26, left the
round on 2026-12-22 and runs only by hand. Three stages:

1. Candidate pairs (no model): passages from DIFFERENT pages whose cached
   qwen3 vectors are very similar — where duplicates, contradictions and stale
   copies of the same fact live. Archive-like pages (folds, log, hot, indexes,
   dated meta syntheses, lint/tiling reports) are excluded.
2. Judgment: with --dump no model runs and Claude judges the written-out pairs;
   without it (by hand only) a local generative model (llama-server on this machine with
   Muse-Glimmer-1.5-30B by default, or WIKI_SCAN_URL; reasoning off, or at the model's
   least) labels each pair — contradiction / stale / duplicate / none — and must quote
   the lines that prove it. Each passage
   comes with its neighbouring chunks. Missing links are computed without the
   model (similar passages, no link either way).
3. Anti-fabrication filter (no model): a proposal survives only if every quote
   appears in its passage (whitespace- and Markdown-insensitive).

Output: a proposals markdown file for Claude to verify and apply by hand; the
model never edits a page. Nothing is written into wiki/ outside its untracked
.lint/. --stamp (no pairs, no model) writes the vault's tracked
.vault-meta/last-learning once a round's pairs are all judged, their verdicts
applied or declined: the caller's SessionStart hook reminds when that date gets
old (a round may start days late), and tracked, the date reaches
every clone of the vault once it is committed. --dump stamped it until
2026-12-18, so a round abandoned after the dump read as done for 30 days with
no pair judged. The judge's URL passes
scripts/endpoint-guard.py first: this machine, the LAN or the tailnet, never a
public address unless WIKI_ALLOW_PUBLIC_ENDPOINTS=1.
"""
import os
import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

# Data and code are separate repos since 2026-10-06: this file belongs to vault-engine,
# the vault it works on is WIKI_VAULT (default ~/projects/knowledge-vault).
VAULT_ROOT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
CHUNKS = VAULT_ROOT / ".vault-meta" / "chunks"
CACHE = VAULT_ROOT / ".vault-meta" / "embed-cache.json"
LEARNING_STAMP = VAULT_ROOT / ".vault-meta" / "last-learning"   # tracked; read by the caller's SessionStart hook
ENGINE_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(ENGINE_SCRIPTS))
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("rerank", ENGINE_SCRIPTS / "rerank.py")
_rerank = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_rerank)
_spec = _ilu.spec_from_file_location("endpoint_guard", ENGINE_SCRIPTS / "endpoint-guard.py")
_guard = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_guard)
# Same key rerank.py writes for the local backend — derived, not hardcoded, so
# an EMBED_SCHEME or LOCAL_TAG bump cannot silently leave this scan with zero
# vectors (and zero pairs).
QKEY = f"{_rerank.LOCAL_TAG}text-embedding-qwen3-embedding-0.6b:{_rerank.EMBED_SCHEME}:"
SKIP = re.compile(r"^wiki/(folds/|log\.md|hot\.md|index\.md|.*_index\.md|"
                  r"meta/(lint-report|tiling-report|20\d\d-))")
LINK = re.compile(r"\[\[([^\]|#]+)")
# llama-server on this machine by default (start it first: it does not run as
# a service here; Ollama on :11434 until 2026-12-14); WIKI_SCAN_URL points the
# judge at another OpenAI-compatible server instead (e.g. http://<llm-box>:8080;
# pass --model as it lists it), with or without the /v1 most clients expect.
API = ((os.environ.get("WIKI_SCAN_URL") or "http://127.0.0.1:8080").rstrip("/").removesuffix("/v1")
       + "/v1/chat/completions")
LOCAL_MODEL = "Muse-Glimmer-1.5-30B"
# Reasoning cannot be switched off in these: "none" would run them at their highest
# effort (llama-server #35211), so "none" becomes the least they have.
LEAST_EFFORT = {LOCAL_MODEL: "low"}

PROMPT = """You check a technical wiki (a knowledge base curated by Claude) for consistency between two passages from DIFFERENT pages.

Page A: {page_a} (frontmatter updated: {upd_a}){link_a}
<passage_a>
{text_a}
</passage_a>

Page B: {page_b} (frontmatter updated: {upd_b}){link_b}
<passage_b>
{text_b}
</passage_b>

Go through EVERY factual claim in both passages (versions, statuses, paths, hosts, what is installed or enabled, what runs where, "currently"/"now"/"still" statements, dated decisions) and check it against the other passage. A single outdated line is enough. Then report the single most important finding:
- "contradiction": they state incompatible things about the same fact.
- "stale": one passage presents as current something the other passage shows was later changed, removed or superseded (compare the dates in the text and the pages' updated dates).
- "duplicate": the same substantial block of facts is written out in full in both places (a mention or a one-line summary is not a duplicate).
- "none": every claim is consistent.

Return ONLY a JSON object, no prose:
{{"relation": "...", "quote_a": "<text copied from passage A, 20-200 chars, empty for none>", "quote_b": "<text copied from passage B, 20-200 chars, empty for none>", "explanation": "<max 2 sentences>", "action": "<one concrete edit, max 1 sentence, empty for none>"}}
Copy quotes from the passages, keeping their words exactly."""


def norm(s):
    """Whitespace- and Markdown-insensitive form for the verbatim-quote check.
    Pilot 1 (2026-09-27): all 3 rejected quotes were real text with the
    model's Markdown stripped (**bold**, `code`, '> ' callout markers) — 2 of
    them were correct stale findings. Strip those markers on both sides."""
    s = re.sub(r"(?m)^\s*>\s?", "", s)
    s = s.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def load_pairs(limit, min_cos):
    if not CACHE.is_file():                 # fresh clone: the embed cache is untracked
        return []
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    chunks = []
    for p in sorted(CHUNKS.glob("*/*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        d["_id"] = f"{p.parent.name}/{p.stem}"
        d["_path"] = p
        page = d.get("page_path", "")
        if SKIP.match(page):
            continue
        v = cache.get(QKEY + _rerank.input_hash(d))
        if not v:
            continue
        n = math.sqrt(sum(x * x for x in v))
        chunks.append((page, d, [x / n for x in v]))
    pairs = []
    for i in range(len(chunks)):
        pa, da, va = chunks[i]
        for j in range(i + 1, len(chunks)):
            pb, db, vb = chunks[j]
            if pa == pb:
                continue
            s = math.sumprod(va, vb)     # Python 3.12; over every pair, 4 times faster than a sum()
            if s >= min_cos:
                pairs.append((s, pa, da, pb, db))
    pairs.sort(key=lambda t: t[0], reverse=True)
    out, seen = [], set()
    for t in pairs:                     # one pair per page pair: the strongest
        key = tuple(sorted((t[1], t[3])))
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= limit:
            break
    return out


def without_overlap(prev, text, least=20):
    """`text` without the opening block that repeats the end of `prev`.

    The chunker seeds every chunk with the tail of the one before (up to
    WIKI_CHUNK_OVERLAP_CHARS, never under 20 once snapped to a boundary), so
    two consecutive chunks joined as they are show that tail twice in a row.
    A judge reads the repeat as the page saying a thing twice: on 2026-12-05
    five of thirteen proposals on twenty pairs rested on it."""
    for k in range(min(len(prev), len(text)), least - 1, -1):
        if prev.endswith(text[:k]):
            return text[k:].lstrip("\n")
    return text


def with_neighbours(d):
    """The chunk plus its previous and next chunk of the same page, the
    overlap between consecutive chunks shown once. Pilot 1: in 2 of 6 misses
    the contradicting line sat in the neighbouring chunk."""
    p = d["_path"]
    parts, prev = [], ""
    for off in (-1, 0, 1):
        m = re.match(r"chunk-(\d+)", p.stem)
        q = p.parent / f"chunk-{int(m.group(1)) + off:03d}.json" if m else p
        if off and (not m or not q.is_file()):
            continue
        dd = d if off == 0 else json.loads(q.read_text(encoding="utf-8"))
        raw = dd.get("raw_text", "")
        text = without_overlap(prev, raw) if prev else raw
        if text:
            parts.append(text)
        prev = raw or prev
    return "\n\n".join(parts)


def page_meta(page):
    path = VAULT_ROOT / page
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    m = re.search(r"^updated:\s*(\S+)", text, re.M)
    # In a table row the alias pipe is escaped: [[b\|alias]] links b.
    links = {l.strip().rstrip("\\").strip().split("/")[-1] for l in LINK.findall(text)}
    return (m.group(1) if m else "?"), links


def ask(prompt, model, max_tokens, reasoning):
    # reasoning_effort is the switch Ollama and LM Studio honour for qwen3.8:
    # "none" -> no reasoning tokens (LM Studio 2026-09-26; Ollama's /v1
    # 2026-11-29, where the answer's own tokens are all that is generated;
    # the same for qwen4 on Ollama's /v1, 2026-12-05).
    # Both ignore chat_template_kwargs.enable_thinking. With reasoning on, one
    # pair took 494 s on LM Studio and ran out of budget.
    # llama-server takes "none" too (no reasoning tokens with Qwen4's own
    # template, 2026-12-14) and answers HTTP 400 to a level the model's template
    # lacks: Qwen4 has low, high and xhigh, no medium. main() stops at such a
    # refusal of the first pair.
    if reasoning == "none":
        reasoning = LEAST_EFFORT.get(model, reasoning)
    payload = {"model": model, "temperature": 0.1, "max_tokens": max_tokens,
               "stream": False, "messages": [{"role": "user", "content": prompt}]}
    if reasoning:
        payload["reasoning_effort"] = reasoning
        # llama-server honours this one instead (dream.py measured both: 0 reasoning tokens)
        payload["chat_template_kwargs"] = {"enable_thinking": reasoning != "none"}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    ch = data["choices"][0]
    usage = data.get("usage", {})
    return {"content": ch["message"].get("content") or "", "finish": ch.get("finish_reason"),
            "secs": round(time.time() - t0, 1),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}


def parse(content):
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def dump(pairs, top, out):
    """Stage 1 only, for Claude as the judge: the strongest passage pairs (the
    matched chunks; the neighbours are one Read away by chunk id), each page's
    updated date and link flags, then every page pair above the cosine floor
    that links neither way. On its first use (30 pairs) Claude found about ten
    real issues where the local judge found three, among ten proposals."""
    lines, unlinked = [], []
    for k, (s, pa, da, pb, db) in enumerate(pairs, 1):
        upd_a, links_a = page_meta(pa)
        upd_b, links_b = page_meta(pb)
        a2b, b2a = Path(pb).stem in links_a, Path(pa).stem in links_b
        if not (a2b or b2a):
            unlinked.append(f"- {s:.3f}  {pa}  <>  {pb}  [{da['_id']} | {db['_id']}]")
        if k > top:
            continue
        lines += [f"## {k}. cos {s:.3f} — {pa} (updated {upd_a}, links B: {'yes' if a2b else 'no'}) "
                  f"<> {pb} (updated {upd_b}, links A: {'yes' if b2a else 'no'})", "",
                  f"### A `{da['_id']}`", "", da.get("raw_text", "").strip(), "",
                  f"### B `{db['_id']}`", "", db.get("raw_text", "").strip(), ""]
    lines += [f"## Page pairs linking neither way ({len(unlinked)} of {len(pairs)})", ""] + unlinked
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{min(top, len(pairs))} passage pairs, {len(unlinked)} unlinked page pairs -> {out}")
    return 0


def stamp():
    """Date the maintenance round (`date -Iseconds` shape), at its end: every pair
    judged, every verdict applied or declined. A root with no wiki/ is a
    mistyped WIKI_VAULT: refused before anything is written there."""
    if not (VAULT_ROOT / "wiki").is_dir():
        print(f"no wiki/ under {VAULT_ROOT}: check WIKI_VAULT; nothing written", file=sys.stderr)
        return 4
    LEARNING_STAMP.parent.mkdir(exist_ok=True)
    LEARNING_STAMP.write_text(datetime.now().astimezone().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(f"maintenance round dated -> {LEARNING_STAMP}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--min-cos", type=float, default=0.70)
    ap.add_argument("--model", default=LOCAL_MODEL)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--reasoning", default="none",
                    help='reasoning_effort sent to the server ("none", sent as "low" to a model that cannot '
                         'switch it off; "low", ...; "" to omit); a level '
                         "the model's template lacks is refused (HTTP 400) and stops the scan at the first pair")
    ap.add_argument("--dry", action="store_true", help="list candidate pairs and exit")
    ap.add_argument("--dump", metavar="PATH",
                    help="no model: write the top --pairs passage pairs and every page pair above "
                         "--min-cos that links neither way to PATH, for Claude to judge")
    ap.add_argument("--stamp", action="store_true",
                    help="no pairs, no model: date the maintenance round in .vault-meta/last-learning, "
                         "once every dumped pair is judged and its verdict applied or declined")
    ap.add_argument("--out", default=str(VAULT_ROOT / "wiki" / ".lint" / "semantic-proposals.md"))
    ap.add_argument("--json", default=None, help="raw results JSON path")
    args = ap.parse_args()

    if args.stamp:
        if args.dump or args.dry:
            ap.error("--stamp dates a finished round: run it alone, after the judging")
        return stamp()
    pairs = load_pairs(10 ** 6 if args.dump else args.pairs, args.min_cos)
    if not pairs:
        print(f"no candidate pairs: no cached vectors under {QKEY!r}? run "
              "`python3 ~/projects/vault-engine/scripts/rerank.py --embed-all` first", file=sys.stderr)
        return 2
    if args.dump:
        return dump(pairs, args.pairs, Path(args.dump))
    if args.dry:
        for s, pa, _da, pb, _db in pairs:
            print(f"{s:.3f}  {pa}  <>  {pb}")
        return 0
    why = _guard.check(API)
    if why:
        print(f"refusing the judge URL: {why}", file=sys.stderr)
        return 2

    results = []
    for k, (s, pa, da, pb, db) in enumerate(pairs, 1):
        upd_a, links_a = page_meta(pa)
        upd_b, links_b = page_meta(pb)
        slug_a, slug_b = Path(pa).stem, Path(pb).stem
        ta = with_neighbours(da)
        tb = with_neighbours(db)
        linked = slug_b in links_a or slug_a in links_b
        prompt = PROMPT.format(
            page_a=pa, upd_a=upd_a, page_b=pb, upd_b=upd_b, text_a=ta, text_b=tb,
            link_a=f" — links to B: {'yes' if slug_b in links_a else 'no'}",
            link_b=f" — links to A: {'yes' if slug_a in links_b else 'no'}")
        try:
            r = ask(prompt, args.model, args.max_tokens, args.reasoning)
        except urllib.error.HTTPError as e:
            detail = e.read(600).decode("utf-8", "replace").strip() if e.code < 500 else ""
            if (k == 1 and e.code < 500 and e.code not in (408, 413, 429)
                    and "exceed_context_size" not in detail):
                # The request itself is refused — a reasoning level the model's template
                # lacks, a model id or a path the server does not have, a credential it
                # wants — and every pair would fail the same way: stop before an
                # all-UNPARSED report replaces the last one. A pair too long for the
                # context (or a 413) is that pair's own refusal; 408 and 429 pass.
                print(f"the server refused the request (HTTP {e.code}) at {API}: {detail}\nnothing written",
                      file=sys.stderr)
                return 2
            r = {"content": "", "finish": f"error: {e}", "secs": None}
        except urllib.error.URLError as e:
            if k == 1:     # nobody answers there: the same for every pair
                print(f"no judge at {API}: {e.reason}\nstart the server, or point WIKI_SCAN_URL at it; "
                      "nothing written", file=sys.stderr)
                return 2
            r = {"content": "", "finish": f"error: {e}", "secs": None}
        except Exception as e:
            r = {"content": "", "finish": f"error: {e}", "secs": None}
        verdict = parse(r["content"])
        # A relation that is missing, null or not a string is unreadable: label
        # it UNPARSED rather than letting it break the formatting below.
        rel = (verdict or {}).get("relation")
        rel = rel if isinstance(rel, str) else "UNPARSED"
        ok_quotes = None
        if rel in ("contradiction", "stale", "duplicate"):
            qa, qb = verdict.get("quote_a", ""), verdict.get("quote_b", "")
            # Only strings can be checked verbatim; a list or number is not a quote.
            ok_quotes = bool(isinstance(qa, str) and isinstance(qb, str)
                             and qa and qb and norm(qa) in norm(ta) and norm(qb) in norm(tb))
        rec = {"n": k, "cos": round(s, 3), "page_a": pa, "page_b": pb,
               "chunk_a": da["_id"], "chunk_b": db["_id"], "linked": linked,
               "verdict": verdict, "quotes_verbatim": ok_quotes, **{k2: r[k2] for k2 in r if k2 != "content"},
               "raw": r["content"][:2000] if not verdict else None}
        results.append(rec)
        print(f"[{k}/{len(pairs)}] {s:.3f} {rel:13} quotes={ok_quotes} {r.get('secs')}s "
              f"finish={r.get('finish')} {pa} <> {pb}", flush=True)
        if args.json:
            Path(args.json).write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    keep = [r for r in results if r["verdict"] and
            r["verdict"].get("relation") in ("contradiction", "stale", "duplicate") and r["quotes_verbatim"]]
    # Missing links need no model: very similar passages, and neither page
    # links the other (body or frontmatter). Pilot 1: the model talked itself
    # out of an explicit missing link it had been told about.
    links = [r for r in results if not r["linked"]]
    # A judge that dies after the first pair leaves its pairs UNPARSED: counted
    # apart, so such a run does not read as a clean one.
    errors = sum(1 for r in results if str(r.get("finish", "")).startswith("error:"))
    lines = [f"# Semantic scan proposals ({time.strftime('%Y-%m-%d')}, {args.model}, "
             f"{len(keep)} of {len(results)} pairs" + (f", {errors} unanswered: the judge failed" if errors else "")
             + ")", "",
             "Local-model proposals — verify each against both pages before applying. "
             "Quotes were checked verbatim; judgments were not.", ""]
    for r in keep:
        v = r["verdict"]
        lines += [f"## {r['n']}. {v['relation']} — [[{Path(r['page_a']).stem}]] ↔ [[{Path(r['page_b']).stem}]] (cos {r['cos']})", ""]
        if v.get("quote_a"):
            lines.append(f"- A: \"{v['quote_a']}\"")
        if v.get("quote_b"):
            lines.append(f"- B: \"{v['quote_b']}\"")
        lines += [f"- Why: {v.get('explanation', '')}", f"- Action: {v.get('action', '')}", ""]
    if links:
        lines += ["## Missing links (deterministic: similar passages, no link either way)", ""]
        lines += [f"- [[{Path(r['page_a']).stem}]] ↔ [[{Path(r['page_b']).stem}]] (cos {r['cos']})" for r in links]
        lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    secs = [r["secs"] for r in results if r.get("secs")]
    rels = {}
    for r in results:
        rel = (r["verdict"] or {}).get("relation")
        rel = rel if isinstance(rel, str) else "UNPARSED"
        rels[rel] = rels.get(rel, 0) + 1
    print(json.dumps({"pairs": len(results), "errors": errors, "relations": rels, "kept": len(keep),
                      "missing_links": len(links),
                      "fabricated_quotes": sum(1 for r in results if r["quotes_verbatim"] is False),
                      "secs_total": round(sum(secs), 1),
                      "secs_per_pair": round(sum(secs) / len(secs), 1) if secs else None,
                      "out": args.out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
