#!/usr/bin/env python3
"""recall.py — per-prompt vault recall for a Claude Code UserPromptSubmit hook.

Experiment started 2026-09-26 (rationale and calibration: the vault's CLAUDE.md §Per-prompt recall).
On every user prompt the hook runs the normal local retrieval (retrieve.py:
BM25 + on-demand llama-embedding rerank, ~1 s, nothing resident) and injects a
SHORT pointer — page, section, one matching line — only when a chunk clears an
absolute similarity threshold. Below it, nothing is injected (0 tokens). When a
page's status is one of contextual-prefix.py's STALE_STATUSES, its line also
says that status and links the replacements that script reads in its
`replaced_by`. The
fused rerank score is a per-query z-score and cannot say "nothing here is
relevant", so the decision uses the raw qwen3 cosine exposed by
`retrieve.py --scores`.

Modes:
  recall.py --hook                 read the hook JSON on stdin, print the
                                   UserPromptSubmit envelope (or nothing)
  recall.py "<prompt>"             debug: show the decision
  recall.py --eval GOLD.json [--cache /tmp/recall-eval-cache.json]
                                   sweep thresholds on a labelled prompt set,
                                   after the ranking ceiling; the cache holds the
                                   retrieval, for the runs that change only how it
                                   is scored, and is dropped when the index, the
                                   cached vectors, the retrieval scripts or their
                                   switches changed

The hook never blocks a prompt: a page that cannot be read keeps its line
without a status, a failed retrieval means no injection, exit 0.
The log (.git/wiki-recall.log, untracked) stores a hash and the length of
the prompt, never its text.
"""
import argparse
import functools
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

# Data and code are separate repos since 2026-10-06: this file belongs to vault-engine,
# the vault it works on is WIKI_VAULT (default ~/projects/knowledge-vault).
VAULT_ROOT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
RETRIEVE = Path(__file__).resolve().parent / "retrieve.py"
CONTEXTUAL_PREFIX = Path(__file__).resolve().parent / "contextual-prefix.py"
LOG_PATH = VAULT_ROOT / ".git" / "wiki-recall.log"

QWEN = "text-embedding-qwen3-embedding-0.6b"
NOMIC = "text-embedding-nomic-embed-text-v1.5@f16"
# Calibrated on eval/recall-gold.json (73 real prompts: 42 needing a vault
# page, 19 not, 12 trivial). 0.46 from 2026-09-26 to 2026-11-10; 0.44 since,
# the user's decision: on that day's index the right page is injected for 36
# of 42 (35 at 0.46) with the same 3 wrong pages and the same 6 unwanted
# pointers on irrelevant prompts. Numbers and the sweep: vault
# CLAUDE.md §Per-prompt recall. Override for experiments only.
THRESHOLD = float(os.environ.get("WIKI_RECALL_THRESHOLD", "0.44"))
FEATURE = os.environ.get("WIKI_RECALL_FEATURE", "qwen")   # qwen | nomic | mean
MAX_POINTERS = 2
MAX_QUERY_CHARS = 600
EXCERPT_CHARS = 220
RETRIEVE_ARGS = ["--top", "5", "--chunks", "--compact", "--scores"]
RETRIEVE_TIMEOUT_SEC = 8   # the hook itself is capped at 10 s in settings.json

TRIVIAL_RE = re.compile(
    r"^\s*(ok(ay)?|s[iì]|yes|no|va bene|vai|procedi|continua|retry|riprova|"
    r"fai tu|concludi|perfetto|grazie|thanks|go|fatto|chiudiamo)\b[\s.!,]*$",
    re.IGNORECASE)
HARNESS_RE = re.compile(r"<(command-name|local-command-[a-z]+|system-reminder|task-notification)>")
# Some users type a hyphen for the Italian elision apostrophe ("l-indice",
# "dell-archivio"); BM25 keeps hyphenated tokens whole, so "l-indice" never
# matched "indice". Split those, for the retrieval query only.
ELISION_RE = re.compile(
    r"\b(l|un|dell|all|nell|dall|sull|quell|quest|c|d|s|m|t|v|n|po|qual|com|dov|anch)-(?=\w)",
    re.IGNORECASE)
WORD_RE = re.compile(r"[\wÀ-ÿ][\wÀ-ÿ'\-]{3,}", re.UNICODE)
HEADING_RE = re.compile(r"#{1,6} ")
FENCE_RE = re.compile(r"\s*(`{3,}(?=[^`]*$)|~{3,})(.*)$")     # the marks, then the language (none on a closing fence)


def is_trivial(prompt):
    p = prompt.strip()
    if not p or p.startswith("/") or HARNESS_RE.search(p):
        return True
    if TRIVIAL_RE.match(p):
        return True
    return len(p) < 12 or len(p.split()) < 3


def query_for(prompt):
    return ELISION_RE.sub(r"\1 ", prompt.strip())[:MAX_QUERY_CHARS]


def retrieve(query):
    # The query goes over stdin, not argv: argv is visible to every process
    # (ps) and to endpoint-security agents that log command lines, and this
    # is raw user prompt text.
    # The rerank step inside retrieve.py spawns llama-embedding, which outlives
    # retrieve.py when only retrieve.py is killed, holding the model with nobody
    # left to enforce its time limit. A new session makes retrieve.py the group
    # leader, so the whole tree can be killed however the wait ends.
    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, str(RETRIEVE), "-", *RETRIEVE_ARGS],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, cwd=str(VAULT_ROOT))
        out, _ = proc.communicate(input=query.encode("utf-8"), timeout=RETRIEVE_TIMEOUT_SEC)
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:       # nothing left in the group (macOS: or only zombies)
                pass
            proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"retrieve.py exit {proc.returncode}")
    return json.loads(out)


def feature(cand, which=None):
    cos = cand.get("cosine") or {}
    which = which or FEATURE
    if which == "nomic":
        return cos.get(NOMIC)
    if which == "mean":
        vals = [v for v in (cos.get(QWEN), cos.get(NOMIC)) if v is not None]
        return sum(vals) / len(vals) if vals else None
    return cos.get(QWEN)


def excerpt(text, prompt):
    """The line of the chunk sharing most words with the prompt, trimmed, and its index."""
    words = {w.lower() for w in WORD_RE.findall(prompt)}
    best, best_n, at = "", -1, 0
    for i, line in enumerate(text.splitlines()):
        line = line.strip().lstrip("#>-*| ").strip()
        if len(line) < 25:
            continue
        n = len(words & {w.lower() for w in WORD_RE.findall(line)})
        if n > best_n:
            best, best_n, at = line, n, i
    best = re.sub(r"\s+", " ", best.replace("**", "").replace("`", ""))
    return best[:EXCERPT_CHARS].rstrip() + ("…" if len(best) > EXCERPT_CHARS else ""), at


def section(text, at):
    """The nearest heading at or above line `at` of the chunk, "" when there is none.

    Chunks are cut by size: one often starts mid-section, with the heading of the
    next section further down, and the part above it carries no heading here.
    A `# comment` in a code block is not a heading. A block ends at a bare fence
    of its own mark, at least as long as the one that opened it; any other fence
    in it is text. A chunk may also start inside a block, so it is read from
    outside and from inside a block that each of its bare fences could close. A
    fence with a language opens a block: a reading that makes it text of a block
    no language opened is a clash, unless it has the other mark and the block is
    seen to close. Of the readings with the fewest clashes, one with no block cut
    by the chunk's edges is taken; without one a heading counts only when all of
    them give it.
    """
    lines = text.splitlines()
    fences = {i: (m[1][0], len(m[1]), bool(m[2].strip())) for i, m in enumerate(map(FENCE_RE.match, lines)) if m}
    readings = {}
    for start in {None} | {(mark, size, False) for mark, size, language in fences.values() if not language}:
        block, clashes, inner, head = start, 0, 0, ""      # block: its fence; inner: the other mark's, with a language
        for i, line in enumerate(lines):
            if i in fences:
                mark, size, language = fences[i]
                if block is None:
                    block, inner = fences[i], 0
                elif mark == block[0] and size >= block[1] and not language:
                    block = None
                elif language and not block[2]:
                    if mark == block[0]:
                        clashes += 1
                    else:
                        inner += 1
            elif block is None and i <= at and HEADING_RE.match(line):
                head = line.lstrip("#").strip()
        if block is not None:
            clashes += inner
        readings.setdefault((clashes, start is not None or block is not None), set()).add(head)
    best = readings[min(readings)]
    return best.pop() if len(best) == 1 else ""


@functools.lru_cache(maxsize=None)
def contextual_prefix():
    """contextual-prefix.py as a module: which statuses are stale, and how a page is read."""
    spec = importlib.util.spec_from_file_location("contextual_prefix", CONTEXTUAL_PREFIX)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def staleness(page):
    """The page's stale status and its replacements, as its file says now; {} for
    a current page or one that cannot be read."""
    cp = contextual_prefix()
    try:
        fm, _ = cp.parse_frontmatter(cp.read_page(VAULT_ROOT / page))
    except OSError:
        return {}
    except SystemExit as gone:         # read_page() exits on a missing page; stop()'s exit goes on
        if gone.code != cp.EXIT_PAGE_MISSING:
            raise
        return {}
    status = (fm.get("status") or "").strip().lower()
    if status not in cp.STALE_STATUSES:
        return {}
    return {"status": status, "replaced_by": fm.get("replaced_by") or []}


def pointer(cand, prompt):
    """What render() prints for one candidate."""
    text = cand.get("text", "")
    line, at = excerpt(text, prompt)
    return {"page": cand["page"], "section": section(text, at), "excerpt": line, **staleness(cand["page"])}


def pick(result, threshold, which=None):
    """Pointers (max MAX_POINTERS, distinct pages) whose feature clears the bar."""
    picks, seen = [], set()
    for c in result.get("candidates", []):
        f = feature(c, which)
        if f is None or f < threshold or c.get("page") in seen:
            continue
        seen.add(c.get("page"))
        picks.append(c)
        if len(picks) >= MAX_POINTERS:
            break
    return picks


def decide(prompt, threshold=THRESHOLD):
    if is_trivial(prompt):
        return {"action": "skip", "reason": "trivial", "pointers": []}
    result = retrieve(query_for(prompt))
    if not result.get("candidates"):
        # No BM25 hit at all (retrieve.py fills only a short pool, not an
        # empty one): nothing to point at, and the embedder is not the cause.
        return {"action": "none", "reason": "no-hits", "pointers": []}
    if "cosine:" not in result.get("strategy", ""):
        # BM25-only has no absolute relevance signal: stay silent.
        return {"action": "skip", "reason": "no-embedder", "pointers": []}
    cands = result.get("candidates", [])
    top = max((feature(c) or 0 for c in cands), default=0)
    picks = pick(result, threshold)
    return {"action": "inject" if picks else "none", "top": round(top, 4),
            "pointers": [{**pointer(c, prompt), "feature": round(feature(c), 4)} for c in picks]}


def render(decision):
    lines = ["Vault recall (automatic, local — may be off-target; ignore it if irrelevant):"]
    for p in decision["pointers"]:
        slug = Path(p["page"]).stem
        sec = f" §{p['section']}" if p["section"] else ""
        stale = ""
        if p.get("status"):
            links = ", ".join(f"[[{name}]]" for name in p["replaced_by"])
            stale = f" [status: {p['status']}" + (f"; replaced by {links}" if links else "") + "]"
        lines.append(f"- [[{slug}]] (`{p['page']}`){sec}{stale}: \"{p['excerpt']}\"")
    lines.append("Open the page, or run retrieve.py, only if you need more.")
    return "\n".join(lines)


def log_event(prompt, decision, ms):
    try:
        if LOG_PATH.is_file() and LOG_PATH.stat().st_size > 262144:
            tail = LOG_PATH.read_text(encoding="utf-8").splitlines()[-500:]
            LOG_PATH.write_text("\n".join(tail) + "\n", encoding="utf-8")
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
               "chars": len(prompt), "action": decision["action"],
               "reason": decision.get("reason"), "top": decision.get("top"),
               "pages": [p["page"] for p in decision.get("pointers", [])],
               "ms": ms}
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def hook():
    if os.environ.get("WIKI_RECALL") == "0":
        return 0
    try:
        data = json.load(sys.stdin)
        prompt = data.get("prompt") or ""
        t0 = time.time()
        try:
            decision = decide(prompt)
        except Exception as e:
            # A failed or timed-out retrieve still gets its log line: without it
            # a dead hook looks idle and the latency median drops the slow runs.
            decision = {"action": "error", "reason": type(e).__name__, "pointers": []}
        log_event(prompt, decision, int((time.time() - t0) * 1000))
        if decision["action"] == "inject":
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": render(decision)}}, ensure_ascii=False))
    except Exception:
        pass  # never block or pollute a prompt
    return 0


def index_sha():
    """Content hash of the BM25 index, computed as eval/run-eval.py does."""
    try:
        docs = json.loads((VAULT_ROOT / ".vault-meta" / "bm25" / "index.json")
                          .read_text(encoding="utf-8")).get("docs", {})
    except (json.JSONDecodeError, OSError):
        return "none"
    key = sorted((cid, d.get("input_hash") or d.get("path"), d.get("dl")) for cid, d in docs.items())
    return hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()[:12]


def vectors_sha():
    """Hash of the embed cache: a chunk with no vector there is invisible to the dense fill."""
    try:
        return hashlib.sha256((VAULT_ROOT / ".vault-meta" / "embed-cache.json").read_bytes()).hexdigest()[:12]
    except OSError:
        return "none"


def made_with():
    """What a cached retrieval depends on besides its query: one that differs in
    any of these answers for another retrieval. The WIKI_RECALL_* switches score
    the results and WIKI_VAULT is where the index is, so neither counts. Which
    embedding models were there is not recorded: evaluate() keeps no answer given
    without any, and its header names the ones that gave the others."""
    code = hashlib.sha256()
    for name in ("retrieve.py", "rerank.py", "bm25-index.py"):
        code.update((RETRIEVE.parent / name).read_bytes())
    return {"index": index_sha(), "vectors": vectors_sha(), "engine": code.hexdigest()[:12], "args": RETRIEVE_ARGS,
            "env": {k: v for k, v in sorted(os.environ.items())
                    if k.startswith("WIKI_") and k != "WIKI_VAULT" and not k.startswith("WIKI_RECALL")}}


def load_eval_cache(path, now):
    """The cached results in `path` when `now` made them, else {}."""
    if not path.is_file():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        sys.exit(f"--cache {path} is not a retrieval cache")       # it would be overwritten
    then = saved.get("made_with") or {}
    changed = [k for k in now if then.get(k) != now[k]]
    if changed:
        print(f"cache {path} discarded: made with another {', '.join(changed)}", file=sys.stderr)
        return {}
    return saved["results"]


def evaluate(gold_path, cache_path=None):
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    now = made_with()
    cache = load_eval_cache(Path(cache_path), now) if cache_path else {}
    rows, cached = [], 0
    for item in gold:
        prompt = item["prompt"]
        if is_trivial(prompt):
            rows.append((item, None))
            continue
        query = query_for(prompt)
        key = hashlib.sha256(query.encode("utf-8")).hexdigest()
        cached += key in cache
        if key not in cache:
            cache[key] = retrieve(query)
        rows.append((item, cache[key]))
    moved = [k for k, v in made_with().items() if v != now[k]]
    if moved:
        print(f"WARN: {', '.join(moved)} changed during the run: the queries did not all see the "
              "same corpus" + (", and the cache is not saved" if cache_path else ""), file=sys.stderr)
        if "vectors" in moved:
            print("  A query embeds the chunks it finds without a vector: run "
                  "rerank.py --embed-all first", file=sys.stderr)
    elif cache_path:
        keep = {k: res for k, res in cache.items() if "noop" not in res.get("strategy", "")}
        Path(cache_path).write_text(json.dumps({"made_with": now, "results": keep}), encoding="utf-8")

    strategies = sorted({res.get("strategy", "unknown") for _, res in rows if res is not None})
    print(f"index={now['index']}   strategy={', '.join(strategies) or 'none'}   "
          f"{cached} of {sum(1 for _, res in rows if res is not None)} retrievals from the cache")
    kinds = {k: sum(1 for i, _ in rows if i["kind"] == k) for k in ("positive", "negative", "trivial")}
    trivial_skipped = sum(1 for i, r in rows if i["kind"] == "trivial" and r is None)
    nontrivial_skipped = [i["id"] for i, r in rows if i["kind"] != "trivial" and r is None]
    print(f"gold: {kinds}; trivial filtered {trivial_skipped}/{kinds['trivial']}; "
          f"non-trivial filtered as trivial: {nontrivial_skipped}")
    # Ranking ceiling (2026-11-12): a positive whose expected page is not among
    # the top MAX_POINTERS distinct pages before any threshold can never be a
    # hit, so the gap between it and a row's recall is the threshold's and the
    # rest of the misses are ranking's.
    ceiling = sum(1 for item, res in rows
                  if item["kind"] == "positive" and res is not None
                  and {c["page"] for c in pick(res, float("-inf"))} & set(item["expected_pages"]))
    print(f"ranking ceiling (expected page among the top {MAX_POINTERS} distinct pages, "
          f"no threshold, feature {FEATURE}): {ceiling}/{kinds['positive']}")
    # Which models the retrieved candidates actually carry a cosine for. A model
    # none of them carries scores None everywhere, and a mean over a single model
    # is that model's rows again: the sweep and the feature warning follow from it.
    carried = {k for _, res in rows if res for c in res.get("candidates", []) for k in (c.get("cosine") or {})}
    needed = {"qwen": {QWEN}, "nomic": {NOMIC}, "mean": {QWEN, NOMIC}}
    short = {QWEN: "qwen", NOMIC: "nomic"}
    want = needed.get(FEATURE, {QWEN})   # feature()'s fallthrough: unknown values score the qwen cosine
    if not carried & want:
        print(f"warning: feature {FEATURE} needs "
              f"{', '.join(sorted(short.get(m, m) for m in want))}, which no candidate carries: "
              f"the hook stays silent whatever the threshold", file=sys.stderr)
    elif FEATURE == "mean" and not needed["mean"] <= carried:
        only = short[next(iter(needed["mean"] & carried))]
        print(f"note: feature mean averages a single model ({only}): its rows are the {only} rows",
              file=sys.stderr)
    sweeps = [w for w in ("qwen", "nomic", "mean")
              if carried & needed[w] and (w != "mean" or needed["mean"] <= carried)]
    if not sweeps:
        print("no candidate carries a cosine to sweep")
        return 0
    print("feature  thr   | pos: hit  wrong  silent | neg+trivial: injected | precision  recall  | avg ctx chars")
    best = None
    for which in sweeps:
        for thr in [round(0.40 + 0.02 * k, 2) for k in range(21)]:
            hit = wrong = silent = neg_inj = n_inj = ctx = 0
            for item, res in rows:
                if res is None:
                    continue
                picks = pick(res, thr, which)
                pages = {c["page"] for c in picks}
                if picks:
                    n_inj += 1
                    ctx += len(render({"pointers": [pointer(c, item["prompt"]) for c in picks]}))
                if item["kind"] == "positive":
                    if not picks:
                        silent += 1
                    elif pages & set(item["expected_pages"]):
                        hit += 1
                    else:
                        wrong += 1
                elif picks:
                    neg_inj += 1
            precision = hit / n_inj if n_inj else 0.0
            recall = hit / kinds["positive"] if kinds["positive"] else 0.0
            avg_ctx = ctx / n_inj if n_inj else 0
            print(f"{which:7}  {thr:.2f}  | {hit:9} {wrong:6} {silent:7} | {neg_inj:13} | "
                  f"{precision:9.2f} {recall:7.2f}  | {avg_ctx:8.0f}")
            score = precision * recall
            if best is None or score > best[0]:
                best = (score, which, thr, precision, recall, neg_inj)
    print(f"best precision*recall: feature={best[1]} threshold={best[2]} "
          f"precision={best[3]:.2f} recall={best[4]:.2f} negatives injected={best[5]}")
    return 0


STOPS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def stop(number, _frame):
    """Leave through retrieve()'s clean-up, which a second signal must not cut short."""
    for sig in STOPS:
        signal.signal(sig, signal.SIG_IGN)
    if number == signal.SIGINT:
        raise KeyboardInterrupt
    sys.exit(128 + number)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--hook", action="store_true")
    ap.add_argument("--eval", metavar="GOLD")
    ap.add_argument("--cache", metavar="FILE", help="retrieval cache for --eval")
    args = ap.parse_args()
    for sig in STOPS:
        if signal.getsignal(sig) != signal.SIG_IGN:      # an ignored one (nohup) stays ignored
            signal.signal(sig, stop)
    if args.hook:
        return hook()
    if args.eval:
        return evaluate(args.eval, args.cache)
    if not args.prompt:
        ap.error("give a prompt, --hook or --eval")
    t0 = time.time()
    d = decide(args.prompt)
    d["ms"] = int((time.time() - t0) * 1000)
    print(json.dumps(d, indent=2, ensure_ascii=False))
    if d["action"] == "inject":
        print("\n" + render(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
