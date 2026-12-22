# vault-engine

The code that runs the knowledge vault as long-term memory for coding agents (Claude Code, Codex, pi, or anything that speaks MCP): retrieval, maintenance, ideation, consolidation and evaluation. Split out of `knowledge-vault` on 2026-10-06 (history kept with `git filter-repo`): the vault holds the data, this repo the engine. Conventions for the data itself — page schema, writes, the typed graph, the acceptance-gate figures — stay in the vault's `CLAUDE.md` and `WIKI.md`.

## Contract

- Every script finds its own siblings relative to itself and the vault through **`WIKI_VAULT`** (default `~/projects/knowledge-vault`): `wiki/`, `.vault-meta/` (index, address counter, locks, the lint script's run date `last-maintenance` and the end stamps of the two rounds, `last-learning` for maintenance and `last-dream`), `eval/goldset*.json`, `eval/recall-gold.json`, `maintenance/dream-ledger.jsonl`, `maintenance/consolidation-ledger/`, `wiki/.lint/` and the `.git/wiki-*` markers all live in the vault.
- **A mistyped `WIKI_VAULT` fails before anything is written**: with no `wiki/` there, `allocate-address.sh` and `wiki-maintenance.sh` exit 4, `contextual-prefix.py` 5, `bm25-index.py build` checks its chunks before the lock (exit 4) and `retrieve.py` exits 10, so the path cannot become an empty vault with its own address counter (`maintenance/tests/test_missing_vault.py`). `semantic-scan.py` and `dream.py` stop first on the missing embed cache (exit 2). The scripts that report (`wiki-lint.py`, `fm-validate.py` over the whole vault, `consolidation-due.py`) exit 4 too: a wrong path is not a clean vault. Not covered: `rerank.py` can create `.vault-meta/` under a wrong root, which none of these checks trusts. A new writer checks first.
- Callers: the dotfiles hooks (`wiki-autocommit.sh` refreshes the index, embeds every chunk with no vector yet on every pass, not only after its own refresh, writes the consolidation-due list and runs `wiki-lint.py --check-commit` on the commit it is about to push, `wiki-hot-cache.sh` probes the embedder and shows `wiki-lint.py --brief`, the `UserPromptSubmit` recall hook, `wiki-stop-check.sh` runs `wiki-lint.py --brief --only` and `fm-validate.py` on the pages a session changed, committed or not), the `save` and `vault-rounds` skills (symlinked into `~/.claude/skills/` by chezmoi), `vault-explorer`'s Recall lens, Claude's read protocol in `~/.claude/CLAUDE.md`, and every agent that registered `scripts/vault-mcp.py` (README §MCP server).

## Layout

```
scripts/       retrieval: contextual-prefix (chunks), bm25-index, rerank (local llama-embedding), retrieve, recall hook; catalog (every page with its description, from frontmatter: the read protocol's fallback); address helper; endpoint-guard; vault-mcp (the read path as a stdio MCP server for any agent: search, read, catalog — read-only, no dependency, each call runs retrieve.py or catalog.py as a child; registered by hand per client, README §MCP server)
maintenance/   wiki-maintenance.sh (autofix → lint, no model since 2026-11-12), fm-validate, semantic-scan (its --dump is also where duplicate pages show: tiling-check, the separate check for them, was removed on 2026-12-22), dream + dream-claude.workflow.js, consolidate.workflow.js (the consolidation pass: drafts to scratchpad only, nothing here writes the vault) with consolidate-units.py (writes each old page to a file for its agents, which a page printed through the shell would reach as a preview, and prints the workflow's args), consolidation-due; tests/; README.md (nothing here has a timer of its own)
eval/          run-eval.py (the gate), multi-eval.py (allRequired@k over a multi-page gold set, a probe), neighbors.py (where the answer sits when the right page returns the wrong chunk) — the gold sets they read are vault data
skills/        save (live), vault-rounds (live since 2026-11-28: maintenance — lint, clean-up and consolidation in one round since 2026-12-19 — and the dream by name, on demand, or unattended when a page of the vault grants it, since 2026-12-22); wiki-apply was removed on 2026-11-12 with the proposal pass it applied, wiki-fold on 2026-12-13 (retired since 2026-09-26 with the log)
```

## Public repo (since 2026-10-07)

- **Nothing from the private vault goes in** — no page names, hosts, machines, services, people or quotes in code, comments, tests, commit messages or issues. Machine-specific values come from the environment (`WIKI_VAULT`, `WIKI_LINT_EVO_URL`, `WIKI_DREAM_EVO_URL`, `WIKI_SCAN_URL`) or from the vault itself (`maintenance/dream-context.md`, the dream workflow's `args.repos`). Synthetic data only in tests.
- **This clone is the one in use**: the hooks, the skills, Claude's read protocol and the MCP server each agent registered run `~/projects/vault-engine/...` directly. Change the code here, never in a copy, and never add code back to the vault.
- Commits: `area: short imperative subject`, signed (a ruleset requires it; another blocks force-push and deletion of `main`). Direct pushes to `main`. CI: `ci.yml` (byte-compile + tests), `ci-security.yml` (gitleaks, actionlint, zizmor).

## Working here

- Tests: `bash maintenance/run-tests.sh` (pytest via `uv`).
- Any retrieval change is measured before and after with the gate in the vault's `CLAUDE.md` §Acceptance gate: `python3 eval/run-eval.py --gold <set>` for the five gold sets (English, Italian, knowledge-update English and Italian, history), local hybrid and BM25-only (`WIKI_EMBED_URL=http://127.0.0.1:9`). `run-eval.py` prints the gold hash, the vault HEAD and this repo's HEAD.
- The embed cache is keyed by each chunk's `input_hash`, the hash of its contextualized text, so a change to that text re-embeds by itself; a change it does not carry (the per-model task prefixes) needs an `EMBED_SCHEME` bump in `scripts/rerank.py`.
- Every script that sends vault text over HTTP checks its URL with `scripts/endpoint-guard.py` first: this machine, the LAN or the tailnet pass, a public address only with `WIKI_ALLOW_PUBLIC_ENDPOINTS=1` (or `--allow-remote-backend` on the embedders). A new caller does the same.
- Nothing commits this repo automatically (the vault's SessionEnd hook commits only the vault's `wiki/` and `.vault-meta/`): commit your own work with its rationale, and push.
