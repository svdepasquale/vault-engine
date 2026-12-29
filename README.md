# vault-engine

Retrieval, maintenance and evaluation tooling for a plain-markdown knowledge vault that serves as long-term memory for coding agents (Claude Code, Codex, pi, or anything that speaks MCP).

- **Retrieval** — paragraph chunks with a synthetic page prefix, a BM25 index, and a local embedding rerank (Homebrew `llama-embedding` with qwen3-embedding-0.6B, nothing resident; several embedders listed in `WIKI_EMBED_MODEL` are fused by per-query z-scores); chunk-level output sized for an LLM's context.
- **Maintenance** — deterministic lint (links, frontmatter, typed-relation predicates and inverses; a `--brief` form for a session-start hook, which `--only` narrows to the pages a session just changed), a frontmatter check that YAML reads each page the way the line-based readers do, an autofix, a semantic scan for contradictions and duplicates across pages, a consolidation signal for pages that have grown into journals, and an ideation ("dream") pass.
- **Evaluation** — a gold-set harness (page recall, MRR, and knowledge-update scoring: does the *current* fact win over a stale one).

The vault it works on is a separate repository, set with `WIKI_VAULT`. See `CLAUDE.md` for the layout and the contract.

## Use

Clone this repo next to the vault (`~/projects/vault-engine` and `~/projects/knowledge-vault` by default) or point `WIKI_VAULT` at the vault. Typical calls:

```sh
python3 scripts/contextual-prefix.py --all && python3 scripts/bm25-index.py build   # (re)build the index
python3 scripts/retrieve.py "your question" --top 3 --chunks --compact               # hybrid retrieval
python3 eval/run-eval.py --gold goldset.json                                          # gate against the vault's gold set
bash maintenance/run-tests.sh                                                         # tests (pytest via uv)
bash maintenance/wiki-maintenance.sh                                                  # autofix and lint, part of the maintenance round (skills/vault-rounds); commits its fixes and pushes the vault
```

Embeddings run locally through Homebrew `llama-embedding` on GGUF models; without it, retrieval degrades to BM25 order and says so in its output. Any script that sends vault text over HTTP (an embedding server, the semantic scan's and the dream's local models) accepts only hosts on this machine, the LAN or a tailnet; a public address needs `WIKI_ALLOW_PUBLIC_ENDPOINTS=1`.

## MCP server

`scripts/vault-mcp.py` gives the read path to any agent that speaks the Model Context Protocol over stdio, whatever its vendor: `vault_search` (the hybrid retrieval above, same output), `vault_read` (a page under `wiki/`, by lines) and `vault_catalog` (the page list). Read-only, standard library only, nothing resident: each call runs the script the command line runs, so a search costs what `retrieve.py` costs. Nothing registers it; one command per client does:

```sh
claude mcp add --scope user vault -- python3 ~/projects/vault-engine/scripts/vault-mcp.py   # Claude Code
codex mcp add vault -- python3 ~/projects/vault-engine/scripts/vault-mcp.py                 # Codex
pi mcp add vault -- python3 ~/projects/vault-engine/scripts/vault-mcp.py                    # pi
```

A vault outside the default path goes in the server's environment, right after the name (`-e WIKI_VAULT=<path>` for Claude Code, `--env WIKI_VAULT=<path>` for the other two); `<client> mcp remove vault` takes it out again. A registered server adds at most its tool list (1.4 KB of JSON) and a 260-character instruction to a session; a client that loads tool schemas on demand adds less. The three tools are marked read-only (`readOnlyHint`), so a client that asks before calling an unmarked tool, as Codex does, calls them without a prompt. It serves the protocol revisions that open with `initialize` (2024-11-05, 2025-06-18, 2025-11-25); a client that first probes a newer one gets `Method not found` and falls back. A caller that may not write the vault still gets a ranked answer: vectors it had to compute are used and not kept.

## Hooks

One hook command ships here: `scripts/recall.py --hook`, for Claude Code's `UserPromptSubmit` event. On each prompt it runs the retrieval above and adds a short pointer (page, section, one matching line) when a chunk clears a similarity threshold, and nothing otherwise; when the page's status is one that `scripts/contextual-prefix.py` counts as stale (such as `superseded`), its line also says that status and links the replacements that script reads in its `replaced_by`; a page that cannot be read keeps its line without them, and a failed retrieval means no pointer, never a blocked prompt. Register it in the agent's settings with an absolute path, because a session's working directory can be any project, and quoted, because a path the shell splits makes `python3` exit 2, which blocks the prompt:

```json
{ "hooks": { "UserPromptSubmit": [ { "hooks": [
  { "type": "command", "command": "python3 \"$HOME/projects/vault-engine/scripts/recall.py\" --hook", "timeout": 10 }
] } ] } }
```

Everything else a session does with the vault through hooks (the hot cache injected at session start, the check of the pages a session changed when it stops, the commit and index refresh when it ends) is the caller's own scripts. They belong to that user's agent configuration and are not in this repo; `CLAUDE.md` §Contract names the engine commands they call.

## Credits

The retrieval and memory scripts started as a fork of [claude-obsidian](https://github.com/AgriciDaniel/claude-obsidian) (MIT) and have been patched and extended since; see `LICENSE`.
