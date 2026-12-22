---
name: vault-rounds
description: "Run the knowledge vault's rounds — maintenance (lint, clean-up, consolidation) and the dream — when the user asks for one: /vault-rounds [maintenance|dream|all], or in words (\"run the vault maintenance\", \"run the learning round\"). Never unprompted, unless a scheduler the user set up names the round in its prompt."
argument-hint: "[maintenance | dream | all]"
---

# /vault-rounds — the vault's rounds, by name

Two rounds. **Maintenance** is convergent: it checks, cleans and consolidates what is there. **The dream** is divergent: it proposes what is not. The user asks for one by name, on whichever machine holds the session, or a scheduler of theirs starts it (§Unattended). Vault: `${WIKI_VAULT:-$HOME/projects/knowledge-vault}`. Engine: `$HOME/projects/vault-engine`. Resolve both to absolute paths on this machine.

Argument: `maintenance`, `dream`, or `all` (both, maintenance first: the dream reads cleaner pages). `learning`, a round of its own until 2026-12-19, now means maintenance. The dream runs only when named, as `dream` or `all`. With no argument, decide what is due after step 3's sync, from the vault's own markers, not from the SessionStart section, which is read before the sync: `.vault-meta/last-learning`, the stamp of maintenance's end (due at 30 days; the name predates the merge), and `.vault-meta/last-dream`, the stamp of the dream's end (30). `.vault-meta/last-maintenance` dates the lint script alone. Run maintenance if it is due, and name the dream if it is. If nothing is due, say so and ask which one.

## Unattended

A run nobody watches is allowed only when the vault has a page that grants it and sets its limits; the scheduler's prompt names that page. Read it first, whole: where it differs from this skill, it wins. Then every step below that waits for the user is decided by you, after a check by a subagent that did not write the proposal, with the reason on record; what cannot be decided from evidence is left undone and reported the way that page says. Without such a page, or in a session a person opened, nothing here changes: the user decides.

## Before any round

1. Read the vault's `CLAUDE.md` §Learning vs dream and the procedures page it points to, whole. The steps, the private values (hosts, repos, URLs) and each round's last run live there, not here.
2. Check the machine is free for it. If the vault records a rule that this machine must not run agents or models while it is used for something else (a game, a stream), check that rule now and stop if it does not hold. No round runs a local generative model; the vault's own night rules hold for any other loud compute.
3. Sync. A fresh session pulled the other clone a few seconds in; an older or resumed one did not: run `git -C <vault> pull --ff-only`. If it refuses, say why and stop.

## maintenance

Asking for it is the user's go for its three parts. The procedures page has the details; in short:

**Check**
1. Save the retrieval baseline for the light check (vault `CLAUDE.md` §Acceptance gate, content passes), before any edit.
2. `bash <engine>/maintenance/wiki-maintenance.sh`: no model, a safe frontmatter autofix, the full lint into `wiki/.lint/report.json`.
3. `semantic-scan.py --dump <scratchpad>/learn.md` (no model): the strongest cross-page passage pairs and the page pairs that link neither way.

**Clean up**
4. Read-only subagents, in parallel, return proposals with the exact text to replace and the evidence: one judges the dump's pairs against the live pages, the others read the report's `hub_lag` pages (about a dozen each) against their `read_first` pages. Ask them for the old fact's other copies, and for open threads and dates that have passed.
5. Re-check every proposal at its source before applying it. Then apply: typed relations on both pages, one commit per page. A fact that replaces another is replaced on every living page that states it. A quiet page with nothing to change gets its `updated:` bumped, which clears it.
6. The report's `stale` pages: close, fix or archive (`index: false`) each.

**Consolidate**
7. The pages `python3 <engine>/maintenance/consolidation-due.py` names, at most three a round, the largest first, after step 5 has corrected their facts. Draft and ledger in the scratchpad; over ~30 KB one read-only verifier compares old (given as a file), new and ledger; apply only if the live page is still the base version.

**Close**
8. `wiki-lint.py`, index refresh, the light check's two comparisons.
9. Once every pair is judged and every verdict applied or declined, and the due pages are consolidated or named as left: `semantic-scan.py --stamp`. A round left half-way stays due. Commit the two markers by name.

Every write happens in this session, where the user sees it. New ideas go to the dream, questions only the user can answer into the final message.

## dream

Invoking `/vault-rounds dream` (or `all`) is the user's explicit go for the multi-agent run.
1. Seeds: `dream.py --dry` (no model) gives the pairs. Read them before passing them on: a pair of archived or near-identical pages yields nothing.
2. Run `Workflow({scriptPath: "<engine>/maintenance/dream-claude.workflow.js", args: {...}})`, with `vault` and `engine` as this machine's absolute paths and the other args as the procedures page gives them.
3. Review gate. Claude first checks every survivor's premises on the live pages. Then the user gets one message: the endorsed ideas, one line each, and the discarded ones with their reasons.
4. Every verdict, Claude's and the user's, is a line in the dream ledger. File only what the user approves, on the page it concerns.
5. Once every idea has its verdict, `date -Iseconds > <vault>/.vault-meta/last-dream`: it dates the round. Commit it and the ledger by name (the ledger is outside the auto-commit's pathspec).

## Close

One line per round: done (what changed, with the commits), nothing to do, or not done (why). Then push (the vault has a standing push grant) with the checked command in `~/.claude/CLAUDE.md` §Wiki write discipline, never a bare `git push`: its `wiki-lint.py --check-commit` stops a commit where two pages carry one address. If other sessions have dirty files, leave the push to the SessionEnd hook.
