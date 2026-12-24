# Maintenance

`wiki-maintenance` has no timer of its own, and the repo ships no launchd job for
it. It opens the maintenance round (`skills/vault-rounds`), right after the round
has saved its retrieval baseline. A round is something a person asks for, or a
scheduler of theirs starts on a machine that is on at night (the skill's
§Unattended).

It used to run on a Sunday-03:00 timer on an always-on machine. On a laptop that
timer is close to useless — the machine is asleep at 03:00, so the run lands
whenever the lid next opens, which is unpredictable. (It was also the worst
moment for an LLM-heavy job; since 2026-11-12 it uses no model: autofix and lint,
seconds.)

By hand:

    ~/projects/vault-engine/maintenance/wiki-maintenance.sh

It writes to the vault: it commits the autofixes of pages that had no uncommitted
edits, then pushes the current branch, with any earlier commit not yet pushed, once
`wiki-lint.py --check-commit` accepts it.

On macOS, wiki maintenance sends desktop alerts for write errors, an oversized
hot cache, missing local patches and failed runs. Clean runs stay quiet. Page
age (`stale`) and newer backlinks (`hub_lag`) remain in the full report and log
for review. The test suite captures notifications locally on every platform.

The risk this trades into is that nothing runs for months and nobody notices:
nothing prompts a run by itself. A SessionStart staleness tripwire (in the
caller's hooks) closes that loop: it nags inside the Claude session when the last
maintenance round gets old. Since 2026-12-19 that round is one — this lint, the
clean-up of what it and `semantic-scan.py --dump` find, the consolidation of the
pages `consolidation-due.py` names (`skills/vault-rounds`) — and its date is the
stamp `semantic-scan.py --stamp` writes at the end.

A scheduled job is not a verified job: keep the tripwire even if a timer comes
back, because it also catches a job that runs on schedule and *fails*.
