#!/usr/bin/env bash
# On-demand wiki maintenance (run by hand: a laptop is asleep at any fixed
# hour; maintenance/README.md). Deterministic, no model: step 1's whitelisted
# frontmatter autofix, committed by name; step 2's full lint report in the
# ignored wiki/.lint/report.json and the run date in
# .vault-meta/last-maintenance, left uncommitted. The findings are judged and
# fixed in a session, by Claude; the write errors among them already reach
# every session through the hooks' `wiki-lint.py --brief`. A WIKI_VAULT with
# no wiki/ directory exits 4 before anything is written.
#
# Until 2026-11-12 a model drafted fix proposals from the report (a local
# model through LM Studio, or a remote llama-server), a judge split them into
# auto/defer buckets and a PENDING flag queued them for a skill. That pass was
# removed: none of its proposals was ever applied, and it was the only part of
# the job that needed a model, a backend probe or a network call.
set -euo pipefail

SCRIPTS="$(cd "$(dirname "$0")" && pwd)"   # <vault-engine>/maintenance (vault repo 2026-09-27, vault-engine 2026-10-06)
ENGINE_ROOT="$(cd "$SCRIPTS/.." && pwd)"
export WIKI_VAULT="${WIKI_VAULT:-$HOME/projects/knowledge-vault}"
VAULT_ROOT="$WIKI_VAULT"
VAULT="$VAULT_ROOT/wiki"
LINT_DIR="$VAULT/.lint"
if [ "$(uname)" = Darwin ]; then
  LOG="$HOME/Library/Logs/wiki-maintenance.log"
else
  LOG="${XDG_STATE_HOME:-$HOME/.local/state}/wiki-maintenance.log"
fi

# A mistyped WIKI_VAULT must fail here: the mkdir below would make a wiki/
# there, which the other scripts' checks would then take for a vault. Before
# the log redirect, so the message reaches whoever ran this.
if [ ! -d "$VAULT" ]; then
  echo "ERR: no vault at $VAULT_ROOT (no wiki/ directory). Check WIKI_VAULT." >&2
  exit 4
fi

mkdir -p "$LINT_DIR" "$(dirname "$LOG")"
# The run's output goes to the log and to the terminal: a hand run sees its
# own autofix_count= and findings= lines (and any traceback) without opening
# the log, which off macOS is the only record a silent run leaves.
# tee ignores SIGPIPE: when the reader closes early (`... | head -1`) tee
# would die of it and the script's next echo into the dead pipe would kill
# the run with exit 141 mid-way; ignored, tee stays alive and the log keeps
# every line, even the ones it could not write to the terminal.
exec > >(trap '' PIPE; tee -a "$LOG") 2>&1
echo "=== $(date -Iseconds) start ==="

# Failure notification: any non-zero exit fires a macOS notification. It
# covers a run started where no terminal is watching; a hand run already sees
# the failure on its own terminal. The ERR trap covers failing commands; an
# explicit abort must go through die(), since `exit 1` does not fire ERR. Off
# macOS, osascript is missing and the notifications are skipped.
on_error() {
  local exit_code=$?
  local line=${1:-?}
  echo "ERROR: line $line exit=$exit_code"
  osascript -e "display notification \"Failed at line $line (exit $exit_code) — see $LOG\" with title \"Wiki Maintenance FAILED\" sound name \"Basso\"" 2>/dev/null || true
  exit "$exit_code"
}
trap 'on_error $LINENO' ERR
die() {
  echo "ERROR: $1"
  osascript -e "display notification \"$1 — see $LOG\" with title \"Wiki Maintenance FAILED\" sound name \"Basso\"" 2>/dev/null || true
  exit 1
}

# 0. local-patch sentinel. Vault retrieval scripts are a vendored fork of
#    the claude-obsidian plugin scripts (local patches v1.7.3/v1.7.4/v1.7.5 —
#    recorded in the vault). The plugin is uninstalled
#    since 2026-09-25, but a manual re-vendor would still silently revert them: retrieval keeps working,
#    just at ~12x the token cost. Fail loud here instead of failing silent.
#
#    v1.7.5 additions matter even more than the cost ones, because their
#    regression is INVISIBLE: losing the nomic task prefixes or the chunk GC
#    does not change latency or output shape, it just quietly makes the
#    ranking worse. Nothing would surface that except eval/run-eval.py.
SENTINEL_MISSING=""
grep -q -- '--chunks' "$ENGINE_ROOT/scripts/retrieve.py" 2>/dev/null \
  || SENTINEL_MISSING="retrieve.py(--chunks)"
grep -q 'EXCLUDE_PAGES' "$ENGINE_ROOT/scripts/contextual-prefix.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING contextual-prefix.py(EXCLUDE_PAGES)"
grep -q 'search_document: ' "$ENGINE_ROOT/scripts/rerank.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING rerank.py(nomic-task-prefix)"
grep -q 'EMBED_SCHEME' "$ENGINE_ROOT/scripts/rerank.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING rerank.py(EMBED_SCHEME)"
grep -q 'PREFIX_SCHEMES' "$ENGINE_ROOT/scripts/rerank.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING rerank.py(per-model-prefixes)"
grep -q 'qwen3-embedding' "$ENGINE_ROOT/scripts/rerank.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING rerank.py(fused-reranker)"
grep -q 'gc_chunk_dirs' "$ENGINE_ROOT/scripts/contextual-prefix.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING contextual-prefix.py(chunk-GC)"
grep -q 'clean_overlap_tail' "$ENGINE_ROOT/scripts/contextual-prefix.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING contextual-prefix.py(clean-overlap)"
grep -q 'per_page_cap' "$ENGINE_ROOT/scripts/retrieve.py" 2>/dev/null \
  || SENTINEL_MISSING="$SENTINEL_MISSING retrieve.py(per-page-cap)"
if [ -n "$SENTINEL_MISSING" ]; then
  echo "WARNING: local patches missing: $SENTINEL_MISSING — re-port from the vault's record of the local patches (v1.7.3/4/5)"
  osascript -e "display notification \"Local patches missing: $SENTINEL_MISSING — re-port from the vault's record of the local patches (v1.7.3/4/5)\" with title \"Wiki Maintenance: patch regression\" sound name \"Basso\"" 2>/dev/null || true
fi

# 1. deterministic safe autofix (whitelist: name/type/tags inferred
#    from path + existing frontmatter; never touches description or
#    content). Committed right here, limited to the fixed files that were
#    clean before the run, with their summary in the message: git log is the
#    operation log since 2026-09-26 (log.md is frozen).
#    A page that was already modified, staged, renamed or untracked under
#    wiki/ belongs to a session still writing it, and a commit takes the whole
#    file: its fix stays on disk, uncommitted, for that session's own commit.
#    The snapshot is taken before the autofix writes anything.
AUTOFIX_REPORT=$(mktemp)
DIRTY_RAW=$(mktemp)
trap 'rm -f "$AUTOFIX_REPORT" "$DIRTY_RAW"' EXIT
DIRTY=()
DIRTY_KNOWN=1
if git -C "$VAULT_ROOT" status --porcelain=v1 -z --untracked-files=all -- wiki > "$DIRTY_RAW" 2>/dev/null; then
  # Entries are "XY path", NUL-terminated and unquoted; a rename or copy
  # carries its source path as one more field.
  while IFS= read -r -d '' entry; do
    DIRTY+=("${entry:3}")
    case "${entry:0:2}" in
      R* | C* | ?R | ?C) IFS= read -r -d '' entry && DIRTY+=("$entry") ;;
    esac
  done < "$DIRTY_RAW"
else
  DIRTY_KNOWN=0
fi
is_dirty() {
  local d
  for d in ${DIRTY[@]+"${DIRTY[@]}"}; do
    if [ "$d" = "$1" ]; then return 0; fi
  done
  return 1
}
"$SCRIPTS/wiki-autofix.py" > "$AUTOFIX_REPORT"
AUTOFIX_COUNT=$(jq '.fixed_count' "$AUTOFIX_REPORT")
echo "autofix_count=$AUTOFIX_COUNT"
if [ "$AUTOFIX_COUNT" -gt 0 ]; then
  # Paths are relative to wiki/. The commit names them, so it never takes
  # what another session has staged. Push is left to step 4 or to the
  # caller's session-end hook, which pushes any commit ahead of origin.
  FIXED_PATHS=()
  FIXED_NOTES=()
  LEFT=0
  while IFS= read -r p && IFS= read -r note; do
    if [ "$DIRTY_KNOWN" = 0 ] || is_dirty "wiki/$p"; then
      LEFT=$((LEFT + 1))
    else
      FIXED_PATHS+=("wiki/$p")
      FIXED_NOTES+=("$note")
    fi
  done < <(jq -r '.fixed[] | .path, ((.path | sub("\\.md$"; "")) + " (" + (.fields | join(",")) + ")")' "$AUTOFIX_REPORT")
  if [ "$DIRTY_KNOWN" = 0 ]; then
    echo "git: vault status unreadable, autofix of $LEFT page(s) left uncommitted"
  elif [ "$LEFT" -gt 0 ]; then
    echo "git: autofix of $LEFT dirty page(s) left to the session-end commit"
  fi
  # With no path left, `git commit --` would commit the whole index.
  if [ "${#FIXED_PATHS[@]}" -gt 0 ]; then
    SUMMARY=$(printf '%s; ' "${FIXED_NOTES[@]}")
    SUMMARY=${SUMMARY%; }
    if git -C "$VAULT_ROOT" add -- "${FIXED_PATHS[@]}" \
       && git -C "$VAULT_ROOT" commit -q -m "wiki-autofix: ${#FIXED_PATHS[@]} frontmatter fix(es)" -m "$SUMMARY" -- "${FIXED_PATHS[@]}"; then
      echo "git: autofix committed"
    else
      echo "git: autofix commit failed (non-fatal; the session-end auto-commit will sweep it)"
    fi
  fi
fi
rm -f "$AUTOFIX_REPORT" "$DIRTY_RAW"

# 2. deterministic lint (post-autofix), every finding type. `--brief` in the
#    hooks already shows the write errors (frontmatter, links, relations) to
#    each session; the age and size findings (stale pages, oversize hot.md)
#    appear only in this report.
REPORT="$LINT_DIR/report.json"
"$SCRIPTS/wiki-lint.py" > "$REPORT"
COUNT=$(jq '.findings | length' "$REPORT")
SHA=$(jq -r '.vault_sha' "$REPORT")
BY_TYPE=$(jq -r '[.findings[].type] | group_by(.) | map("\(.[0]) \(length)") | join(", ")' "$REPORT")
echo "findings=$COUNT vault_sha=$SHA${BY_TYPE:+ ($BY_TYPE)}"

# Completion marker for the staleness tripwire in the caller's SessionStart
# hook. It goes right after the lint produced a report, so that a clean run
# writes it too: a well-maintained vault must not be nagged every 21 days.
# The marker is tracked (.vault-meta/, not the ignored .lint/), so a run on
# one clone of the vault dates the round on every clone once it is committed.
# Until 2026-11-11 it was .lint/.last-run, which the tripwire still reads.
mkdir -p "$VAULT_ROOT/.vault-meta"
date -Iseconds > "$VAULT_ROOT/.vault-meta/last-maintenance"

# 3. notify
if [ "$COUNT" -eq 0 ]; then
  echo "clean"
  osascript -e "display notification \"clean (autofix $AUTOFIX_COUNT)\" with title \"Wiki Maintenance\"" 2>/dev/null || true
else
  osascript -e "display notification \"$COUNT finding(s): $BY_TYPE — review wiki/.lint/report.json in a session\" with title \"Wiki Maintenance\"" 2>/dev/null || true
fi

echo "=== done ==="

# 4. push. The run's tracked writes are step 1's autofix pages, the clean
#    ones committed there by name and the already dirty ones left on disk,
#    and step 2's .vault-meta/last-maintenance, left uncommitted like any
#    leftover; everything else lands in the ignored .lint/.
#    Until 2026-10-28 this step also staged `git add -A -- wiki .vault-meta`
#    and committed it, but by then a dirty tree could only hold another live
#    session's edits, possibly half-written, which went out under this run's
#    message. Leftovers are the caller's session-end hook's job.
(
  cd "$VAULT_ROOT"
  if [ "$(git rev-list --count "@{u}..HEAD" 2>/dev/null || echo 0)" -gt 0 ]; then
    if ! branch=$(git symbolic-ref --quiet HEAD) || ! tip=$(git rev-parse --verify "$branch^{commit}") \
       || ! verdict=$("$SCRIPTS/wiki-lint.py" --check-commit "$tip") || [ "$verdict" != "ok $tip" ]; then
      echo "git: address check failed, push skipped"
    elif [ "$(git symbolic-ref --quiet HEAD)" != "$branch" ]; then
      echo "git: branch changed during validation, push skipped"
    elif git push --quiet origin "$tip:$branch"; then
      echo "git: pushed"
    else
      echo "git: push failed (non-fatal)"
    fi
  fi
) || echo "git: step failed (non-fatal)"

# Test harness available at: $SCRIPTS/run-tests.sh (pytest via uv)
