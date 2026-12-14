#!/usr/bin/env bash
# Wrapper for DragonScale tiling-check.py (on demand; maintenance/README.md).
# Code lives in vault-engine, the data in the vault (WIKI_VAULT, split 2026-10-06).
set -euo pipefail

ENGINE="$(cd "$(dirname "$0")/.." && pwd)"   # <vault-engine>/maintenance/..
export WIKI_VAULT="${WIKI_VAULT:-$HOME/projects/knowledge-vault}"
VAULT="$WIKI_VAULT"
if [ "$(uname)" = Darwin ]; then
  LOG="$HOME/Library/Logs/dragonscale-tiling.log"
else
  LOG="${XDG_STATE_HOME:-$HOME/.local/state}/dragonscale-tiling.log"
fi
SCRIPT="$ENGINE/scripts/tiling-check.py"

mkdir -p "$(dirname "$LOG")"
# The run's own output, for whoever ran this, and still logged.
# tee ignores SIGPIPE: when the reader closes early (`... | head -1`) tee
# would die of it and the script's next echo into the dead pipe would kill
# the run with exit 141 mid-way; ignored, tee stays alive and the log keeps
# every line, even the ones it could not write to the terminal.
exec > >(trap '' PIPE; tee -a "$LOG") 2>&1
echo "=== $(date -Iseconds) start ==="

on_error() {
  local exit_code=$?
  local line=${1:-?}
  echo "ERROR: line $line exit=$exit_code"
  osascript -e "display notification \"DragonScale tiling failed at line $line — see $LOG\" with title \"DragonScale Tiling FAILED\" sound name \"Basso\"" 2>/dev/null || true
  exit "$exit_code"
}
trap 'on_error $LINENO' ERR

if [ ! -x "$SCRIPT" ]; then
  echo "tiling-check.py not present at $SCRIPT (DragonScale not bootstrapped on this machine), skipping"
  exit 0
fi

# ensure the embedding backend is reachable (llama-server; it is not a service here:
# start it first. Ollama on :11434 until 2026-12-14)
EMBED_URL="${WIKI_EMBED_URL:-http://127.0.0.1:8080}"
case "$EMBED_URL" in http*) ;; *) EMBED_URL="http://$EMBED_URL" ;; esac
EMBED_MODEL="${WIKI_TILING_MODEL:-nomic-embed-text-v1.5}"
if ! curl -fsS --max-time 2 "$EMBED_URL/v1/models" >/dev/null 2>&1; then
  echo "embedding backend not reachable at $EMBED_URL, skipping (start llama-server first)"
  exit 10
fi

# the embedding model must be loadable
if ! curl -fsS "$EMBED_URL/v1/models" | jq -e --arg m "$EMBED_MODEL" \
     '.data[] | select(.id == $m)' >/dev/null; then
  echo "model $EMBED_MODEL not present in the backend, skipping"
  echo "  (fix: put its GGUF in the server's models folder or preset)"
  exit 11
fi

# embed smoke test: server up + model listed does not prove the runtime works
# (2026-06-07→07-05: a brew bottle shipped without llama-server — the health
# endpoint stayed green while every embed failed, 4 weeks of silent skips).
# LM Studio added a second hazard (2026-08): naming a model it could not serve
# as an embedder returned 200 with a *substituted* model's vector rather than
# an error. The response's own model field is asserted for any backend.
SMOKE=$(curl -fsS --max-time 60 \
     -X POST "$EMBED_URL/v1/embeddings" \
     -H "Content-Type: application/json" \
     -d "{\"model\":\"$EMBED_MODEL\",\"input\":\"smoke\"}") || SMOKE=""
if ! printf '%s' "$SMOKE" | jq -e '.data[0].embedding | length > 0' >/dev/null 2>&1; then
  echo "ERROR: $EMBED_MODEL listed but the embed call failed — backend runtime broken"
  false  # not in a conditional → fires the ERR trap → notification + exit
fi
if ! printf '%s' "$SMOKE" | jq -e --arg m "$EMBED_MODEL" '.model == $m' >/dev/null 2>&1; then
  echo "ERROR: asked $EMBED_MODEL but the backend answered as $(printf '%s' "$SMOKE" | jq -r .model)"
  echo "  The backend substituted another model for the one asked."
  false
fi

cd "$VAULT"
WIKI_EMBED_URL="$EMBED_URL" python3 "$SCRIPT" --model "$EMBED_MODEL"

echo "=== done ==="
