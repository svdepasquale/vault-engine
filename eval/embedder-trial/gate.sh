#!/usr/bin/env bash
# gate.sh TRIAL_DIR [MODEL...] — the acceptance gate for each embedder, side by side.
#
# Works on a clone of the vault with a copy of its index, so the live embed cache,
# index and logs are not touched, and every model is measured on one index hash.
# The first model is the baseline the others are compared with, query by query.
# BM25-only rows are left out: no embedder takes part in them.
set -euo pipefail
trial=${1:?usage: gate.sh TRIAL_DIR [MODEL...]}; shift
trial=$(cd "$trial" && pwd)
engine=$(cd "$(dirname "$0")/../.." && pwd)
live=${WIKI_VAULT:-$HOME/projects/knowledge-vault}
base=text-embedding-qwen3-embedding-0.6b
if [ $# -gt 0 ]; then models=("$@"); else models=("$base" harrier-oss-v1-0.6b harrier-oss-v1-270m); fi
sets=(goldset goldset-it goldset-ku goldset-ku-it goldset-history)

if [ ! -d "$trial/vault" ]; then
  git clone -q --no-hardlinks "$live" "$trial/vault"
  mkdir -p "$trial/vault/.vault-meta"
  for part in chunks bm25 embed-cache.json; do
    [ ! -e "$live/.vault-meta/$part" ] || cp -R "$live/.vault-meta/$part" "$trial/vault/.vault-meta/"
  done
fi
qwen=Qwen/Qwen3-Embedding-0.6B-GGUF
for root in "${WIKI_GGUF_DIR:-}" "$HOME/.local/share/vault-engine/gguf" "$HOME/.lmstudio/models"; do
  if [ -n "$root" ] && [ -d "$root/$qwen" ] && [ ! -e "$trial/gguf/$qwen" ]; then
    mkdir -p "$trial/gguf/Qwen" && ln -s "$root/$qwen" "$trial/gguf/$qwen"
  fi
done
export WIKI_VAULT="$trial/vault" WIKI_GGUF_DIR="$trial/gguf"
unset WIKI_EMBED_URL
out="$trial/out"; mkdir -p "$out"

for model in "${models[@]}"; do
  export WIKI_EMBED_MODEL="$model"
  echo "== $model"
  python3 "$engine/scripts/rerank.py" --embed-all 2>&1 | tail -1
  pids=()
  for set in "${sets[@]}"; do
    args=(--gold "$set.json" --save "$out/$model.$set.json")
    [ "$model" = "${models[0]}" ] || args+=(--compare "$out/${models[0]}.$set.json")
    python3 "$engine/eval/run-eval.py" "${args[@]}" >"$out/$model.$set.txt" 2>&1 & pids+=($!)
  done
  for k in 3 5; do
    python3 "$engine/eval/multi-eval.py" goldset-multi.json $k >"$out/$model.multi$k.txt" 2>&1 & pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || echo "   a run exited non-zero: read $out/$model.*.txt"; done
  # Alone, after the parallel runs: the hook gives a retrieve 8 s, and the next one is a timing.
  python3 "$engine/scripts/recall.py" --eval "$WIKI_VAULT/eval/recall-gold.json" >"$out/$model.recall.txt" 2>&1 || { echo "   recall failed:"; tail -2 "$out/$model.recall.txt"; }
  python3 - "$engine/scripts/retrieve.py" <<'PY'
import statistics, subprocess, sys, time
took = []
for i in range(8):
    start = time.time()
    subprocess.run([sys.executable, sys.argv[1], f"how is backup number {i} restored", "--top", "3", "--chunks", "--compact"],
                   capture_output=True, check=True)
    took.append(time.time() - start)
print(f"   one retrieve: median {statistics.median(took):.2f} s, slowest {max(took):.2f} s")
PY
done
echo "results in $out"
