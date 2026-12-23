#!/usr/bin/env bash
# convert.sh TRIAL_DIR [0.6b] [270m] — harrier-oss-v1 0.6b and 270m: official weights to Q8_0
# GGUF, each checked against the original model before it may be used.
#
# No publisher we rely on ships these GGUFs, so they are made here: Microsoft's
# safetensors at a pinned revision, llama.cpp's own converter at a pinned commit.
# The 270m cannot take the converter's default route: its architecture name is
# the one EmbeddingGemma uses, so it comes out as a bidirectional model (lowest
# cosine to the original 0.51) while it is causal. Converted as Gemma3ForCausalLM
# it is faithful (0.9999); fidelity.py is what tells the two apart. Its repository
# has no tokenizer.model either: the one of Gemma 3 has the same 262,144 pieces.
#
# Downloads ~1.8 GB of weights and ~0.3 GB of Python packages into TRIAL_DIR.
set -euo pipefail
trial=${1:?usage: convert.sh TRIAL_DIR [0.6b] [270m]}; shift
sizes=" ${*:-0.6b 270m} "
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$trial"; trial=$(cd "$trial" && pwd)
llama_rev=7b923e60af99239b876f33c192b736623ab573cf
out="$trial/gguf/microsoft/harrier-oss-v1"; mkdir -p "$out"

fetch() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL --retry 3 -sS -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
sha_is() { [ "$(python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1")" = "$2" ] || { echo "sha256 mismatch: $1" >&2; exit 1; }; }

echo "== converter"
if [ ! -d "$trial/llama.cpp" ]; then
  fetch "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$llama_rev" "$trial/llama.tgz"
  mkdir "$trial/llama.cpp.part" && tar xzf "$trial/llama.tgz" -C "$trial/llama.cpp.part" --strip-components=1
  mv "$trial/llama.cpp.part" "$trial/llama.cpp"
fi
py="$trial/venv/bin/python"
[ -x "$py" ] || uv venv -q --python 3.12 "$trial/venv"
(cd "$trial/llama.cpp" && uv pip install -q --python "$py" --index-strategy unsafe-best-match -r requirements/requirements-convert_hf_to_gguf.txt)

get_model() { # size revision weights-sha256 files...
  local size=$1 rev=$2 sha=$3 f; shift 3
  for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json modules.json 1_Pooling/config.json model.safetensors "$@"; do
    fetch "https://huggingface.co/microsoft/harrier-oss-v1-$size/resolve/$rev/$f" "$trial/hf/$size/$f"
  done
  sha_is "$trial/hf/$size/model.safetensors" "$sha"
}
convert() { # size hf-dir fidelity-args...
  local size=$1 dir=$2 gguf="$trial/harrier-$1.gguf"; shift 2
  echo "== $size"
  rm -f "$out/harrier-oss-v1-$size-Q8_0.gguf"
  "$py" "$trial/llama.cpp/convert_hf_to_gguf.py" "$dir" --outtype q8_0 --outfile "$gguf" >"$trial/convert-$size.log" 2>&1 || { tail -5 "$trial/convert-$size.log"; exit 1; }
  "$py" "$here/fidelity.py" "$trial/hf/$size" "$gguf" "$@"
  mv "$gguf" "$out/harrier-oss-v1-$size-Q8_0.gguf"   # only a faithful one gets here
}

if [[ $sizes == *" 0.6b "* ]]; then
  echo "== weights 0.6b"
  get_model 0.6b f9b9dc8d367d443f2479d27aa5d8d2850c0774ee 6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c vocab.json merges.txt added_tokens.json
  convert 0.6b "$trial/hf/0.6b"
fi

if [[ $sizes == *" 270m "* ]]; then
  echo "== weights 270m"
  get_model 270m 31de22b673913c7d658c0f03f792d77c2dcf8ebd 90933b6826b61afd9331e0ebe3c0598b421a32eda5fb301a114fe36f306cb51a
  fetch https://huggingface.co/unsloth/gemma-3-270m/resolve/edcf1fe394ee1168e7c5538afd104cfb1f7947e6/tokenizer.model "$trial/hf/270m/tokenizer.model"
  sha_is "$trial/hf/270m/tokenizer.model" 1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c
  causal="$trial/hf/270m-causal"; rm -rf "$causal"; mkdir "$causal"
  for f in "$trial"/hf/270m/*; do ln -s "$f" "$causal/"; done
  rm "$causal/config.json"
  python3 - "$trial/hf/270m/config.json" "$causal/config.json" <<'PY'
import json, sys
config = json.load(open(sys.argv[1])); config["architectures"] = ["Gemma3ForCausalLM"]
json.dump(config, open(sys.argv[2], "w"))
PY

  convert 270m "$causal" --pooling last
fi
ls -l "$out"
