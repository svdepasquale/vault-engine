#!/usr/bin/env python3
"""fidelity.py — does a converted GGUF give the vectors of the original model?

A conversion can load, run and return plausible vectors that are not the
model's: a causal model read as a bidirectional one, a missing end token under
last-token pooling, a sliding window the original does not have. Nothing fails;
the retrieval just gets worse, and the model takes the blame. So the same texts
go through the original weights (transformers, float32) and through
`llama-embedding` with the arguments rerank.py uses, and every pair of vectors
must agree. The long texts are there for the window and the attention masks,
which short ones do not reach.

  fidelity.py HF_DIR MODEL.gguf [--pooling last] [--min 0.99]

Exit 0 when every cosine is at least --min, 1 otherwise. Needs torch and
transformers (the converter's environment); no remote code is loaded.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile

import torch
from transformers import AutoModel, AutoTokenizer

SEP = "<#fidelity-sep#>"
QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
PARA = ("The backup job starts at boot, waits until the server answers, and copies the encrypted "
        "archive to the second disk. If the copy fails twice it writes a marker that the next "
        "session shows, so a silent failure cannot last. ")
TEXTS = [
    QUERY + "how do I rotate the signing key",
    QUERY + "dove sono salvate le password del server",
    "Keys are rotated every twelve months; the old one is revoked the same day.",
    "Le chiavi si ruotano ogni dodici mesi; la vecchia si revoca lo stesso giorno.",
    "## Restore\n\n- `restic restore latest --target /srv` (exit 0)\n- **Port 8443**, not 443 — see §Firewall",
    PARA * 6,
    PARA * 24,
    "Il vecchio server è stato spento. " * 60 + PARA * 10,
]


def reference(hf_dir):
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModel.from_pretrained(hf_dir, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for text in TEXTS:                       # one at a time: no padding to get wrong
            enc = tok(text, return_tensors="pt")
            out.append((model(**enc).last_hidden_state[0, -1].tolist(), enc["input_ids"].shape[1]))
    return out


def converted(gguf, pooling):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as fh:
        fh.write(SEP.join(TEXTS))
        fh.flush()
        cmd = ["llama-embedding", "-m", gguf, "-f", fh.name, "--no-escape", "--embd-separator", SEP,
               "--embd-output-format", "array", "-ngl", "99", "-c", "4096", "-b", "4096", "-ub", "4096"]
        if pooling:
            cmd += ["--pooling", pooling]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if run.returncode:
        sys.exit(f"llama-embedding exit {run.returncode}: {run.stderr[-400:]}")
    return json.loads(run.stdout)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("hf_dir")
    ap.add_argument("gguf")
    ap.add_argument("--pooling")
    ap.add_argument("--min", type=float, default=0.99)
    args = ap.parse_args()
    ref, got = reference(args.hf_dir), converted(args.gguf, args.pooling)
    if len(got) != len(ref):
        sys.exit(f"{len(got)} vectors for {len(ref)} texts")
    cos = [cosine(r, g) for (r, _), g in zip(ref, got)]
    for (_, n), c, text in zip(ref, cos, TEXTS):
        print(f"  {c:.4f}  {n:5} tokens  {text[-48:]!r}")
    ok = min(cos) >= args.min
    print(f"{'faithful' if ok else 'NOT FAITHFUL'}: lowest cosine {min(cos):.4f} (needed {args.min})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
