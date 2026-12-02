#!/usr/bin/env python
"""Repetition probe: does a GGUF loop in greedy/sampled continuation, and under what setting?

Runs llama-completion over a grid of (model, temperature, repeat-penalty) with a fixed seed and
scores the output for degenerate repetition. No speculative decoding involved, so a loop here
means the loop is in the model/sampling, not in the ngram-cache drafter.
"""
import collections, os, re, subprocess, sys

LLAMA = "/Volumes/Backup/Development/llama.cpp/build/bin/llama-completion"
BASE = "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-BF16-conv.gguf"
INSTR = "/Volumes/Backup/lmstudio/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-BF16.gguf"
PROMPT = "def quicksort(arr):"
N = 160
SEED = 42


def generate(model, temp, rp, n=N):
    cmd = [LLAMA, "-m", model, "-p", PROMPT, "-n", str(n), "--temp", str(temp),
           "--repeat-penalty", str(rp), "--seed", str(SEED), "--no-warmup",
           "--no-display-prompt", "-no-cnv", "--simple-io"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        return None, r.stderr[-300:]
    return r.stdout, ""


def score(text, k=6):
    words = text.split()
    if len(words) < 2 * k:
        return dict(words=len(words), distinct4=1.0, worst_ngram="", worst_count=0, loop_pct=0.0)
    grams = [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]
    c = collections.Counter(grams)
    g, n = c.most_common(1)[0]
    w4 = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
    return dict(words=len(words),
                distinct4=len(set(w4)) / len(w4),
                worst_ngram=g,
                worst_count=n,
                loop_pct=100.0 * n * k / len(words))


def main():
    rows = [("base-conv", BASE, 0.3, 1.0),
            ("base-conv", BASE, 0.8, 1.0),
            ("base-conv", BASE, 0.3, 1.15),
            ("instruct", INSTR, 0.3, 1.0),
            ("instruct", INSTR, 0.3, 1.15)]
    loops = 0
    for name, model, temp, rp in rows:
        out, err = generate(model, temp, rp)
        label = f"{name:10s} temp={temp} rp={rp}"
        if out is None:
            print(f"{label}  ERROR {err[:120]}")
            continue
        s = score(out)
        flag = "LOOP" if s["worst_count"] >= 3 and s["loop_pct"] > 15 else "ok"
        loops += flag == "LOOP"
        print(f"{label}  {flag:4s}  words={s['words']:3d} distinct4={s['distinct4']:.2f} "
              f"worst6gram x{s['worst_count']} = {s['loop_pct']:.0f}% of output")
        print(f"           repeated: {s['worst_ngram'][:70]!r}")
    print(f"\n{loops}/{len(rows)} configs looped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
