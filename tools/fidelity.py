#!/usr/bin/env python
"""Numerical fidelity: greedy RAW continuation, HF safetensors vs converted BF16 GGUF.

Both sides run without a chat template, greedy, same prompt, same token budget.
Exit 0 = continuations share a >=MIN_PREFIX char common prefix (same behaviour),
      1 = diverged immediately (structural bug),
      77 = blocked (cannot load either side).

Env overrides (used by the verifier): FID_HF_DIR, FID_GGUF, FID_LLAMA, FID_N.
"""
import os, subprocess, sys

HF_DIR = os.environ.get("FID_HF_DIR", "/Volumes/Backup/lmstudio/models/Qwen")
GGUF = os.environ.get("FID_GGUF",
                      "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-BF16-conv.gguf")
LLAMA = os.environ.get("FID_LLAMA", "/Volumes/Backup/Development/llama.cpp/build/bin/llama-completion")
PROMPT = "def fibonacci(n):"
N = int(os.environ.get("FID_N", "24"))
MIN_PREFIX = 12


def common_prefix(a, b):
    """Length of the longest identical leading run of two strings."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def hf_greedy():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    try:
        tok = AutoTokenizer.from_pretrained(HF_DIR, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            HF_DIR, dtype=torch.bfloat16, trust_remote_code=True)
    except Exception as e:
        print(f"BLOCKER loading HF model: {type(e).__name__}: {e}")
        print("(architectures=[Qwen3_5ForConditionalGeneration] — needs text-only class)")
        sys.exit(77)
    model.eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=N, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def gguf_greedy():
    r = subprocess.run([LLAMA, "-m", GGUF, "-p", PROMPT, "-n", str(N),
                        "--temp", "0", "--no-warmup", "--no-display-prompt",
                        "-no-cnv", "--simple-io"],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"BLOCKER llama-completion rc={r.returncode}: {r.stderr[-300:]}")
        sys.exit(77)
    return r.stdout


def main():
    a, b = hf_greedy(), gguf_greedy()
    cp = common_prefix(a, b)
    print(f"HF  ({len(a):3d} ch): {a!r}")
    print(f"GGUF({len(b):3d} ch): {b!r}")
    print(f"common prefix: {cp} chars (threshold {MIN_PREFIX})")
    if cp < MIN_PREFIX:
        print("diverged at:", repr(a[cp:cp + 30]), "vs", repr(b[cp:cp + 30]))
    print("MATCH-OK" if cp >= MIN_PREFIX else "MISMATCH")
    return 0 if cp >= MIN_PREFIX else 1


if __name__ == "__main__":
    sys.exit(main())
