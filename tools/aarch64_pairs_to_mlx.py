#!/usr/bin/env python
"""Turn behaviour-verified pairs into an mlx-lm completions dataset.

The difference from data/aarch64-mlx: every completion here was executed and produced the
expected output. No prose chunks, no unattributed listings. Few rows, all real.

Input : data/aarch64-synth-fs/pairs.jsonl  {"prompt": spec, "completion": src, ...}
        plus any extra {"prompt","completion"} jsonl given with --extra
Output: <out>/train.jsonl, <out>/valid.jsonl
"""
import argparse, json, os, random

TASK = "### Task\n{}\n### Answer\n"


def load(paths):
    rows, seen = [], set()
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p):
            d = json.loads(line)
            key = d["completion"].strip()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"prompt": TASK.format(d["prompt"].strip()),
                         "completion": d["completion"].rstrip() + "\n"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=8, help="oversample factor for tiny sets")
    ap.add_argument("--valid-frac", type=float, default=0.0,
                    help="0 = evaluate on the same tasks (memorisation check, not generalisation)")
    a = ap.parse_args()

    rows = load(a.pairs)
    if not rows:
        raise SystemExit("no usable pairs")
    train = rows * a.repeat
    random.seed(0)
    random.shuffle(train)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")

    valid = []
    if a.valid_frac > 0:
        valid = rows[:max(1, int(len(rows) * a.valid_frac))]
    with open(os.path.join(a.out, "valid.jsonl"), "w") as f:
        for r in valid or train[:1]:
            f.write(json.dumps(r) + "\n")

    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in train)
    print(f"unique pairs: {len(rows)}  rows: {len(train)}  valid: {len(valid)}")
    print(f"chars: {chars}  ~tokens: {chars//3}  (repeat x{a.repeat})")
    print(f"wrote {a.out}/train.jsonl")


if __name__ == "__main__":
    main()
