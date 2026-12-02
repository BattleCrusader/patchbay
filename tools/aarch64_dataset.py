#!/usr/bin/env python
"""Build the mlx-lm training set for the aarch64 expert adapter.

Two data types, both completion-mode (works on a Base model, no chat template needed):
  * repo pairs  — real working .s files, described by path + leading comment (clean supervision)
  * book chunks — raw text segments, teaching GNU-as syntax, directives and register idioms

Automatic (paragraph -> listing) pairing from the PDF was tried and dropped: this PDF's code
comments sit at column 0, so prose/code boundaries are ambiguous and the pairs came out
misaligned (a listing paired with the previous listing's comment). Raw chunks do not depend on
that boundary being detectable.
"""
import json, os, re, random, sys

SRC = "data/aarch64"
DST = "data/aarch64-mlx"
TASK = "### Task\n{}\n### Answer\n"
CHUNK = 3500          # chars, roughly 1000 tokens


def clean_line(l):
    """Drop document furniture that the first adapter learned to emit as content."""
    s = l.strip()
    if not s:
        return l
    if re.match(r"^Listing\s+\d+-\d+\.?$", s):          # figure captions
        return ""
    if re.match(r"^(Figure|Table)\s+\d+-\d+\.?$", s):
        return ""
    if s.startswith("=== PAGE"):                        # our own page markers
        return ""
    if "This file is part of" in s or "Free Software Foundation" in s:
        return ""
    if re.match(r"^(Copyright|All rights reserved)", s):
        return ""
    return l


def book_chunks(path):
    text = "\n".join(clean_line(l) for l in open(path).read().splitlines())
    parts, cur = [], []
    for para in text.split("\n\n"):
        if sum(len(p) for p in cur) + len(para) > CHUNK and cur:
            parts.append("\n\n".join(cur)); cur = []
        cur.append(para)
    if cur:
        parts.append("\n\n".join(cur))
    out = []
    for p in parts:
        p = p.strip()
        if len(p) <= 400:
            continue
        lines = [l for l in p.splitlines() if l.strip()]
        code = sum(1 for l in lines if l[0] in " \t")
        if code / max(1, len(lines)) < 0.30:      # prose-only chunks teach captions, not code
            continue
        out.append(p)
    return out


def repo_pairs(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in (".git", "build")]
        for fn in sorted(filenames):
            if not fn.endswith((".s", ".S")):
                continue
            p = os.path.join(dirpath, fn)
            src = open(p, encoding="utf-8", errors="ignore").read()
            if len(src) < 80:
                continue
            head = []
            for line in src.splitlines()[:20]:
                s = line.strip()
                if s.startswith(("//", "/*", "*")):
                    head.append(re.sub(r"^[/*\s]+", "", s))
                elif s and head:
                    break
            name = os.path.relpath(p, root)
            desc = " ".join(head)[:300] or name
            out.append((f"Write an aarch64 GNU assembler source file for {name}: {desc}", src))
    return out


def main():
    chunks = book_chunks(f"{SRC}/book.txt")
    pairs = repo_pairs(f"{SRC}/repo")
    rows = [{"prompt": TASK.format(t), "completion": c + "\n\n"} for t, c in pairs]
    rows = rows * 4                                   # code pairs are the signal: oversample them
    rows += [{"prompt": "", "completion": ch + "\n\n"} for ch in chunks]
    random.seed(0); random.shuffle(rows)

    os.makedirs(DST, exist_ok=True)
    nval = max(2, len(rows) // 20)
    val, train = rows[:nval], rows[nval:]
    for name, part in (("train", train), ("valid", val)):
        with open(f"{DST}/{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")

    chars = sum(len(r["prompt"]) + len(r["completion"]) for r in rows)
    print(f"rows: {len(rows)}  (train {len(train)}, valid {len(val)})")
    print(f"pairs: {len(pairs)}   book chunks: {len(chunks)}")
    print(f"corpus: {chars:,} chars  ~{chars / 3.4:,.0f} tokens")
    print(f"wrote {DST}/train.jsonl and valid.jsonl   (train-mode: completions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
