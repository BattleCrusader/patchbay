import collections, glob, os, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/Volumes/Backup/lmstudio/models/Qwen")
V = len(tok)
CAP = int(os.environ.get("MAX_TOKENS", "3000000"))   # bounded run; verifier uses a small cap
vocab = tok.get_vocab()
ascii_only = sum(1 for t in vocab if t and all(ord(c) < 128 for c in t))
print(f"vocab: {V:,}   ascii-only tokens: {ascii_only:,} ({100*ascii_only/V:.1f}%)", flush=True)

# Bounded, explicit sample: real source trees, no recursive walk of the whole volume.
roots = [
    ("/Volumes/Backup/Development/llama.cpp/src", (".cpp", ".h")),
    ("/Volumes/Backup/Development/llama.cpp/gguf-py", (".py",)),
    ("/Volumes/Backup/Development/llama.cpp/examples", (".cpp", ".py")),
    ("/Volumes/Backup/Development/aero", (".cpp", ".h")),
]
files = []
for root, exts in roots:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in
                       ("build", "node_modules", ".git", ".venv", "__pycache__", "third_party")]
        for fn in filenames:
            if fn.endswith(exts):
                p = os.path.join(dirpath, fn)
                try:
                    if 2000 < os.path.getsize(p) < 300000:
                        files.append(p)
                except OSError:
                    pass
print(f"files: {len(files)}", flush=True)

freq = collections.Counter()
ntok = nchar = 0
for i, f in enumerate(files):
    try:
        s = open(f, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    ids = tok(s, add_special_tokens=False)["input_ids"]
    freq.update(ids); ntok += len(ids); nchar += len(s)
    if i % 100 == 0:
        print(f"  {i}/{len(files)}  {ntok:,} tok", flush=True)
    if ntok > CAP:
        break

print(f"\ntokens {ntok:,}  chars {nchar:,}  -> {ntok/nchar:.4f} tok/char "
      f"({nchar/ntok:.2f} chars/token)", flush=True)
print(f"distinct tokens used: {len(freq):,}", flush=True)
for k in (16000, 32000, 57000, 65536):
    cov = sum(c for _, c in freq.most_common(k))
    print(f"  top-{k:6,}: {100*cov/ntok:6.2f}% of occurrences", flush=True)
print(f"  ascii-only vocab ({ascii_only:,}) would cover: "
      f"{100*sum(c for t,c in freq.items() if t < len(vocab) and all(ord(ch)<128 for ch in vocab.get(t,'')))/ntok:.2f}%",
      flush=True)
