import sys, gguf, numpy as np

A = sys.argv[1]
B = sys.argv[2]

def load(p):
    r = gguf.GGUFReader(p)
    kv = {}
    for k, f in r.fields.items():
        try:
            kv[k] = f.contents()
        except Exception:
            kv[k] = f"[{type(f).__name__}]"
    tensors = {t.name: tuple(t.shape) for t in r.tensors}
    return kv, tensors, r

ka, ta, ra = load(A)
kb, tb, rb = load(B)

print(f"kv counts: ggml-org={len(ka)}  mine={len(kb)}")
print(f"tensor counts: ggml-org={len(ta)}  mine={len(tb)}")

skip = {"general.name", "general.quantized_by", "general.basename", "general.tags",
        "general.description", "general.repo_url", "general.source.url",
        "general.source.huggingface.repository"}

print("\n=== KV DIFF (excluding cosmetic identity fields) ===")
keys = sorted(set(ka) | set(kb))
diffs = 0
for k in keys:
    if k in skip:
        continue
    a, b = ka.get(k, "<MISSING>"), kb.get(k, "<MISSING>")
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        sa = f"array{getattr(a,'shape',None)}" if isinstance(a, np.ndarray) else a
        sb = f"array{getattr(b,'shape',None)}" if isinstance(b, np.ndarray) else b
        if sa != sb:
            print(f"  ~ {k}: {sa} vs {sb}"); diffs += 1
        continue
    if a != b:
        print(f"  ! {k}: ggml-org={a!r}  mine={b!r}"); diffs += 1
print(f"  -> {diffs} substantive KV differences")

print("\n=== TENSOR SET DIFF ===")
only_a = sorted(set(ta) - set(tb)); only_b = sorted(set(tb) - set(ta))
shape_diff = [(n, ta[n], tb[n]) for n in sorted(set(ta) & set(tb)) if ta[n] != tb[n]]
print(f"  only in ggml-org: {len(only_a)} {only_a[:5]}")
print(f"  only in mine:     {len(only_b)} {only_b[:5]}")
print(f"  shape mismatches: {len(shape_diff)} {shape_diff[:5]}")

print("\n=== KEY HYPERS ===")
for k in ["qwen35.block_count","qwen35.context_length","qwen35.embedding_length",
          "qwen35.feed_forward_length","qwen35.attention.head_count",
          "qwen35.attention.head_count_kv","qwen35.rope.dimension_sections",
          "qwen35.rope.freq_base","general.file_type","tokenizer.ggml.model"]:
    print(f"  {k}: {ka.get(k,'-')} | {kb.get(k,'-')}")
