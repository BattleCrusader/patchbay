#!/bin/bash
# Canonical checks for the small-ai conversion pipeline.
#   tools/verify.sh          fast: structure, parity logic, exit-code contracts (~10s)
#   tools/verify.sh --full   also runs HF-vs-GGUF numerical fidelity (~90s, loads 1.7GB)
set -u
cd "$(dirname "$0")/.."; unset PYTHONPATH
PY=.venv/bin/python
FULL=${1:-}
FAIL=0
ok(){ printf "  PASS  %s\n" "$1"; }
no(){ printf "  FAIL  %s\n" "$1"; FAIL=1; }

echo "[1] python syntax (all tools)"
$PY -m py_compile tools/*.py poc/*.py && ok "py_compile" || no "py_compile"

echo "[2] common_prefix() unit cases"
$PY - <<'PY' && ok "7 prefix cases" || no "prefix logic"
import sys; sys.path.insert(0, 'tools')
from fidelity import common_prefix as cp
cases = [("abc","abc",3), ("abc","abd",2), ("abc","xyz",0),
         ("","anything",0), ("", "", 0), ("abc","ab",2), ("ab","abc",2)]
sys.exit(any(cp(a,b) != w for a,b,w in cases))
PY

echo "[3] GGUF structure"
$PY - <<'PY' && ok "335 tensors, hypers, MTP block" || no "GGUF structure"
import sys, gguf
exp = {"qwen35.block_count":25, "qwen35.embedding_length":1024,
       "qwen35.feed_forward_length":3584, "qwen35.attention.head_count":8,
       "qwen35.attention.head_count_kv":2, "qwen35.nextn_predict_layers":1}
bad = 0
for p in ("out/Qwen3.5-0.8B-Base-BF16-conv.gguf", "out/Qwen3.5-0.8B-Base-Q4_K_M.gguf"):
    r = gguf.GGUFReader(p); kv = {k: f.contents() for k, f in r.fields.items()}
    bad |= len(r.tensors) != 335
    bad |= any(kv.get(k) != v for k, v in exp.items())
    bad |= not any(t.name.startswith("blk.24.nextn.") for t in r.tensors)
sys.exit(bad)
PY

echo "[4] parity self-diff is silent"
TMP=$(mktemp -t hermes-verify-parity.XXXXXX)
$PY tools/parity.py out/Qwen3.5-0.8B-Base-BF16-conv.gguf out/Qwen3.5-0.8B-Base-BF16-conv.gguf >"$TMP" 2>&1
RC=$?
grep -q "0 substantive KV differences" "$TMP" && [ $RC -eq 0 ] && ok "self-diff 0" \
  || { no "self-diff dirty (rc=$RC)"; tail -3 "$TMP"; }
rm -f "$TMP"

echo "[5] blocker contract: unloadable HF dir exits 77"
FID_HF_DIR=/nonexistent/model $PY tools/fidelity.py >/dev/null 2>&1
[ $? -eq 77 ] && ok "exit 77" || no "wrong exit code"

echo "[6] vocab probe smoke (bounded run)"
MAX_TOKENS=20000 $PY tools/vocab_probe.py >/dev/null 2>&1 && ok "exit 0 under 20k-token cap" \
  || no "vocab probe failed"

echo "[7] listing extractor: oracle accepts valid, rejects junk"
$PY - <<'EOF' && ok "clang is the arbiter" || no "listing extractor contract broken"
import sys; sys.path.insert(0, "tools")
from aarch64_listings import trim_to_valid, asm_ish
good = ".global _main\n_main:\n\tmov x0, #0\n\tret\n"
junk = "The chapter concludes with a summary of the register file.\n" * 3
assert trim_to_valid(good)[0] == good, "valid listing rejected"
assert trim_to_valid(junk)[0] is None, "prose accepted as code"
assert asm_ish("\tldr x0, [x1]") and not asm_ish("we now examine the stack frame")
EOF

echo "[8] run harness: assembles -> links -> runs, and the levels are distinguishable"
$PY - <<'EOF' && ok "levels 0/1/2 behave" || no "run harness contract broken"
import sys; sys.path.insert(0, "tools")
from aarch64_run import check
# C-runtime program: runs and returns its status
r = check(open("tests/fixtures/exit42.s").read(), 42)
assert r["level"] == 2 and r["rc"] == 42, r
# C-runtime program: stdout is observable
r = check(open("tests/fixtures/puts.s").read(), 0, "hi\n")
assert r["level"] == 2 and r["stdout"] == "hi\n", r
# raw _start + Mach syscall: links without C start files and really executes
r = check(open("tests/fixtures/darwin_start.s").read(), 0)
assert r["level"] == 2 and r["ok"], r
# _start + Linux syscall: links, executes, traps (SIGSYS) -> visible as a signal, not a link error
r = check(open("tests/fixtures/linux_svc.s").read())
assert r["level"] == 2 and not r["ok"] and r["rc"] < 0, r
# prose must not reach the assembler at all
r = check("this is not assembly at all\n")
assert r["level"] == 0, r
EOF

echo "[9] extractor: reasoning block and stop token never reach the assembler"
$PY - <<'EOF' && ok "think/stop tokens stripped" || no "extractor regressed"
import sys; sys.path.insert(0, "tools")
from aarch64_eval import extract_asm
raw = (chr(60)+"think"+chr(62)+"\n\nsome reasoning\n\n"+chr(60)+"/think"+chr(62)+"\n\n"
       ".global _main\n_main:\n\tmov w0, #0\n\tret"+chr(60)+"|im_end|"+chr(62)+"\n!!!!!!")
src = extract_asm(raw)
assert src.strip().startswith(".global _main"), src
assert "<|im_end|>" not in src and "think" not in src and "!!!" not in src, src
assert "\tret" in src, src
# chat template pre-fills the opening tag, so the reply begins with a bare closing tag
bare = chr(60)+"/think"+chr(62)+"\n\n.global _main\n_main:\n\tmov w0, #0\n\tret"
src2 = extract_asm(bare)
assert src2.strip().startswith(".global _main") and "think" not in src2, src2
EOF

echo "[10] grammar + repair loop contracts"
$PY - <<'EOF' && ok "GBNF shape and diagnosis() are sound" || no "grammar/repair contract broken"
import re, sys; sys.path.insert(0, "tools")
from aarch64_synth import diagnosis

# the failure the harness saw must reach the model verbatim, per level
assert "assembler rejected" in diagnosis({"level": 0, "detail": "error: bad mnemonic"})
assert "does not link" in diagnosis({"level": 1, "detail": "Undefined symbols"})
d = diagnosis({"level": 2, "ok": False, "rc": 1, "stdout": "9\n", "want_rc": 0, "want_out": "55\n"})
assert "rc=1" in d and "55" in d and "9" in d, d

# GBNF: llama.cpp requires one line per rule, and rejects escaped '+' inside a character class
src = open("tools/aarch64.gbnf").read()
assert re.search(r"^root ::=", src, re.M), "no root rule"
for line in src.splitlines():
    if "::=" not in line:
        continue
    assert not line.lstrip().startswith("|"), f"continuation line breaks llama.cpp: {line[:40]}"
    for cls in re.findall(r"\[[^\]]*\]", line):
        assert "\\+" not in cls, f"escaped + in char class is a parse error: {cls}"
assert '"mov"' in src and '"ret"' in src and '"global"' in src
EOF

echo "[11] poc harness: registry, router, prompt, no-server contracts"
$PY - <<'EOF' && ok "router/prompt/registry contracts hold" || no "poc harness contract broken"
import json, os, sys; sys.path.insert(0, "poc")
from harness import REGISTRY, route, build_prompt

reg = json.load(open("poc/skills.json"))
models = reg["models"]
ports = [m["port"] for m in models.values()]
assert len(ports) == len(set(ports)), "duplicate ports"
for m in models.values():
    assert os.path.exists(m["path"]), f"missing model file: {m['path']}"
for name, s in reg["skills"].items():
    assert s["model"] in models, f"{name} -> unknown model {s['model']}"
    assert s["system"] and isinstance(s["schema"], dict), f"{name} pack incomplete"

# a structural hint must beat contradicting keywords
assert route("write aarch64 assembly", "sql")[0] == "sql"
assert route("write aarch64 assembly", "sql")[2] == "structure"
# keywords must resolve an unhinted prompt
assert route("write aarch64 assembly that returns 42")[0] == "asm_arm64"
assert route("create table for orders")[0] == "sql"
# never return an unregistered skill
for probe in ("", "zzz", "what is a KV cache", "extract the fields"):
    assert route(probe)[0] in reg["skills"], probe

# the prompt must carry the chat framing the generator actually saw
p = build_prompt("asm_arm64", "return 42")
for token in ("<|im_start|>system", "<|im_start|>user", "<|im_start|>assistant"):
    assert token in p, token
assert reg["skills"]["asm_arm64"]["system"] in p
assert '"code"' in p, "pack schema missing from prompt"

# degenerate-stream guard: must fire on loops, must not fire on real code
from chat import degenerate_reason
assert degenerate_reason("```nasm\n" + "    .text\n" * 6) is not None, "missed a line loop"
assert degenerate_reason("x\n" + "</think>\n" * 6) is not None, "missed a token loop"
assert degenerate_reason("ab" * 200) is not None, "missed a block loop"
# a whole answer repeated (the shape that escaped the first guard: period > 60)
_blk = ("\n\n## Answer\n\n```go\npackage main\n\nimport \"fmt\"\n\n"
        "func main() {\n    fmt.Println(\"hello world\")\n}\n```\n")
assert degenerate_reason("x" * 700 + _blk * 3) is not None, "missed a repeated answer block"
good = ("```c\n#include <stdio.h>\n\nint main() {\n    printf(\"hi\");\n    return 0;\n}\n```")
assert degenerate_reason(good) is None, "false positive on real code"
asm_ok = ".global _main\n.text\n_main:\n\tstp x29, x30, [sp, #-16]!\n\tmov w0, #0\n\tret\n"
assert degenerate_reason(asm_ok) is None, "false positive on assembly"
assert degenerate_reason("") is None
EOF

echo "[12] mlx->peft lora shim: names, orientation, alpha"
$PY - <<'EOF' && ok "shim produces PEFT layout" || no "lora shim contract broken"
import json, os, subprocess, sys, tempfile
import torch
from safetensors.torch import load_file, save_file

tmp = tempfile.mkdtemp(prefix="lora-shim-")
src, dst = os.path.join(tmp, "mlx"), os.path.join(tmp, "peft")
os.makedirs(src)
# MLX layout: A is (in, rank), B is (rank, out)
save_file({"language_model.model.layers.20.self_attn.q_proj.lora_a": torch.arange(16, dtype=torch.float32).reshape(8, 2),
           "language_model.model.layers.20.self_attn.q_proj.lora_b": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
          os.path.join(src, "adapters.safetensors"))
json.dump({"lora_parameters": {"rank": 2, "scale": 20.0, "dropout": 0.0},
           "model": "/base"}, open(os.path.join(src, "adapter_config.json"), "w"))

sys.path.insert(0, "tools")
from mlx_lora_to_peft import convert
info = convert(src, dst, 0.0, False)
w = load_file(os.path.join(dst, "adapter_model.safetensors"))

assert set(w) == {"base_model.model.model.layers.20.self_attn.q_proj.lora_A.weight",
                  "base_model.model.model.layers.20.self_attn.q_proj.lora_B.weight"}, list(w)
# vlm prefix stripped, orientation transposed to (rank, in) / (out, rank)
assert tuple(w["base_model.model.model.layers.20.self_attn.q_proj.lora_A.weight"].shape) == (2, 8)
assert tuple(w["base_model.model.model.layers.20.self_attn.q_proj.lora_B.weight"].shape) == (3, 2)
# transposition must preserve values, not just shapes
assert torch.equal(w["base_model.model.model.layers.20.self_attn.q_proj.lora_A.weight"],
                   torch.arange(16, dtype=torch.float32).reshape(8, 2).T)

cfg = json.load(open(os.path.join(dst, "adapter_config.json")))
assert cfg["r"] == 2 and cfg["lora_alpha"] == 40.0, cfg      # rank * mlx scale
assert cfg["peft_type"] == "LORA" and "q_proj" in cfg["target_modules"], cfg
assert info["tensors"] == 2

# --vlm-prefix keeps the prefix for VLM checkpoints
dst2 = os.path.join(tmp, "peft2")
convert(src, dst2, 0.0, True)
assert "base_model.model.language_model." in list(load_file(os.path.join(dst2, "adapter_model.safetensors")))[0]
EOF

if [ "$FULL" = "--full" ]; then
  echo "[13] numerical fidelity: HF vs converted GGUF (greedy)"
  TMP=$(mktemp -t hermes-verify-fid.XXXXXX)
  $PY tools/fidelity.py >"$TMP" 2>&1
  RC=$?
  grep -E "^(HF|GGUF|common prefix|MATCH-OK|MISMATCH)" "$TMP"
  [ $RC -eq 0 ] && grep -q "MATCH-OK" "$TMP" && ok "greedy continuations agree" \
    || { no "fidelity mismatch (rc=$RC)"; tail -3 "$TMP"; }
  rm -f "$TMP"
fi

echo "----------------------------------------"
[ $FAIL -eq 0 ] && echo "RESULT: PASSED" || echo "RESULT: FAILED"
exit $FAIL
