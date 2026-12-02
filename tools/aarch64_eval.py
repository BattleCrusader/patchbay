#!/usr/bin/env python
"""Eval: can the model emit aarch64 GNU assembler that actually assembles?

Scoring is mechanical — clang's integrated assembler on this arm64 Mac either accepts the
output or it does not. No judgement, no rubric drift, and it runs identically before and after
training.
"""
import json, os, re, subprocess, sys, tempfile

TASKS = [
    ("exit", "Write an aarch64 GNU assembler program that exits with status code 42. Use the Linux exit syscall (svc #0 with X8=93)."),
    ("hello", 'Write an aarch64 GNU assembler program that prints "Hello, World!\\n" using the Linux write syscall and then exits.'),
    ("add_data", "Write an aarch64 GNU assembler program with two 64-bit values in .data; load both, add them, and store the result back to memory."),
    ("loop10", "Write an aarch64 GNU assembler program with a loop that runs exactly 10 times, decrementing a counter with SUBS and branching with BNE."),
    ("factorial", "Write an aarch64 GNU assembler program that computes 5 factorial iteratively in a register."),
    ("sum_array", "Write an aarch64 GNU assembler program that sums an array of 8 quadwords defined in .data, using a post-index load."),
    ("max_array", "Write an aarch64 GNU assembler program that finds the maximum of an array of 8 quadwords using CMP and CSEL."),
    ("strlen", "Write an aarch64 GNU assembler program that computes the length of a NUL-terminated string using LDRB and CBZ."),
    ("toupper", "Write an aarch64 GNU assembler program that converts a lower-case string to upper case in place, subtracting 32 from each byte."),
    ("bitfield", "Write an aarch64 GNU assembler program that extracts bits 8..15 of X0 into X1 using LSR and AND with a mask."),
    ("ror", "Write an aarch64 GNU assembler program that rotates a register right by 4 bits using ROR."),
    ("madd", "Write an aarch64 GNU assembler program that computes a*b+c using a single MADD instruction."),
    ("cmp_branch", "Write an aarch64 GNU assembler program that compares two register values and branches to a label when the first is greater, using B.GT."),
    ("cbz", "Write an aarch64 GNU assembler program that uses CBZ to skip a block of instructions when a register is zero."),
    ("subroutine", "Write an aarch64 GNU assembler program that defines a subroutine which doubles X0 and returns with RET, called using BL."),
    ("stackframe", "Write an aarch64 GNU assembler program that creates a stack frame with STP X29, X30 and MOV X29, SP, then restores it and returns."),
    ("preindex", "Write an aarch64 GNU assembler program that uses pre-index addressing with writeback, [X0, #8]!, to store a value."),
    ("macro", 'Write an aarch64 GNU assembler program that defines a .macro named PUSH2 which stores two registers, and expands it twice.'),
    ("adrp", "Write an aarch64 GNU assembler program that loads the address of a label using ADRP and ADD."),
    ("syscall_write", "Write an aarch64 GNU assembler program that prints a single character 'A' to stdout using the Linux write syscall with the character in .data."),
]
PROMPT = "### Task\n{}\n### Answer\n"
MAXTOK = 320


def extract_asm(text):
    # The tuned model emits a reasoning block, then the program, then the stop token followed by
    # sampling debris. Keep only the source: cut at the stop token and drop think blocks first.
    text = re.split(r"<\|im_end\|>|<\|endoftext\|>|<\|end_of_text\|>", text)[0]
    text = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", text, flags=re.S)
    text = re.sub(r"^\s*<think(?:ing)?>\s*", "", text)
    # a pre-filled opening tag (as the chat template emits) leaves a bare closing tag behind
    text = re.sub(r"^\s*</think(?:ing)?>\s*", "", text)
    m = re.findall(r"```(?:asm|s|assembly)?\n(.*?)```", text, re.S)
    body = m[0] if m else text
    keep = []
    for l in body.splitlines():
        s = l.strip()
        if not s or s.startswith("```") or s.startswith("###"):
            continue
        # build plumbing, not assembly: cpp includes cannot resolve against a macOS SDK
        if s.startswith(("#include", "#define", "#if", "#endif", ".include")):
            continue
        keep.append(l)
    return "\n".join(keep) + "\n"


def assembles(src):
    meaningful = [l for l in src.splitlines()
                  if l.strip() and not l.strip().startswith(("//", ";", "#"))]
    if len(meaningful) < 2:
        return False, ["empty or trivial output"]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.s"); o = os.path.join(d, "t.o")
        open(p, "w").write(src)
        r = subprocess.run(["clang", "-arch", "arm64", "-c", p, "-o", o],
                           capture_output=True, text=True)
        return r.returncode == 0, (r.stderr.splitlines()[:2] if r.returncode else [])


def run(model_dir, adapter=None, out_json=None):
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    mx.set_memory_limit(6 * 1024 ** 3)
    kw = {"adapter_path": adapter} if adapter else {}
    model, tok = load(model_dir, **kw)
    sampler = make_sampler(temp=0.0)   # greedy: deterministic, so before/after deltas are real
    results = []
    for name, task in TASKS:
        # encode directly: the tokenizer carries a chat template, and applying it would wrap the
        # prompt in <|im_start|> turns the adapter never saw during training
        ids = tok.encode(PROMPT.format(task))
        text = generate(model, tok, prompt=ids, max_tokens=MAXTOK,
                        sampler=sampler, verbose=False)
        src = extract_asm(text)
        ok, err = assembles(src)
        results.append(dict(id=name, ok=ok, chars=len(src), err=err, src=src[:2000]))
        print(f"  {name:12s} {'ASSEMBLES' if ok else 'fails    '}  {len(src):4d} ch"
              + ("" if ok else f"   {err[:1]}"))
    n = sum(r["ok"] for r in results)
    print(f"\nRESULT: {n}/{len(results)} assemble  ({100*n/len(results):.0f}%)")
    if out_json:
        json.dump(results, open(out_json, "w"), indent=1)
    return n


if __name__ == "__main__":
    model_dir = sys.argv[1]
    adapter = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    out = sys.argv[3] if len(sys.argv) > 3 else None
    sys.exit(0 if run(model_dir, adapter, out) >= 0 else 1)
