#!/usr/bin/env python
"""Extract training targets from the book WITHOUT heuristic code-detection.

First principles: "is this a code listing?" is a decidable question — feed it to the
assembler. Indentation heuristics (a code line is indented / a label at column 0) were the
fragile part of aarch64_pairs.py; here indentation is only used to *propose* candidates and
clang decides which proposals are real.

  candidates -> clang -arch arm64 -c -> verified listings

A listing that does not assemble is not a target; it is PDF damage (wrapped lines, split
columns, page furniture). Reporting that ratio is the point of this tool.
"""
import json, os, re, subprocess, sys, tempfile

BOOK = "data/aarch64/book.txt"
OUT = "data/aarch64/listings.json"
CLANG = "clang"

MNEMONICS = set("""
mov movz movk ldr str ldrb strb ldrh strh ldrsw ldrsb ldrsh ldur stur ldp stp ldpsw
add adds sub subs adc sbc neg negs cmp cmn mul madd msub smulh umulh sdiv udiv
and orr eor bic orn ands tst lsl lsr asr ror rorv lslv lsrv asrv
b bl br blr bx ret cbz cbnz tbz tbnz b.eq b.ne b.lt b.le b.gt b.ge b.hi b.lo b.hs b.ls
b.mi b.pl b.vs b.vc csel csinc csinv csneg cinc cinv cneg cset csetm ccmp ccmn
svc hvc brk nop dmb dsb isb prfm yield wfe wfi sev
fmov fadd fsub fmul fdiv fcmp fccmp fcsel fabs fneg fsqrt fmin fmax scvtf ucvtf fcvt fcvtzs fcvtzsu
ld1 ld2 ld3 ld4 st1 st2 st3 st4 ins dup umov smov ext tbl tbx zip1 zip2 uzp1 uzp2 trn1 trn2
addv smaxv umaxv sminv uminv fmla fmls mla mls
stp x29, stp x30, ldp x29
""".split())

DIRECTIVES = set("""
.text .data .bss .section .global .globl .align .p2align .byte .hword .word .long .quad
.asciz .ascii .string .skip .space .zero .equ .set .rept .endr .macro .endm .include
.type .size .if .else .endif .end .extern .comm .ltorg .org .file .ident .arm64 .arch
""".split())

COMMENT = re.compile(r"^\s*(//|@|/\*|\*)")
LABEL = re.compile(r"^[A-Za-z_.$][\w.$]*:")
FURNITURE = re.compile(r"^(Chapter\s+\d+|Appendix\s+\w|\d{1,3}$|Figure\s+\d|Table\s+\d|Listing\s+\d)")


def first_word(line):
    s = LABEL.sub("", line.strip()).strip()
    if not s:
        return ""
    return s.split()[0].lstrip("@#").lower()


def asm_ish(line):
    if not line.strip():
        return True
    if COMMENT.match(line):
        return True
    fw = first_word(line)
    return fw in MNEMONICS or fw in DIRECTIVES or bool(LABEL.match(line.strip()))


def candidates(text):
    """Maximal runs of asm-ish lines, tolerating one prose line of interruption."""
    runs, cur, gap = [], [], 0
    for line in text.splitlines():
        if FURNITURE.match(line.strip()):
            line = ""
        if asm_ish(line):
            if gap == 1 and cur:
                cur.append("")            # keep the break, stay in the run
            gap = 0
            cur.append(line)
        else:
            gap += 1
            if gap >= 2 and cur:
                runs.append(cur); cur = []; gap = 0
    if cur:
        runs.append(cur)
    return ["\n".join(r).strip("\n") for r in runs]


def meaningful(src):
    """clang happily assembles an empty or comment-only file. Never accept one as a listing."""
    return any(l.strip() and not COMMENT.match(l) for l in src.splitlines())


def assembles(src):
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, "t.s"); o = os.path.join(d, "t.o")
        open(s, "w").write(src + "\n")
        r = subprocess.run([CLANG, "-arch", "arm64", "-c", s, "-o", o],
                           capture_output=True, text=True)
        return r.returncode == 0, r.stderr.strip().splitlines()[:1]


def trim_to_valid(block, budget=8):
    """PDF wraps code lines. Try the block, then progressively drop leading/trailing noise."""
    ok, err = assembles(block)
    if ok and meaningful(block):
        return block, 0
    lines = block.splitlines()
    for n in range(1, budget + 1):
        for cand in (lines[n:], lines[:-n]):
            ok, _ = assembles("\n".join(cand))
            if ok and meaningful("\n".join(cand)):
                return "\n".join(cand), n
    return None, None


def main():
    text = open(BOOK).read()
    cands = [c for c in candidates(text) if len(c.splitlines()) >= 3]
    verified, tried = [], 0
    for c in cands:
        tried += 1
        block, dropped = trim_to_valid(c)
        if block:
            verified.append({"src": block, "lines": len(block.splitlines()),
                             "chars": len(block), "trimmed": dropped})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(verified, open(OUT, "w"), indent=1)
    chars = sum(v["chars"] for v in verified)
    print(f"candidates: {tried}")
    print(f"verified (assemble): {len(verified)}  ({100*len(verified)/max(1,tried):.1f}%)")
    print(f"verified chars: {chars}  ~tokens: {chars//3}")
    print(f"median lines: {sorted(v['lines'] for v in verified)[len(verified)//2] if verified else 0}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
