#!/usr/bin/env python
"""Synthesis loop: a model proposes programs, the run harness decides what is real.

This is the only way to get more than the 4 runnable programs the public sources contain.
Every kept pair is a program that LINKED and RAN and produced the exact expected stdout, so
the training target is behaviour, not "text that looks like assembly".

    tasks.json -> [generate N candidates] -> level 2 check -> keep passes

Reports the keep rate, because that number decides whether the approach scales at all.

Usage:
    .venv/bin/python tools/aarch64_synth.py --tasks data/aarch64-tasks.json \
        --samples 3 --out data/aarch64-synth --endpoint http://127.0.0.1:8098
"""
import argparse, json, os, re, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aarch64_run import check

SYS = ("You write AArch64 assembly for macOS (Darwin). Reply with ONLY the assembly source. "
       "No prose, no markdown fences, no explanation.")

RULES = """Constraints:
- Entry point must be `_main` (.global _main) so the C runtime starts it.
- Return the exit status in w0 from _main, then `ret`.
- For output call libc: `bl _puts` (adds a newline) or `bl _printf`. Preserve x29/x30 around calls.
- Load addresses with adrp/add @PAGE/@PAGEOFF. Put strings in .data or .cstring as .asciz.
- No Linux syscalls (svc #0 with x8) - they trap on Darwin.
- VARIADIC ARGS GO ON THE STACK on Darwin. For _printf/%d, store the value at [sp] instead of
  putting it in w1, or you print garbage:
      sub     sp, sp, #16
      mov     x1, #55
      str     x1, [sp]
      adrp    x0, fmt@PAGE
      add     x0, x0, fmt@PAGEOFF
      bl      _printf
      add     sp, sp, #16"""

FEWSHOT = """Here is a complete, working macOS AArch64 program. Follow its exact idiom:

.global _main
.text
_main:
    stp     x29, x30, [sp, #-16]!
    adrp    x0, msg@PAGE
    add     x0, x0, msg@PAGEOFF
    bl      _puts
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret

.data
msg: .asciz "hi"

To print a number, use a format string and the value in w1:
    adrp    x0, fmt@PAGE
    add     x0, x0, fmt@PAGEOFF
    mov     w1, #55
    bl      _printf
...
.data
fmt: .asciz "%d\n"

Relocations are ALWAYS `symbol@PAGE` with adrp and `symbol@PAGEOFF` with add.
Never write `#:16@(a - b)`, never `=symbol`, never `ldr x0, =symbol`."""


def extract(text):
    """Model output -> candidate source. Models still wrap in fences despite being told not to."""
    m = re.search(r"```(?:asm|s|gas)?\s*\n(.*?)```", text, re.S)
    src = m.group(1) if m else text
    keep = [l for l in src.splitlines()
            if not l.lstrip().startswith(("```", "###", "#include", "#define"))]
    return "\n".join(keep).strip("\n")


def generate(endpoint, model, messages, temperature=0.2, max_tokens=700, grammar=None,
             transport="auto"):
    # /v1/chat/completions returns an EMPTY string when `grammar` is set in this build (verified
    # against a fixed-string grammar: 0 chars, finish=stop). /completion honours it, so grammars
    # take that path with a hand-built prompt — no chat template, which is what we want anyway.
    if grammar or transport == "completion":
        if transport == "chatml":
            # keep the model's chat framing while still using the endpoint that honours grammars
            prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                             for m in messages) + "<|im_start|>assistant\n"
        else:
            prompt = "\n\n".join(m["content"] for m in messages) + "\n"
        payload = {"prompt": prompt, "n_predict": max_tokens, "temperature": temperature,
                   "stop": ["```\n\n"]}
        if grammar:
            payload["grammar"] = grammar
        path = "/completion"
    else:
        payload = {"model": model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stop": ["```\n\n"]}
        path = "/v1/chat/completions"
    body = json.dumps(payload).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + path, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    if grammar or transport == "completion":
        return d["content"]
    return d["choices"][0]["message"]["content"]


def diagnosis(r):
    """The debugger's message: the exact failure the harness saw, in one line."""
    if r["level"] == 0:
        return f"The assembler rejected it: {r.get('detail', '')}"
    if r["level"] == 1:
        return f"It assembles but does not link: {r.get('detail', '')}"
    return (f"It ran but produced rc={r.get('rc')} and stdout={r.get('stdout')!r}; "
            f"expected rc={r.get('want_rc')} stdout={r.get('want_out')!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8098")
    ap.add_argument("--model", default="local")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--grammar", default="", help="path to a GBNF grammar (constrains decoding)")
    ap.add_argument("--transport", default="auto", choices=["auto", "chat", "completion", "chatml"],
                    help="auto = chat unless a grammar is given (the chat path drops grammars)")
    ap.add_argument("--repair", type=int, default=0,
                    help="debug rounds: feed the harness's failure back and retry (TDD loop)")
    a = ap.parse_args()

    grammar = open(a.grammar).read() if a.grammar else None
    tasks = json.load(open(a.tasks))
    if a.limit:
        tasks = tasks[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    pairs = open(os.path.join(a.out, "pairs.jsonl"), "a")
    log = open(os.path.join(a.out, "attempts.jsonl"), "a")

    stats = {"tasks": len(tasks), "generated": 0, "syntax": 0, "link": 0, "ran_wrong": 0,
             "kept": 0, "repairs": 0, "kept_after_repair": 0}
    t0 = time.time()
    for t in tasks:
        got = False
        for i in range(a.samples):
            base = f"{t['spec']}\n\n{RULES}" + (f"\n\n{FEWSHOT}" if a.fewshot else "")
            messages = [{"role": "system", "content": SYS},
                        {"role": "user", "content": base}]
            src = ""
            for round_ in range(a.repair + 1):
                try:
                    raw = generate(a.endpoint, a.model, messages, grammar=grammar,
                                   temperature=0.2 + 0.3 * i, transport=a.transport)
                except Exception as e:                               # noqa: BLE001
                    print(f"  {t['name']}: generation failed: {e}")
                    break
                stats["generated"] += 1
                src = extract(raw)
                r = check(src, t.get("expect_rc", 0), t.get("expect_stdout"))
                r["want_rc"] = t.get("expect_rc", 0)
                r["want_out"] = t.get("expect_stdout")
                if r["level"] == 0:
                    stats["syntax"] += 1
                elif r["level"] == 1:
                    stats["link"] += 1
                elif not r["ok"]:
                    stats["ran_wrong"] += 1
                log.write(json.dumps({"task": t["name"], "sample": i, "round": round_,
                                      "level": r["level"], "ok": r["ok"],
                                      "detail": r.get("detail", ""), "src": src}) + "\n")
                if r["ok"]:
                    stats["kept"] += 1
                    if round_:
                        stats["kept_after_repair"] += 1
                        stats["repairs"] += round_
                    pairs.write(json.dumps({"prompt": t["spec"], "completion": src,
                                            "stdout": r.get("stdout", ""),
                                            "task": t["name"]}) + "\n")
                    print(f"  {t['name']:16s} KEPT at sample {i} round {round_}")
                    got = True
                    break
                print(f"  {t['name']:16s} r{round_} {r.get('stage')}: "
                      f"{str(r.get('detail',''))[:55]}")
                if round_ < a.repair:
                    stats["repairs"] += 1
                    messages += [{"role": "assistant", "content": src},
                                 {"role": "user", "content":
                                  diagnosis(r) + "\nFix it and reply with ONLY the corrected "
                                  "assembly source."}]
            if got:
                break
        if not got:
            print(f"  {t['name']:16s} no sample passed")
        pairs.flush(); log.flush()

    dt = time.time() - t0
    g = max(1, stats["generated"])
    print(f"\ngenerated {stats['generated']}  kept {stats['kept']}  "
          f"keep rate {100*stats['kept']/g:.1f}%")
    print(f"  syntax fail {stats['syntax']}  link fail {stats['link']}  "
          f"ran-wrong {stats['ran_wrong']}")
    print(f"  {dt:.0f}s for {len(tasks)} tasks ({dt/max(1,len(tasks)):.1f}s/task)")
    json.dump({**stats, "seconds": round(dt, 1)}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
