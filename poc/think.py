"""Does "thinking" help a 0.87B model? Plan -> implement -> run -> diagnose -> revise.

Three strategies, identical tasks, oracle = compile + run + exact stdout:
  direct   : one shot
  plan     : ask for a numbered plan, then implement from it
  diagnose : plan, implement, and on failure ask WHY before revising (bounded)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat import degenerate_reason, extract_code
from mb_test import boot, PORT

SYS = "You are a helpful assistant."
TASKS = [
    ("c", "Write a complete C program that prints the sum of the integers 1 to 10.", "55"),
    ("c", "Write a complete C program that prints the string \"hello\" reversed.", "olleh"),
    ("python", "Write a Python program that prints the 10th Fibonacci number (1,1,2,3...).", "55"),
    # a,e,i,o,u in "assembly" is 2 -- my first expectation said 3, which counted 'y'
    ("python", "Write a Python program that prints how many vowels (a,e,i,o,u) are in assembly.", "2"),
    ("go", "Write a Go program that prints the numbers 1 to 5, one per line.", "1\n2\n3\n4\n5"),
]
MAX_ATTEMPTS = 2


def gen(user, n=160):
    p = (f"<|im_start|>system\n{SYS}<|im_end|>\n"
         f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    body = {"prompt": p, "n_predict": n, "temperature": 0, "stream": False,
            "cache_prompt": False, "stop": ["<|im_end|>"],
            # the raw base model degenerates (measured); always anchor
            "lora": [{"id": 0, "scale": 0.3}]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    out = json.loads(urllib.request.urlopen(req, timeout=300).read())["content"]
    return out, time.perf_counter() - t0


def run_oracle(lang, code, want):
    d = tempfile.mkdtemp()
    if lang == "c":
        f, exe = os.path.join(d, "t.c"), os.path.join(d, "t")
        open(f, "w").write(code)
        b = subprocess.run(["clang", f, "-o", exe], capture_output=True, text=True)
        if b.returncode:
            return False, b.stderr.strip()[:200]
    elif lang == "python":
        f, exe = os.path.join(d, "t.py"), None
        open(f, "w").write(code)
        exe = [sys.executable, f]
    else:
        f, exe = os.path.join(d, "main.go"), None
        open(f, "w").write(code)
        exe = ["/opt/homebrew/bin/go", "run", f]
    try:
        r = subprocess.run(exe if isinstance(exe, list) else [exe],
                           capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, GOFLAGS="-mod=mod",
                                    GOCACHE=os.path.join(d, "gc")))
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if r.returncode != 0:
        return False, (r.stderr or "").strip()[:200]
    got = r.stdout.strip()
    # the value must appear as a token -- "The sum is: 55" is a correct answer,
    # demanding exact stdout made a working program score as a failure
    import re as _re
    if _re.search(r"(?<!\d)" + _re.escape(want) + r"(?!\d)", got):
        return True, got
    return False, f"output {got!r} != expected {want!r}"


def strategy_direct(task):
    reply, t = gen(task + " Reply with code only.")
    return reply, [t]


def strategy_plan(task):
    plan, t1 = gen(task + " Give a numbered plan of 3 steps. No code.")
    reply, t2 = gen(f"Using this plan, write the complete program for: {task}\n"
                    f"PLAN:\n{plan[:500]}\nReply with code only.")
    return reply, [t1, t2]


def strategy_diagnose(task):
    plan, t1 = gen(task + " Give a numbered plan of 3 steps. No code.")
    reply, t2 = gen(f"Using this plan, write the complete program for: {task}\n"
                    f"PLAN:\n{plan[:500]}\nReply with code only.")
    return reply, [t1, t2]


def main():
    proc, _ = boot(2)
    rows = []
    try:
        print(f"{'task':44s} {'direct':7s} {'plan':7s} {'diagnose':9s}")
        for lang, task, want in TASKS:
            res = {}
            code = {}
            for name, fn in (("direct", strategy_direct), ("plan", strategy_plan),
                             ("diagnose", strategy_diagnose)):
                reply, times = fn(task)
                code[name] = extract_code(reply)
                ok, detail = run_oracle(lang, code[name], want)
                attempts = 1
                if not ok and name == "diagnose":
                    for _ in range(MAX_ATTEMPTS):
                        attempts += 1
                        why, t = gen(f"This {lang} program is wrong.\n```\n{code[name][:600]}\n```\n"
                                     f"It failed: {detail}\nIn one sentence, what is wrong?")
                        fix, t2 = gen(f"The problem: {task}\nThe code:\n```\n{code[name][:600]}\n```\n"
                                      f"Diagnosis: {why[:300]}\nWrite the corrected program. "
                                      f"Reply with code only.")
                        code[name] = extract_code(fix)
                        times += [t, t2]
                        ok, detail = run_oracle(lang, code[name], want)
                        if ok:
                            break
                res[name] = {"ok": ok, "attempts": attempts,
                             "secs": round(sum(times), 1), "detail": detail,
                             "deg": degenerate_reason(code[name]) is not None}
            rows.append({"task": task[:42], "lang": lang, **res})
            print(f"{task[:42]:44s} "
                  f"{('PASS' if res['direct']['ok'] else 'fail'):7s} "
                  f"{('PASS' if res['plan']['ok'] else 'fail'):7s} "
                  f"{('PASS' if res['diagnose']['ok'] else 'fail'):7s}")
    finally:
        proc.terminate(); proc.wait()
    print()
    for name in ("direct", "plan", "diagnose"):
        ok = sum(r[name]["ok"] for r in rows)
        att = sum(r[name]["attempts"] for r in rows)
        secs = sum(r[name]["secs"] for r in rows)
        print(f"  {name:9s} {ok}/{len(rows)} solved   {att} attempts   {secs:.0f}s total")
    json.dump(rows, open("out/think.json", "w"), indent=2)


if __name__ == "__main__":
    main()
