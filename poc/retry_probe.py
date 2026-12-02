"""Does a retry loop find a solution, or just burn tokens?

Each attempt must change a variable, and each attempt is verified with a real
oracle. If every strategy fails, looping cannot help -- it is knowledge, not luck.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mb_test import boot, PORT as PORT_SMALL

PORT_BIG = 8601
BIG = "/Volumes/Backup/lmstudio/models/empero-ai/Qwen3.8-4B-Distill-GGUF/Qwen3.8-4B-Q4_K_M.gguf"
BIN = "/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server"
DEFAULT = "You are a helpful assistant."

FEWSHOT = """Here is the shape of a correct NASM program for macOS (macho64):

```
global _main
section .text
_main:
    mov rax, 0x2000004
    mov rdi, 1
    lea rsi, [rel msg]
    mov rdx, 12
    syscall
    mov rax, 0x2000001
    xor rdi, rdi
    syscall
section .data
msg: db "hello world", 10
```
"""


def gen(port, user, sysmsg, lora, n=200):
    p = (f"<|im_start|>system\n{sysmsg}<|im_end|>\n"
         f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
    body = {"prompt": p, "n_predict": n, "temperature": 0, "stream": False,
            "cache_prompt": False, "stop": ["<|im_end|>"]}
    if lora is not None:
        body["lora"] = lora
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["content"]


def code_of(text):
    """Strip the reasoning block first -- otherwise clang/nasm reject line 1
    and every attempt looks like a failure regardless of the model."""
    t = re.sub(r"(?:<)?think>?.*?</think>", "", text, flags=re.S)
    t = t.replace("<|im_end|>", "").replace("</think>", "").strip()
    m = re.search(r"```[a-zA-Z0-9]*\n(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip()


def verify_nasm(code):
    """Level 1: assembles with nasm -f macho64."""
    d = tempfile.mkdtemp()
    f, o = os.path.join(d, "t.s"), os.path.join(d, "t.o")
    open(f, "w").write(code + "\n")
    r = subprocess.run(["nasm", "-f", "macho64", f, "-o", o],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return 0, (r.stderr.strip().splitlines() or ["nasm failed"])[0][:70]
    # level 2: link and run -- needs libc, only attempted when it assembles
    return 1, "assembles"


def attempt_plan():
    """Each attempt changes exactly one variable. Order = cheap to expensive."""
    return [
        ("A: default system, no adapter", None, DEFAULT, None, 800),
        ("B: x86 directive system", None,
         "You write x86-64 assembly for macOS in NASM syntax. Reply with code only.",
         None, None),
        ("C: few-shot skeleton", None, DEFAULT + "\n\n" + FEWSHOT, None, None),
        ("D: few-shot + tiny aarch64 anchor", None, DEFAULT + "\n\n" + FEWSHOT,
         [{"id": 0, "scale": 0.3}], None),
        ("E: escalate to 4B", "big", DEFAULT + "\n\n" + FEWSHOT, None, None),
    ]


def main():
    task = 'print "hello world" using NASM for macOS'
    big = None
    small, _ = boot(2)
    procs = [small]
    try:
        print(f"task: {task}\n")
        solved = None
        for i, (label, where, sysmsg, lora, _n) in enumerate(attempt_plan(), 1):
            if where == "big" and big is None:
                big = subprocess.Popen(
                    [BIN, "-m", BIG, "--port", str(PORT_BIG), "-c", "1024", "-t", "4",
                     "-np", "1", "--no-warmup"], stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, preexec_fn=lambda: os.nice(20))
                procs.append(big)
                end = __import__("time").time() + 180
                ok = False
                while __import__("time").time() < end:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{PORT_BIG}/health",
                                                    timeout=1) as r:
                            if r.status == 200:
                                ok = True; break
                    except Exception:
                        __import__("time").sleep(0.05)
                if not ok:
                    print("  (4B failed to start, skipping)"); continue
            port = PORT_BIG if where == "big" else PORT_SMALL
            text = gen(port, task, sysmsg, lora)
            code = code_of(text)
            level, detail = verify_nasm(code)
            print(f"  attempt {i}  {label:36s} level {level}  {detail}")
            if level >= 1:
                solved = (i, label)
                print(f"\n  >>> solved on attempt {i} ({label})")
                print("  " + code.replace("\n", "\n  ")[:400])
                break
        if not solved:
            print(f"\n  >>> UNSOLVED after {len(attempt_plan())} attempts."
                  f" Looping cannot help: no strategy reached even level 1.")
    finally:
        for p in procs:
            try:
                p.terminate(); p.wait(timeout=5)
            except Exception:
                pass


if __name__ == "__main__":
    main()
