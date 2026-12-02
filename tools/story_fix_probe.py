#!/usr/bin/env python
"""Which change actually stops the story loop?

Baseline (already reproduced): the Base GGUF with the user's exact flags loops on a 1000-word
story request, d4 ~0.3, tail repetition 20-50%. This isolates the fix.
"""
import signal, subprocess, sys, time

from server_loop_probe import MODEL, PORT, USER_EXTRA, chat, free, start
from story_loop_probe import N, STORY, score

INSTR = "/Volumes/Backup/lmstudio/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-BF16.gguf"


def run(label, extra, model=MODEL, temp="0.3", requests=1):
    # wait for the previous server to release the port (SIGTERM is not instant)
    for _ in range(30):
        if free(PORT):
            break
        time.sleep(1)
    if not free(PORT):
        print(f"{label}: port still busy"); return None
    logpath = "/tmp/prism-server-" + label.split()[0].replace(".", "") + ".log"
    p, up = start(extra, model=model, temp=temp, logpath=logpath)
    try:
        if not up:
            print(f"{label}: SERVER FAILED (see {logpath})"); return None
        out = []
        for _ in range(requests):
            t0 = time.time()
            d = chat(prompt=STORY, n=N)
            dt = time.time() - t0
            m = d["choices"][0]["message"]
            text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
            s = score(text)
            loop = s["cnt"] >= 3 and (s["tail"] > 25 or s["pct"] > 20)
            print(f"{label:24s} {'LOOP' if loop else 'clean'} words={s['words']:4d} d4={s['d4']:.2f} "
                  f"worst6 x{s['cnt']:2d} {s['pct']:3.0f}% tail={s['tail']:3.0f}% | "
                  f"{d['usage'].get('completion_tokens','?')} tok / {dt:.0f}s")
            if loop:
                print(f"{'':24s} {s['gram'][:70]!r}")
            out.append(loop)
        return any(out)
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    no_spec = [f for f in USER_EXTRA if f not in ("--spec-type", "ngram-cache", "--spec-draft-n-max", "3")]
    rp = USER_EXTRA + ["--repeat-penalty", "1.15"]
    res = {}
    res["instruct model"] = run("1 instruct model", USER_EXTRA, model=INSTR)
    res["base temp 0.8"] = run("2 base temp 0.8", USER_EXTRA, temp="0.8")
    res["base + rp1.15"] = run("3 base + repeat-pen 1.15", rp)
    res["base no spec"] = run("4 base no spec", no_spec)
    res["instr + no spec"] = run("5 instruct no spec", no_spec, model=INSTR)
    print("\nsummary (True = still loops):", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
