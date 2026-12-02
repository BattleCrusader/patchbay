#!/usr/bin/env python
"""Why rp=1.05 fails, and what actually stops the long-form loop.

llama.cpp's classic repeat penalty only looks at the last --repeat-last-n tokens (default 64).
A paragraph-level loop repeats a span 100-300 tokens wide, so the default window never sees it.
These configs test that directly, plus DRY (built to penalise whole repeated sequences).
"""
import signal, subprocess, sys, time

from server_loop_probe import MODEL, PORT, USER_EXTRA, chat, free, start
from story_loop_probe import N, STORY, score

NO_SPEC = [f for f in USER_EXTRA if f not in ("--spec-type", "ngram-cache", "--spec-draft-n-max", "3")]


def run(label, extra):
    for _ in range(30):
        if free(PORT):
            break
        time.sleep(1)
    if not free(PORT):
        print(f"{label}: port busy"); return None
    log = "/tmp/sampler-" + label.split()[0].replace(".", "") + ".log"
    p, up = start(extra, logpath=log)
    try:
        if not up:
            print(f"{label}: SERVER FAILED ({log})"); return None
        t0 = time.time()
        d = chat(prompt=STORY, n=N)
        dt = time.time() - t0
        m = d["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
        s = score(text)
        loop = s["cnt"] >= 3 and (s["tail"] > 25 or s["pct"] > 20)
        tps = d["usage"].get("completion_tokens", 0) / dt
        print(f"{label:30s} {'LOOP ' if loop else 'clean'} d4={s['d4']:.2f} worst6 x{s['cnt']:3d} "
              f"{s['pct']:3.0f}% | {tps:.1f} tok/s")
        return loop
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    rows = [
        ("1 rp1.05 (window 64)", NO_SPEC + ["--repeat-penalty", "1.05"]),
        ("2 rp1.05 window=0", NO_SPEC + ["--repeat-penalty", "1.05", "--repeat-last-n", "0"]),
        ("3 DRY 0.8 full-window", NO_SPEC + ["--dry-multiplier", "0.8", "--dry-penalty-last-n", "0"]),
        ("4 XTC 0.5", NO_SPEC + ["--xtc-probability", "0.5", "--xtc-threshold", "0.1"]),
        ("5 rp1.05 w0 + DRY0.5", NO_SPEC + ["--repeat-penalty", "1.05", "--repeat-last-n", "0",
                                           "--dry-multiplier", "0.5", "--dry-penalty-last-n", "0"]),
    ]
    res = {label: run(label, extra) for label, extra in rows}
    print("\nsummary (True = still loops):")
    for k, v in res.items():
        print(f"  {k:30s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
