#!/usr/bin/env python
"""Repeat the two most promising configs several times. One sample already misled me once."""
import signal, sys, time

from server_loop_probe import MODEL, PORT, USER_EXTRA, chat, free, start
from story_loop_probe import N, STORY, score

NO_SPEC = [f for f in USER_EXTRA if f not in ("--spec-type", "ngram-cache", "--spec-draft-n-max", "3")]
CONFIGS = {
    "baseline rp1.05": NO_SPEC + ["--repeat-penalty", "1.05"],
    "XTC 0.5":         NO_SPEC + ["--xtc-probability", "0.5", "--xtc-threshold", "0.1"],
    "XTC 0.5 + spec":  USER_EXTRA + ["--xtc-probability", "0.5", "--xtc-threshold", "0.1"],
}


def once(extra, log):
    p, up = start(extra, logpath=log)
    try:
        if not up:
            return None
        t0 = time.time()
        d = chat(prompt=STORY, n=N)
        dt = time.time() - t0
        m = d["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
        s = score(text)
        return s["d4"], s["cnt"], d["usage"].get("completion_tokens", 0) / dt
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    for label, extra in CONFIGS.items():
        d4s = []
        for i in range(3):
            for _ in range(30):
                if free(PORT):
                    break
                time.sleep(1)
            r = once(extra, f"/tmp/rep-{i}.log")
            if r is None:
                print(f"{label} run{i + 1}: SERVER FAILED"); continue
            d4, cnt, tps = r
            d4s.append(d4)
            print(f"{label:18s} run{i + 1}  d4={d4:.2f} worst6 x{cnt:3d}  {tps:.1f} tok/s")
        if d4s:
            print(f"{label:18s} MEAN d4 = {sum(d4s) / len(d4s):.2f}   min={min(d4s):.2f} max={max(d4s):.2f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
