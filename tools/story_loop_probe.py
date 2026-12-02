#!/usr/bin/env python
"""Reproduce the reported TG loop with the user's own recipe: ask for a 1000-word story.

Runs three trials through the real server path:
  A  user's exact flags, one long request
  B  same request with --spec-type none        (isolates the ngram-cache drafter)
  C  user's exact flags, two requests in a row  (isolates context accumulation)
"""
import collections, signal, subprocess, sys, time

from server_loop_probe import (USER_EXTRA, chat, free, start, PORT)

STORY = "Write a story about a lighthouse keeper that is exactly 1000 words long."
N = 1800


def score(text, k=6):
    w = text.split()
    if len(w) < 2 * k:
        return dict(words=len(w), d4=1.0, gram="", cnt=0, pct=0.0, tail=0.0, first=0)
    grams = [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]
    counts = collections.Counter(grams)
    gram, cnt = counts.most_common(1)[0]
    w4 = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    tw = w[len(w) // 2:]
    tg = [" ".join(tw[i:i + k]) for i in range(max(0, len(tw) - k + 1))]
    tcnt = collections.Counter(tg).most_common(1)[0][1] if tg else 0
    first = next(i for i, g in enumerate(grams) if g == gram)
    return dict(words=len(w), d4=len(set(w4)) / len(w4), gram=gram, cnt=cnt,
                pct=100.0 * cnt * k / len(w), tail=100.0 * tcnt * k / max(1, len(tw)),
                first=first)


def report(label, text, dt, usage):
    s = score(text)
    loop = s["cnt"] >= 3 and (s["tail"] > 25 or s["pct"] > 20)
    print(f"{label:22s} {'LOOP' if loop else 'ok  '} words={s['words']:4d} d4={s['d4']:.2f} "
          f"worst6 x{s['cnt']:2d} {s['pct']:4.0f}% tail={s['tail']:3.0f}% "
          f"first@{s['first']} | {usage.get('completion_tokens','?')} tok / {dt:.0f}s")
    print(f"{'':22s} repeat={s['gram'][:70]!r}")
    if loop:
        idx = text.find(s["gram"])
        print(f"{'':22s} at: {text[max(0,idx-120):idx+200]!r}")
    return loop


def trial(label, extra, requests=1):
    if not free(PORT):
        print(f"{label}: port busy"); return None
    p, up = start(extra)
    try:
        if not up:
            print(f"{label}: SERVER FAILED (see /tmp/prism-server.log)"); return None
        loops = []
        for i in range(requests):
            t0 = time.time()
            d = chat(prompt=STORY, n=N)
            dt = time.time() - t0
            m = d["choices"][0]["message"]
            text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
            loops.append(report(f"{label} req{i + 1}", text, dt, d.get("usage", {})))
        return any(loops)
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    no_spec = [f for f in USER_EXTRA if f not in ("--spec-type", "ngram-cache", "--spec-draft-n-max", "3")]
    res = {}
    res["A exact flags"] = trial("A exact flags", USER_EXTRA)
    res["B no spec"] = trial("B no spec", no_spec)
    res["C two requests"] = trial("C two requests", USER_EXTRA, requests=2)
    print("\nsummary:", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
