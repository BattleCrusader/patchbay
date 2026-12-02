#!/usr/bin/env python
"""Reproduce the user's loop through the real server path, then bisect the flags.

Starts PrismML-llama.cpp's llama-server with the user's exact command, POSTs a chat completion,
scores the reply for degenerate repetition, then re-runs with one flag removed at a time.
"""
import collections, json, os, signal, socket, subprocess, sys, time, urllib.request

SERVER = "/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server"
MODEL = "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-BF16-conv.gguf"
PORT = 8097
PROMPT = "write a python quicksort"
def base_flags(model=MODEL, temp="0.3"):
    return ["-t", "4", "-lm", "mmap", "--jinja", "--parallel", "1",
            "-m", model, "--n-gpu-layers", "all", "--ctx-size", "131072",
            "-kvu", "--temp", temp, "--flash-attn", "on"]


BASE_FLAGS = base_flags()
USER_EXTRA = ["--lazy-mode", "on", "--reasoning-effort", "max", "--reasoning", "on",
              "--reasoning-budget", "1024", "--spec-type", "ngram-cache", "--spec-draft-n-max", "3"]


def free(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port)); return True
        except OSError:
            return False


def start(extra, model=MODEL, temp="0.3", logpath="/tmp/prism-server.log"):
    log = open(logpath, "w")
    p = subprocess.Popen([SERVER, *base_flags(model, temp), *extra, "--port", str(PORT)],
                         stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        time.sleep(1)
        if p.poll() is not None:
            return p, False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return p, True
        except Exception:
            pass
    return p, False


def chat(prompt=PROMPT, n=400, temp=0.3):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "temperature": temp, "max_tokens": n, "stream": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def score(text, k=6):
    w = text.split()
    if len(w) < 2 * k:
        return dict(words=len(w), d4=1.0, gram="", cnt=0, pct=0.0, tail=0.0)
    g = [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]
    gram, cnt = collections.Counter(g).most_common(1)[0]
    w4 = [" ".join(w[i:i + 4]) for i in range(len(w) - 3)]
    tw = w[len(w) // 2:]
    tg = [" ".join(tw[i:i + k]) for i in range(max(0, len(tw) - k + 1))]
    tcnt = collections.Counter(tg).most_common(1)[0][1] if tg else 0
    return dict(words=len(w), d4=len(set(w4)) / len(w4), gram=gram, cnt=cnt,
                pct=100.0 * cnt * k / len(w), tail=100.0 * tcnt * k / max(1, len(tw)))


def trial(label, extra):
    if not free(PORT):
        print(f"{label}: port busy, skipping"); return None
    p, up = start(extra)
    try:
        if not up:
            print(f"{label}: SERVER FAILED TO START (see /tmp/prism-server.log)")
            return None
        t0 = time.time()
        d = chat()
        dt = time.time() - t0
        msg = d["choices"][0]["message"]
        text = (msg.get("content") or "")
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "")
        allt = reasoning + "\n" + text
        s = score(allt)
        loop = s["cnt"] >= 3 and s["tail"] > 25
        usage = d.get("usage", {})
        print(f"{label:26s} {'LOOP' if loop else 'ok  '} words={s['words']:3d} "
              f"d4={s['d4']:.2f} worst6 x{s['cnt']}={s['pct']:3.0f}% tail={s['tail']:3.0f}% "
              f"| {usage.get('completion_tokens','?')} tok in {dt:.1f}s")
        print(f"{'':26s} repeat={s['gram'][:64]!r}")
        if loop or s["cnt"] >= 3:
            print(f"{'':26s} tail={allt[-200:]!r}")
        return dict(loop=loop, score=s, reasoning_len=len(reasoning.split()))
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    rows = [
        ("A user's exact flags", USER_EXTRA),
        ("B no spec-type", ["--lazy-mode", "on", "--reasoning-effort", "max",
                            "--reasoning", "on", "--reasoning-budget", "1024"]),
        ("C no lazy-mode", ["--reasoning-effort", "max", "--reasoning", "on",
                            "--reasoning-budget", "1024",
                            "--spec-type", "ngram-cache", "--spec-draft-n-max", "3"]),
        ("D no reasoning flags", ["--lazy-mode", "on",
                                  "--spec-type", "ngram-cache", "--spec-draft-n-max", "3"]),
        ("E only spec-type", ["--spec-type", "ngram-cache", "--spec-draft-n-max", "3"]),
        ("F nothing extra", []),
    ]
    res = {}
    for label, extra in rows:
        r = trial(label, extra)
        res[label] = r
    print("\nsummary:", {k: (v["loop"] if v else "skip") for k, v in res.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
