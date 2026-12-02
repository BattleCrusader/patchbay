"""Mechanism (b): one server, N adapters, per-request selection. Does it beat the 0.7s floor?

Compares:
  A. base alone                     (0 adapters)
  B. base + 1 adapter               (1 adapter)
  C. base + 2 adapters              (2 adapters, --lora-init-without-apply)
  D. two servers, one adapter each   (the routing alternative)
and measures per-request adapter switching latency + RSS.
"""
from __future__ import annotations

import json
import os
import statistics as st
import subprocess
import time
import urllib.request

BIN = "/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server"
BASE = "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-Q4_K_M.gguf"
A1 = "/Volumes/Backup/Development/small-ai/adapters/aarch64-v3.gguf"
A2 = "/Volumes/Backup/Development/small-ai/adapters/aarch64-v2.gguf"
PORT = 8301
PROMPT = ("<|im_start|>system\nYou write AArch64 assembly.<|im_end|>\n"
          "<|im_start|>user\nReturn exit status 42.<|im_end|>\n<|im_start|>assistant\n")


def rss(pid):
    try:
        o = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                           text=True, timeout=5).stdout.strip()
        return int(o) / 1024 if o else 0
    except Exception:
        return 0


def boot(port, adapters, apply_first=False, ctx=1024):
    argv = [BIN, "-m", BASE, "--port", str(port), "-c", str(ctx), "-t", "4", "-np", "1",
            "--no-warmup"]
    if adapters:
        argv += ["--lora", ",".join(adapters)]
        if not apply_first:
            argv.append("--lora-init-without-apply")
    t0 = time.perf_counter()
    p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         preexec_fn=lambda: os.nice(20))
    end = time.time() + 120
    while time.time() < end:
        if p.poll() is not None:
            raise RuntimeError("server died")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return p, (time.perf_counter() - t0) * 1000
        except Exception:
            time.sleep(0.01)
    p.kill()
    raise RuntimeError("no health")


def complete(port, lora=None, n=8, prompt=PROMPT):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0, "stream": True,
            "cache_prompt": False}
    if lora is not None:
        body["lora"] = lora
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, out = None, []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            pl = line[5:].strip()
            if pl == b"[DONE]":
                break
            try:
                d = json.loads(pl)
            except Exception:
                continue
            if d.get("content"):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                out.append(d["content"])
            if d.get("stop"):
                break
    return ttft or 0, (time.perf_counter() - t0) * 1000, "".join(out)


def main():
    res = {}
    procs = []
    try:
        # A/B/C: boot cost with 0, 1, 2 adapters
        for label, ads in (("base", []), ("base+1", [A1]), ("base+2", [A1, A2])):
            p, ms = boot(PORT, ads)
            procs.append(p)
            res[label] = {"boot_ms": round(ms), "rss_mb": round(rss(p.pid))}
            print(f"  {label:7s} boot {ms:6.0f} ms   rss {rss(p.pid):5.0f} MB")
            p.terminate(); p.wait()
        procs.clear()

        # C2: switching cost with both adapters loaded, none applied
        p, ms = boot(PORT, [A1, A2])
        procs.append(p)
        base_out = complete(PORT, lora=[])[2]
        a0 = complete(PORT, lora=[{"id": 0, "scale": 1.0}])[2]
        a1 = complete(PORT, lora=[{"id": 1, "scale": 1.0}])[2]
        both = complete(PORT, lora=[{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}])[2]
        print("\n  adapter actually changes output:",
              "YES" if (a0.strip() != base_out.strip()) else "NO  <-- adapter ignored!")
        print("  A0 != A1:", "YES" if a0.strip() != a1.strip() else "NO")
        print(f"  base : {base_out[:60]!r}")
        print(f"  ad 0 : {a0[:60]!r}")
        print(f"  ad 1 : {a1[:60]!r}")

        # switching latency: alternate ids, 12 requests
        lat = {"none": [], "id0": [], "id1": [], "mix": []}
        for i in range(4):
            lat["none"].append(complete(PORT, lora=[])[1])
            lat["id0"].append(complete(PORT, lora=[{"id": 0, "scale": 1.0}])[1])
            lat["id1"].append(complete(PORT, lora=[{"id": 1, "scale": 1.0}])[1])
            lat["mix"].append(complete(PORT, lora=[{"id": i % 2, "scale": 1.0}])[1])
        print("\n  per-request switch latency (total ms, n=4):")
        for k, v in lat.items():
            print(f"    {k:5s} mean {st.mean(v):6.0f}  min {min(v):6.0f}  max {max(v):6.0f}")
        res["switch"] = {k: {"mean_ms": round(st.mean(v)), "max_ms": round(max(v))}
                         for k, v in lat.items()}
        res["adapters_change_output"] = a0.strip() != base_out.strip()
        res["single_server_rss_mb"] = round(rss(p.pid))
        p.terminate(); p.wait(); procs.clear()

        # D: two servers, one adapter each
        t0 = time.perf_counter()
        p1, m1 = boot(8311, [A1], apply_first=True)
        p2, m2 = boot(8312, [A2], apply_first=True)
        both_ms = (time.perf_counter() - t0) * 1000
        procs += [p1, p2]
        r1, r2 = rss(p1.pid), rss(p2.pid)
        print(f"\n  two servers (one adapter each): boot {both_ms:6.0f} ms  "
              f"rss {r1 + r2:5.0f} MB  ({m1:.0f} + {m2:.0f} sequential)")
        res["two_server"] = {"boot_ms": round(both_ms), "rss_mb": round(r1 + r2)}
        res["single_server_boot_ms"] = round(ms)
        print(f"\n  single server (2 adapters): boot {ms:.0f} ms  rss {res['single_server_rss_mb']} MB")
        print(f"  saving: boot {100 * (1 - (ms if False else res['single_server_boot_ms']) / both_ms):.0f}%  "
              f"rss {100 * (1 - res['single_server_rss_mb'] / (r1 + r2)):.0f}%")
    finally:
        for p in procs:
            try:
                p.terminate(); p.wait(timeout=5)
            except Exception:
                pass
    with open("/Volumes/Backup/Development/small-ai/poc/out/adapters.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
