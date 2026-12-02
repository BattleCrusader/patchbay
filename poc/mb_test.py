"""M-B: does the adapter bank actually hold up? Four tests.

T1 scale      : boot + serve with 1/2/4/8 adapters
T2 switch cost: paired A/B/A design, TTFT, vs same-adapter control (is the delta real?)
T3 isolation  : concurrent requests with different adapter ids must not bleed (-np 4)
T4 reload     : kill server, change an adapter file, respawn -> time to first token
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time
import urllib.request

BIN = "/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server"
BASE = "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-Q4_K_M.gguf"
SRC = "/Volumes/Backup/Development/small-ai/adapters/aarch64-v3.gguf"
BANK = "/Volumes/Backup/Development/small-ai/adapters/bank"
PORT = 8401
PROMPT = ("<|im_start|>system\nYou write AArch64 assembly.<|im_end|>\n"
          "<|im_start|>user\nReturn exit status 42.<|im_end|>\n<|im_start|>assistant\n")


def rss(pid):
    o = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                       text=True, timeout=5).stdout.strip()
    return round(int(o) / 1024) if o else 0


def boot(n_adapters, npar=1, port=PORT):
    ads = [os.path.join(BANK, f"a{i}.gguf") for i in range(n_adapters)]
    argv = [BIN, "-m", BASE, "--port", str(port), "-c", "1024", "-t", "4",
            "-np", str(npar), "--no-warmup"]
    if ads:
        argv += ["--lora", ",".join(ads), "--lora-init-without-apply"]
    t0 = time.perf_counter()
    p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         preexec_fn=lambda: os.nice(20))
    end = time.time() + 180
    while time.time() < end:
        if p.poll() is not None:
            raise RuntimeError(f"server died (n={n_adapters})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return p, (time.perf_counter() - t0) * 1000
        except Exception:
            time.sleep(0.01)
    p.kill()
    raise RuntimeError("no health")


def complete(port, ids, n=8):
    body = {"prompt": PROMPT, "n_predict": n, "temperature": 0, "stream": True,
            "cache_prompt": False}
    if ids is not None:
        body["lora"] = [{"id": i, "scale": 1.0} for i in ids]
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
    return ttft or 0, "".join(out)


def main():
    os.makedirs(BANK, exist_ok=True)
    V2 = "/Volumes/Backup/Development/small-ai/adapters/aarch64-v2.gguf"
    for i in range(8):
        dst = os.path.join(BANK, f"a{i}.gguf")
        want = V2 if i % 2 else SRC          # alternate two different adapters
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(want):
            shutil.copy(want, dst)
    res = {}
    procs = []

    # ---------------- T1 scale
    print("T1  scale: boot and serve with N adapters")
    rows = []
    for n in (0, 1, 2, 4, 8):
        p, ms = boot(n)
        procs.append(p)
        ids = [i % n for i in range(n)] if n else []
        lat = [complete(PORT, [i])[0] for i in range(min(n, 4))]
        print(f"   n={n:2d}  boot {ms:6.0f} ms  rss {rss(p.pid):4d} MB  "
              f"ttft {st.mean(lat) if lat else 0:5.0f} ms")
        rows.append({"n": n, "boot_ms": round(ms), "rss_mb": rss(p.pid),
                     "ttft_ms": round(st.mean(lat)) if lat else 0})
        p.terminate(); p.wait(); procs.clear()
    res["scale"] = rows
    boot8 = [r for r in rows if r["n"] == 8][0]
    boot1 = [r for r in rows if r["n"] == 1][0]
    print(f"   delta 1->8 adapters: boot {boot8['boot_ms']-boot1['boot_ms']:+d} ms, "
          f"rss {boot8['rss_mb']-boot1['rss_mb']:+d} MB")

    # ---------------- T2 switch cost (paired)
    print("\nT2  switch cost: paired A/B/A, TTFT, n=20")
    p, _ = boot(2)
    procs.append(p)
    complete(PORT, [0]); complete(PORT, [1])          # warm both
    same, diff = [], []
    for _ in range(20):
        a1 = complete(PORT, [0])[0]
        b = complete(PORT, [1])[0]
        a2 = complete(PORT, [0])[0]
        same.append(abs(a2 - a1))                     # same adapter, no switch
        diff.append(abs(b - a1))                      # different adapter, switch
    switch_delta = st.mean(diff) - st.mean(same)
    noise = st.stdev(same)
    print(f"   same-adapter repeat  mean {st.mean(same):6.1f} ms  sd {noise:5.1f}")
    print(f"   adapter switch       mean {st.mean(diff):6.1f} ms")
    print(f"   switch cost          {switch_delta:+6.1f} ms  "
          f"({abs(switch_delta)/max(noise,0.01):.1f} sd)  "
          f"{'REAL' if abs(switch_delta) > 2 * noise else 'INDISTINGUISHABLE FROM NOISE'}")
    res["switch"] = {"same_mean": round(st.mean(same), 1), "same_sd": round(noise, 1),
                     "diff_mean": round(st.mean(diff), 1),
                     "cost_ms": round(switch_delta, 1),
                     "signif_sd": round(abs(switch_delta) / max(noise, 0.01), 1)}
    p.terminate(); p.wait(); procs.clear()

    # ---------------- T3 isolation under -np 4
    print("\nT3  isolation: concurrent requests, distinct ids, -np 4")
    p, _ = boot(4, npar=4)
    procs.append(p)
    seq = {i: complete(PORT, [i], n=6)[1] for i in range(4)}
    jobs = [i % 4 for i in range(8)]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(lambda i: complete(PORT, [i], n=6)[1], jobs))
    bleed = sum(1 for j, o in zip(jobs, outs) if o.strip() != seq[j].strip())
    distinct = len({v.strip()[:24] for v in seq.values()})
    print(f"   sequential baselines distinct: {distinct}/4")
    print(f"   concurrent outputs matching their own baseline: {8-bleed}/8")
    if distinct < 2:
        print("   -> VACUOUS: adapters are indistinguishable, test proves nothing")
    elif bleed:
        print(f"   -> BLEED IN {bleed}/8")
    else:
        print("   -> NO BLEED")
    res["isolation"] = {"requests": 8, "mismatched": bleed,
                        "distinct_baselines": len({v.strip()[:20] for v in seq.values()})}
    p.terminate(); p.wait(); procs.clear()

    # ---------------- T4 reload after "learning"
    print("\nT4  reload: change an adapter file, respawn, time to first token")
    p, first_boot = boot(2)
    procs.append(p)
    before = complete(PORT, [0])[1]
    p.terminate(); p.wait(); procs.clear()
    # simulate a fresh training run landing on disk
    shutil.copy(os.path.join(BANK, "a0.gguf"), "/tmp/a0.bak")
    shutil.copy("/Volumes/Backup/Development/small-ai/adapters/aarch64-v2.gguf",
                os.path.join(BANK, "a0.gguf"))
    p, respawn = boot(2)
    procs.append(p)
    ttft_first = complete(PORT, [0])[0]
    after = complete(PORT, [0])[1]
    print(f"   respawn to healthy : {respawn:6.0f} ms")
    print(f"   first token after  : {ttft_first:6.0f} ms")
    live = before.strip() != after.strip()
    print(f"   before: {before[:44]!r}")
    print(f"   after : {after[:44]!r}")
    print(f"   new weights live: {'YES' if live else 'NO -- server served stale adapter'}")
    res["reload"] = {"respawn_ms": round(respawn), "first_token_ms": round(ttft_first),
                     "new_weights_live": live}
    p.terminate(); p.wait(); procs.clear()
    shutil.copy("/tmp/a0.bak", os.path.join(BANK, "a0.gguf"))

    for p in procs:
        try:
            p.terminate(); p.wait(timeout=5)
        except Exception:
            pass
    os.makedirs("/Volumes/Backup/Development/small-ai/poc/out", exist_ok=True)
    json.dump(res, open("/Volumes/Backup/Development/small-ai/poc/out/mb.json", "w"), indent=2)

    # ---- verdicts (make `make slow` a gate, not a diary)
    scale_ok = boot8["boot_ms"] - boot1["boot_ms"] < 500 and boot8["rss_mb"] - boot1["rss_mb"] < 300
    sw = res["switch"]
    switch_ok = abs(sw["cost_ms"]) < 50 and sw["signif_sd"] < 2
    iso = res["isolation"]
    iso_ok = iso["mismatched"] == 0 and iso["distinct_baselines"] >= 2
    rl = res["reload"]
    reload_ok = rl["new_weights_live"] and rl["respawn_ms"] < 5000

    print("\n=== M-B verdicts ===")
    for name, good, detail in (
        ("T1 scale  (8 adapters: boot +<500ms, rss +<300MB)", scale_ok,
         f"boot {boot8['boot_ms']-boot1['boot_ms']:+d} ms, rss {boot8['rss_mb']-boot1['rss_mb']:+d} MB"),
        ("T2 switch (cost <50ms and <2sd)", switch_ok,
         f"{sw['cost_ms']:+.1f} ms, {sw['signif_sd']:.1f} sd"),
        ("T3 isolate (0 bleed, >=2 distinct baselines)", iso_ok,
         f"{iso['mismatched']} mismatched, {iso['distinct_baselines']} distinct"),
        ("T4 reload  (new weights live, respawn <5s)", reload_ok,
         f"live={rl['new_weights_live']}, {rl['respawn_ms']} ms"),
    ):
        print(f"  {'PASS' if good else 'FAIL'}  {name}  [{detail}]")
    bad = sum(not x for x in (scale_ok, switch_ok, iso_ok, reload_ok))
    print(f"\nRESULT: {'PASSED' if not bad else f'FAILED ({bad})'}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
