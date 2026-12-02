"""POC benchmark: load-cost curve (M1/M2) + scheduler policy comparison (M6)."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as st
import time

from harness import ModelPool, REGISTRY, build_prompt, complete, route

HERE = os.path.dirname(os.path.abspath(__file__))

WORKLOAD = {
    "asm_arm64": [
        "Write aarch64 assembly that returns 42",
        "Show arm64 assembly to sum an array",
        "Translate this assembly: ldr x0, [x1]",
        "Write stp/ldp prologue for arm64",
        "assembly: move 5 into register x0",
        "Give an arm64 svc syscall example",
        "Write aarch64 loop counting to 10",
        "Decode the mnemonic stp in arm64",
    ],
    "sql": [
        "Write SQL to select all users",
        "Create table for orders with status",
        "sql: join users and orders",
        "Write a postgres query counting rows",
        "select top 10 rows by revenue",
        "SQL table design for a blog",
        "create table invoices with due date",
        "postgres query to find duplicates",
    ],
    "python": [
        "Write python to read a file",
        "def a function that reverses a list",
        "python dataclass for a point",
        "pytest for a sort function",
        "python asyncio gather example",
        "Write python logging setup",
        "def parse csv with python",
        "python type hints for a dict",
    ],
    "explain": [
        "explain how mmap works",
        "why does the page cache grow",
        "what is a KV cache",
        "how does speculative decoding work",
        "difference between mmap and read",
        "explain copy on write",
        "why does fsync cost so much",
        "how does a page fault resolve",
    ],
    "extract": [
        "extract name and date from this text",
        "return json for the invoice fields",
        "parse the address into fields",
        "extract emails from the log",
        "return json schema for a user",
        "parse the csv row",
        "extract amounts and currencies",
        "return json with the counts",
    ],
}


def phase_load():
    """M1/M2: cold load vs page-cache-warm load, per model size."""
    print("=== M1/M2  load cost: cold vs warm (page cache) ===")
    pool = ModelPool(limit_mb=5200)
    rows = []
    try:
        for name in ("qwen08", "qwen2b", "qwen4b"):
            path = pool.specs[name].path
            size_mb = os.path.getsize(path) / 1048576
            h = pool.load(name)                      # cold: first touch this session
            cold = h.load_ms
            pool.evict(name)
            time.sleep(0.3)
            h = pool.load(name)                      # warm: pages still in buffer cache
            warm = h.load_ms
            pool.evict(name)
            rows.append({"model": name, "size_mb": round(size_mb),
                         "cold_ms": round(cold), "warm_ms": round(warm),
                         "speedup": round(cold / warm, 1) if warm else 0})
            print(f"  {name:8s} {size_mb:6.0f} MB  cold {cold:7.0f} ms   warm {warm:6.0f} ms"
                  f"   {cold/warm if warm else 0:.1f}x")
    finally:
        pool.close()
    return rows


def build_workload(seed=7, passes=1):
    items = []
    for skill, prompts in WORKLOAD.items():
        for p in prompts:
            hint = skill if random.Random(hash(p) & 0xFFFF).random() < 0.6 else None
            items.append({"skill": skill, "text": p, "hint": hint})
    rng = random.Random(seed)
    for _ in range(passes):
        rng.shuffle(items)
    return items


def run_policy(policy: str, items, pool: ModelPool, ctx: int = 1024):
    lat, ttft, loads, swaps = [], [], 0, 0
    cur = None
    resident: dict[str, float] = {}
    t0 = time.perf_counter()
    routed_wrong = 0

    for it in items:
        skill, conf, how = route(it["text"], it["hint"])
        if skill != it["skill"]:
            routed_wrong += 1
        model = REGISTRY["skills"].get(skill, {}).get("model", REGISTRY["general"])

        if policy == "single":
            model = REGISTRY["general"]
            if "qwen2b" not in pool.resident:
                pool.load("qwen2b"); loads += 1
        elif policy == "per_prompt":
            pool.evict_all()
            pool.load(model); loads += 1; swaps += 1
        elif policy == "lru1":
            if cur != model:
                pool.evict_all(); pool.load(model); loads += 1; swaps += 1; cur = model
        elif policy == "lru3":
            if model not in pool.resident:
                pool.load(model); loads += 1; swaps += 1
            cur = model

        h = pool.resident.get(model)
        port = h.spec.port if h else pool.specs[model].port
        h.used += 1
        t, tot, _ = complete(port, build_prompt(skill, it["text"]), n_predict=8)
        lat.append(tot)
        if t > 0:
            ttft.append(t)
        if policy == "per_prompt":
            pool.evict_all(); cur = None

    wall = time.perf_counter() - t0
    pool.evict_all()
    p = lambda xs, q: sorted(xs)[min(len(xs) - 1, int(len(xs) * q))] if xs else 0
    return {
        "policy": policy,
        "requests": len(items),
        "wall_s": round(wall, 1),
        "mean_ms": round(st.mean(lat)) if lat else 0,
        "p50_ms": round(p(lat, 0.50)),
        "p99_ms": round(p(lat, 0.99)),
        "ttft_mean_ms": round(st.mean(ttft)) if ttft else 0,
        "loads": loads,
        "swaps": swaps,
        "routed_wrong": routed_wrong,
        "peak_rss_mb": round(pool.wd.peak_mb),
        "watchdog_kills": pool.wd.kills,
    }


def phase_policies():
    print("\n=== M4  routing accuracy (structure hint 60% / keywords 40%) ===")
    items = build_workload(passes=1)
    wrong = sum(1 for it in items if route(it["text"], it["hint"])[0] != it["skill"])
    print(f"  {len(items)-wrong}/{len(items)} correct  ({100*(len(items)-wrong)/len(items):.0f}%)")
    print("\n=== M6  scheduler policies (same shuffled workload) ===")
    out = []
    for policy in ("per_prompt", "lru1", "single", "lru3"):
        pool = ModelPool(limit_mb=5200)
        try:
            r = run_policy(policy, build_workload(passes=1), pool)
        finally:
            pool.close()
        out.append(r)
        print(f"  {policy:11s} wall {r['wall_s']:6.1f}s  p50 {r['p50_ms']:5d}ms  "
              f"p99 {r['p99_ms']:5d}ms  ttft {r['ttft_mean_ms']:5d}ms  "
              f"loads {r['loads']:3d}  peak {r['peak_rss_mb']:5d}MB  kills {r['watchdog_kills']}")
    return {"routing_wrong": wrong, "policies": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "load", "policies"])
    a = ap.parse_args()
    res = {}
    if a.phase in ("all", "load"):
        res["load"] = phase_load()
    if a.phase in ("all", "policies"):
        res["policies"] = phase_policies()
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    with open(os.path.join(HERE, "out", "poc_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\nwrote poc/out/poc_results.json")
