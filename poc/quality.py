"""Does routing buy quality? Cheap per-class oracle, assigned model vs general."""
from __future__ import annotations

import ast
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import WORKLOAD
from harness import ModelPool, REGISTRY, build_prompt, complete


def score(skill: str, text: str) -> float:
    """1.0 = passes a mechanical check for that skill, 0.0 = no."""
    t = text.strip()
    body = t
    m = re.search(r"```[a-zA-Z0-9]*\n(.*?)```", t, re.S)
    if m:
        body = m.group(1)
    if skill == "python":
        for cand in (body, t):
            try:
                ast.parse(cand)
                return 1.0
            except Exception:
                continue
        return 0.0
    if skill == "sql":
        return 1.0 if re.search(r"\b(SELECT|CREATE|INSERT|UPDATE|WITH)\b", body, re.I) else 0.0
    if skill == "asm_arm64":
        return 1.0 if re.search(r"\b(mov|ldr|str|stp|ldp|add|svc|bl|ret)\b", body, re.I) else 0.0
    if skill == "extract":
        m2 = re.search(r"\{.*\}", body, re.S)
        if not m2:
            return 0.0
        try:
            json.loads(m2.group(0))
            return 1.0
        except Exception:
            return 0.0
    if skill == "explain":
        return 1.0 if len(t) > 80 and "```" not in t else 0.0
    return 0.0


def main():
    pool = ModelPool(limit_mb=5200)
    general = REGISTRY["general"]
    rows = []
    try:
        for skill, prompts in WORKLOAD.items():
            assigned = REGISTRY["skills"][skill]["model"]
            res = {}
            for label, model in (("assigned", assigned), ("general", general)):
                h = pool.load(model)
                hits = 0
                for p in prompts:
                    _, _, out = complete(h.spec.port, build_prompt(skill, p), n_predict=64)
                    hits += int(score(skill, out))
                    h.used += 1
                res[label] = (hits, len(prompts))
                if label == "assigned" and model != general:
                    pool.evict(model)
            a, g = res["assigned"], res["general"]
            rows.append({"skill": skill, "assigned_model": assigned,
                         "assigned": f"{a[0]}/{a[1]}", "general": f"{g[0]}/{g[1]}",
                         "delta": int(a[0] - g[0])})
            print(f"  {skill:11s} assigned {assigned:7s} {a[0]}/{a[1]}   "
                  f"general {general:7s} {g[0]}/{g[1]}   delta {a[0]-g[0]:+d}")
    finally:
        pool.close()
    tot_a = sum(int(r["assigned"].split("/")[0]) for r in rows)
    tot_g = sum(int(r["general"].split("/")[0]) for r in rows)
    n = sum(len(v) for v in WORKLOAD.values())
    print(f"\n  TOTAL assigned {tot_a}/{n}   general {tot_g}/{n}   delta {tot_a-tot_g:+d}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "quality.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
