"""Mechanism (a): verifier-gated cascade. Cheap tier first, escalate only on failure.

Oracle for `extract`: the reply must contain a JSON object with >=1 key.
Compares: always-tier1, always-tier2, cascade.
"""
from __future__ import annotations

import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import ModelPool, build_prompt, complete

TIER1 = "qwen08"   # 503 MB, fast
TIER2 = "qwen4b"   # 2655 MB, slow
N = 64

PROMPTS = [
    "extract name and date from: Invoice for Bob Smith, 2026-03-04",
    "return json for the invoice fields: total 42.50 AUD, due 2026-04-01",
    "parse the address into fields: 12 Kent St, Sydney NSW 2000",
    "extract emails from: ping a@b.com or c@d.org today",
    "return json schema for a user with name and age",
    "parse the csv row: 7,alpha,2026-01-02,99.9",
    "extract amounts and currencies: 12.50 USD and 900 JPY",
    "return json with the counts: 3 apples, 5 pears",
    "extract city and postcode from: Melbourne 3000",
    "return json for: order 8812 shipped 2026-02-11",
    "extract the version string from: llama.cpp b4821",
    "parse the log line into fields: 2026-03-01 ERROR disk full",
]


def verify(text: str) -> bool:
    body = text
    m = re.search(r"```[a-zA-Z0-9]*\n(.*?)```", text, re.S)
    if m:
        body = m.group(1)
    m2 = re.search(r"\{.*\}", body, re.S)
    if not m2:
        return False
    try:
        obj = json.loads(m2.group(0))
    except Exception:
        return False
    return isinstance(obj, (dict, list)) and len(obj) > 0


def run(pool, model, prompt):
    h = pool.load(model)
    _, ms, out = complete(h.spec.port, build_prompt("extract", prompt), n_predict=N)
    return verify(out), ms, out


def main():
    pool = ModelPool(limit_mb=5200)
    rows = []
    try:
        for p in PROMPTS:
            ok1, ms1, _ = run(pool, TIER1, p)
            ok2, ms2, _ = run(pool, TIER2, p)          # cost baseline, always-tier2
            if ok1:
                casc_ok, casc_ms = True, ms1
            else:
                e_ok, e_ms, _ = run(pool, TIER2, p)
                casc_ok, casc_ms = e_ok, ms1 + e_ms
            rows.append({"prompt": p[:40], "t1": ok1, "t2": ok2, "cascade": casc_ok,
                         "ms_t1": round(ms1), "ms_cascade": round(casc_ms)})
            print(f"  t1 {'PASS' if ok1 else 'fail'}  t2 {'PASS' if ok2 else 'fail'}  "
                  f"casc {'PASS' if casc_ok else 'fail'}  "
                  f"t1 {ms1:5.0f}ms  cascade {casc_ms:5.0f}ms   {p[:38]}")
    finally:
        pool.close()

    t1 = sum(r["t1"] for r in rows)
    t2 = sum(r["t2"] for r in rows)
    ca = sum(r["cascade"] for r in rows)
    esc = sum(1 for r in rows if not r["t1"])
    ms_casc = st.mean(r["ms_cascade"] for r in rows)
    ms_t1 = st.mean(r["ms_t1"] for r in rows)
    print(f"\n  always-tier1  {t1}/{len(rows)}   mean {ms_t1:5.0f} ms")
    print(f"  always-tier2  {t2}/{len(rows)}   (cost baseline)")
    print(f"  cascade       {ca}/{len(rows)}   mean {ms_casc:5.0f} ms   escalations {esc}/{len(rows)}"
          f"  ({100*esc/len(rows):.0f}%)")
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "out", "cascade.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
