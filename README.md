# PATCHBAY

A model harness: one resident base model, a bank of adapters, and a router that
connects each request to the right one. Named for what it is — a patch panel.
You don't reload instruments, you move the cable.

Everything in here was measured on an M1 / 16 GB, not assumed. Where a number
was produced by the harness itself, the command that reproduces it is given.

## The finding that shapes the design

Specialising per request is cheap **at the adapter**, expensive **at the model**.

| Unit | Size | Switch cost | Fit on 16 GB |
|---|---|---|---|
| LoRA adapter | 3.6 MB | ~0 ms | ~1000 |
| 0.87B Q4 model | 503 MB | 0.7–1.8 s | ~10 |
| 4B Q4 model | 2.6 GB | 1.1–5.1 s | 2–3 |

Measured: one server with two adapters boots in **1095 ms / 685 MB**; two servers
with one adapter each take **2082 ms / 1314 MB** — 47% less boot, 48% less RSS,
and per-request selection costs **+0.3 ms (0.1 sd)**, i.e. nothing.

Per-prompt *model* loading, the obvious design, is **5.6× slower** than one
resident model (98.9 s vs 17.7 s on the same 40-request workload). That result
is why this repo is about adapters, not model swapping.

## Quick start

```bash
.venv/bin/python poc/chat.py          # interactive, auto-routing on demand
make test                             # 12 contract checks, ~15 s
make slow                             # adapter-bank mechanism tests, ~3 min
```

In the REPL: `/auto`, `/adapter N`, `/scale 0.3`, `/blend 0:0.7 1:0.3`, `/temp 0`,
`/clear`, `/exit`. Greedy decoding (`/temp 0`) is the only setting measured as
stable for this model; it loops at ≥ 0.3.

## What is proven, and what is not

**Proven (measured, reproducible here):**

- Adapter bank: boot +0 ms and RSS +47 MB from 1 → 8 adapters; switching is free;
  no state bleed across 4 concurrent slots; new weights live after a 667 ms respawn.
- Structure-first routing: 40/40 correct when the prompt carries a language or
  schema hint.
- Oracle-guided repair: a near-miss (assembler error at line 5) is fixed on
  retry 2 by feeding the compiler's message back.
- MLX → PEFT → GGUF adapter conversion (`tools/mlx_lora_to_peft.py`), so adapters
  trained with MLX load into llama.cpp.

**Not proven, and the honest blocker:**

- No specialist in this repo beats the base model on its own slice. The two
  adapters here carry weights that score 0/20 on held-out tasks.
- Plan-then-implement and diagnose-then-revise do **not** help a 0.87B model:
  2/5 direct, 2/5 with a plan, 2/5 with plan + diagnosis at 3.4× the cost.
  The same five tasks at 4B, one shot: 5/5.
- Capability comes from the model, not the orchestration. The harness decides
  *which* model and *how* to verify; it cannot manufacture knowledge.

## Layout

```
poc/harness.py     registry, process pool, RSS watchdog, router, client
poc/chat.py        interactive REPL, oracles, bounded repair loop
poc/bench.py       scheduler policies (single / lru / per-prompt) + load curve
poc/mb_test.py     T1 scale, T2 switch cost, T3 isolation, T4 reload  (make slow)
poc/adapters.py    one server N adapters vs N servers
poc/cascade.py     verifier-gated escalation
poc/think.py       plan / implement / diagnose comparison
poc/retry_probe.py does retrying with variation ever find a solution
tools/verify.sh    the gate behind `make test`
tools/mlx_lora_to_peft.py   MLX adapter -> PEFT layout for convert_lora_to_gguf.py
```

## Safety

Every server is spawned with `nice -n 20` and monitored by an RSS watchdog that
kills the largest child above the ceiling. Peak observed with three models
resident: 4.0 GB, zero watchdog kills. The machine is not allowed to swap.
