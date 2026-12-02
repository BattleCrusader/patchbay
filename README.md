# PATCHBAY

**Patch requests to specialists, not models.**

*Decoupling experts from the model.*

A local LLM harness: one resident base model, a bank of small adapters, and a
router that connects each request to the right one — then verifies the answer
against a real compiler or interpreter when one exists.

Named for what it is. A patchbay doesn't hold instruments; it decides which
signal reaches which input. Here the cables are 3.6 MB LoRA adapters, and
swapping one costs nothing.

> ## ⚠️ Proof of concept — not a daily driver
>
> This is **research scaffolding**, written to answer one question: *is
> adapter-level routing per request actually cheap?* It answers that, with
> numbers. It is not a product, not a library, and not something to build on yet.
>
> **Do not expect any of the following:** a config file (paths are edited in
> source), packaging or installation, a stable API, error handling for anything
> outside the measured paths, cross-platform support (macOS oracles only),
> multi-user or multi-session serving, tests for the REPL itself, or a specialist
> model that beats the base model.
>
> **Do expect:** hardcoded paths, one user, one box, a handful of adapters that
> mostly don't work, and a chat loop that is a demonstrator rather than a tool.
>
> The mechanisms are measured and the gate is real (`make test`, 12 checks). The
> rest is a prototype. Treat every number here as evidence about the *idea*, not
> as a claim about software you can depend on.

---

## Why this exists

A single model for everything forces a bad trade. Big enough to write correct
code, and it's slow and eats the machine. Small enough to be fast and cheap, and
it produces this on a request for Go:

~~~text
## Answer
```go
package main

import "fmt"
...
```

## Answer
```go
package main

import "fmt"
...
```
~~~

The same block, repeated until the token cap.

The obvious answer is "load a specialist per request". That is demand paging for
models, and it is the first thing this repo measures — and rejects. The
interesting version of the idea is one rung lower: **specialise the delta, not
the model.**

## The idea: three rungs

| Rung | Payload | Switch cost | Count | Reached when |
|---|---|---|---|---|
| 1. Prompt + schema + grammar | ~5 KB | ~0 ms | unlimited | most "skills" die here |
| 2. LoRA adapter | 3.6 MB | ~0 ms | ~1000 | the base has the substrate but the wrong behaviour |
| 3. Specialist model | 0.5–3 GB | 0.7–5 s | 2–10 | different vocabulary, or a genuinely different base |

Move up a rung only when the rung below **measurably** fails. The difference
between rung 1 and rung 3 is a factor of ~10⁶ in cost, and most of the time rung
1 is enough.

## What we're trying to achieve

**Goals**

- Serve many narrow tasks from one resident process on a 16 GB machine.
- Make routing decisions cheap and inspectable: structure before inference.
- Never claim an answer works without a mechanical check where one exists.
- Keep the machine alive — nothing here may drive the box into swap.

**Non-goals**

- Making a small model smart. The harness chooses *which* model and *how to
  verify*; it cannot manufacture knowledge. That is measured below, not asserted.
- Training. Adapters are produced elsewhere (`mlx_lm lora`); this repo consumes them.
- Serving at scale. One user, one box, honest numbers.

---

## Methodology

Each rule exists because breaking it produced a wrong conclusion in this repo.

**1. Oracle over opinion.** An answer is "correct" when the compiler, interpreter
or assembler says so. `verify PASS` means clang/Python/Go/nasm accepted it.

**2. Control first.** When a control task fails, suspect the harness before the
model. Four separate "model failures" turned out to be mine: an extractor that
didn't strip the `think` block, an oracle demanding exact stdout, a task with a
wrong expected value, and a runner that forgot to send an adapter.

**3. Greedy, and reproducible.** Every number here is temperature 0. Where
sampling was used, n ≥ 3 and the spread is reported.

**4. Report the failing case.** The one task that doesn't work is more
informative than the four that do, so it stays in the table.

**5. Mutation-test the gate.** A check that cannot fail is decoration. Each
contract in `tools/verify.sh` was broken on purpose and confirmed to fail before
being trusted.

**6. Measure the cost of the clever thing.** Every mechanism is scored on quality
*and* latency. A loop that adds 3.4× latency for +0 solves is a regression with
good manners.

---

## Architecture

```
                       ┌──────────────────────────────────────────┐
  request ───────────► │ router                                   │
  (text, file type,    │  structure hints → keyword → fallback    │
   schema, "using Go") │  output: skill, confidence, language     │
                       └───────────────┬──────────────────────────┘
                                       │
                       ┌───────────────▼──────────────────────────┐
                       │ scheduler / pool                         │
                       │  resident base model (loaded once)       │
                       │  adapter bank (N × 3.6 MB, scale/request)│
                       │  RSS watchdog, nice 20                   │
                       └───────────────┬──────────────────────────┘
                                       │
                       ┌───────────────▼──────────────────────────┐
                       │ llama-server (single process)            │
                       │  POST /completion  {"lora":[{id,scale}]} │
                       └───────────────┬──────────────────────────┘
                                       │
                       ┌───────────────▼──────────────────────────┐
                       │ oracle + bounded repair loop             │
                       │  clang / python3 / gofmt / nasm          │
                       │  fail → feed stderr back → retry ≤ 2     │
                       └──────────────────────────────────────────┘
```

| Component | Responsibility |
|---|---|
| `poc/harness.py` | registry, process pool, RSS watchdog, router, streaming client |
| `poc/chat.py` | REPL, per-language oracles, repair loop, degeneration guard |
| `poc/bench.py` | scheduler policies and the load-cost curve |
| `poc/mb_test.py` | the four adapter-bank mechanism tests (`make slow`) |
| `tools/mlx_lora_to_peft.py` | MLX adapter → PEFT layout, so `convert_lora_to_gguf.py` accepts it |

---

## How to use it

**Requirements:** macOS on Apple Silicon, `llama-server`, a GGUF base model, and
Python 3.12 in `.venv`. Compilers for whichever oracles you want: `clang`,
`python3`, `go`, `nasm`.

**Paths are configured at the top of the `poc/*.py` modules** — `BIN`
(`llama-server`), `BASE` (the GGUF), `BANK_DIR` (adapter directory). Point them
at your install.

```bash
# 1. make an MLX-trained adapter loadable by llama.cpp
#    (MLX stores A as (in,rank); the converter wants (rank,in))
.venv/bin/python tools/mlx_lora_to_peft.py adapters/aarch64-v3 adapters/peft-v3
python3 /path/to/llama.cpp/convert_lora_to_gguf.py adapters/peft-v3 \
    --base /path/to/hf-base --outfile adapters/aarch64-v3.gguf

# 2. chat
.venv/bin/python poc/chat.py

# 3. gates
make test     # 12 contract checks, ~15 s, no server
make slow     # adapter-bank mechanisms, ~3 min, spawns llama-server
```

### REPL commands

| Command | Effect |
|---|---|
| `/auto` | route each turn by structure/keyword; context resets when the target changes |
| `/adapter N` | pin one adapter (`/adapter none` to disable) |
| `/scale S` | scale the current selection — the domain-hijack dial |
| `/blend 0:0.7 1:0.3` | adapter arithmetic, two deltas at once |
| `/temp T` | sampling; refuses > 0 without `force` (this model loops at ≥ 0.3) |
| `/clear`, `/?`, `/exit` | reset context, help, quit |

---

## Benchmarks

All on M1, 16 GB, macOS. Reproduce with the command noted per table.

### Load cost — page cache is real, but it isn't the floor

`poc/bench.py --phase load`

| Model | Cold | Warm (page cache) | Speedup |
|---|---|---|---|
| 503 MB | 1831 ms | 678 ms | 2.7× |
| 1251 MB | 2773 ms | 819 ms | 3.4× |
| 2655 MB | 5083 ms | 1069 ms | 4.8× |

Decomposed: process spawn 85–270 ms, model setup inside llama.cpp ~600 ms, first
token 25 ms. **The residual is initialisation, not I/O** — caching alone cannot
get a swap below ~0.6 s. Only not restarting the process can.

### Scheduler policies — same 40-request workload, 5 classes

`poc/bench.py --phase policies`

| Policy | Wall | p50 | p99 | Peak RSS |
|---|---|---|---|---|
| per-prompt load | 98.9 s | 413 ms | 1082 ms | 2903 MB |
| LRU-1 | 65.8 s | 420 ms | 971 ms | 2463 MB |
| LRU-3 (all resident) | 46.3 s | 440 ms | 3635 ms | 4032 MB |
| **single resident** | **17.7 s** | 425 ms | **472 ms** | **1621 MB** |

Per-prompt model loading is **5.6× slower**. Median latency is flat across all
four — thrash shows up in wall time and p99, which is why p50 alone is a
misleading metric here. Note that a single model beat every pooled policy: the
pool costs ~2.6× and refunds it only if the specialists are actually better.

### Quality — does routing buy anything?

`poc/quality.py`, 8 prompts per class, mechanical oracle per class.

| Class | Routed model | General model |
|---|---|---|
| asm_arm64 | 3/8 | 3/8 |
| sql | 8/8 | 8/8 |
| python | 0/8 | 0/8 |
| explain | 5/8 | 7/8 |
| extract | 3/8 | 1/8 |
| **total** | **19/40** | **19/40** |

Delta **0**. Routing to models that aren't specialists buys nothing — the central
result this repo refuses to bury.

### Adapter bank — the mechanism that does work

`poc/adapters.py`, then `make slow` (T1–T4).

| Measurement | Result |
|---|---|
| one server, 2 adapters | 1095 ms boot, 685 MB RSS |
| two servers, 1 adapter each | 2082 ms, 1314 MB |
| **saving** | **−47% boot, −48% RSS** |
| T1 scale: 1 → 8 adapters | boot **+0 ms**, RSS **+47 MB** |
| T2 switch cost (paired A/B/A, n=20) | **+0.3 ms, 0.1 sd** — free |
| T3 isolation (`-np 4`, 8 concurrent) | **8/8** outputs unchanged, no bleed |
| T4 reload after new weights land | respawn **667 ms**, first token **87 ms**, live |

### Adapter scale — the domain-hijack dial

Asked for C, with an AArch64 adapter applied at varying scale:

| Scale | Output | Builds |
|---|---|---|
| 1.0 | AArch64 assembly | no |
| 0.7 | AArch64 assembly | no |
| **0.4** | **C** | **yes** — runs, prints `Hello, World!` |
| **0.2** | **C** | **yes** |

The threshold sits between 0.7 and 0.4. Above it the adapter's domain prior beats
the instruction; below it instruction-following wins and the adapter contributes
only style. **Routing errors are therefore catastrophic, not degrading** — a
misroute gives you the wrong language, not a worse answer.

### Repair loop — works on a near-miss, not on ignorance

- aarch64, assembler error at line 5 → **fixed on retry 2** by feeding the message back.
- NASM x86-64, no adapter: **5/5 strategies failed** — default prompt, x86
  directive, few-shot with a correct skeleton in-context, few-shot + anchor, and
  escalation to a 3× bigger model. All produced `//` and `@` noise.

### Thinking loops — measured, and they don't add capability

`poc/think.py`, 5 tasks, oracle = build + run + value in stdout.

| Strategy | Solved | Attempts | Time |
|---|---|---|---|
| one shot | 2/5 | 5 | 12 s |
| plan → implement | 2/5 | 6 | 24 s |
| plan → implement → diagnose → revise | 2/5 | 11 | 41 s |
| **4B model, one shot** | **5/5** | 5 | 60 s |

Scaffolding on a 0.87B buys nothing at 3.4× the cost. The same tasks at 4B pass
one-shot — including the one that made the small model loop.

### Cascade — fails when the escalation target is worse

`poc/cascade.py`, 12 extraction prompts, JSON oracle.

| Strategy | Solved | Mean latency |
|---|---|---|
| always tier-1 (0.5B) | 8/12 | 1275 ms |
| always tier-2 (4B) | 2/12 | — |
| cascade | 8/12 | 3104 ms |

The verifier correctly identified the 4 failures; the escalation target couldn't
fix any of them. A cascade is `P(fail) × (quality gain − cost)`, and here the gain
was negative.

### Prefill economics — measured but not implementable

A 1580-token prompt costs ~1.22 ms/token to prefill. Three answers sharing that
context: 6629 ms sequentially vs 2782 ms with a shared prefill (**58% saving**).
llama.cpp cannot fork a KV cache across processes, so this stays a number, not a
feature.

---

## Pros

- **Adapter switching is genuinely free** (+0.3 ms, inside the noise of repeating
  the same request). A thousand skills cost 4 GB and no latency.
- **Boot and memory roughly halve** versus process-per-skill: −47% / −48%.
- **Structure-first routing is exact when the request carries a hint** — 40/40 on
  file type, schema, or "using X". No classifier, no error rate, no model call.
- **Honest failure.** Degenerate streams abort at ~36 tokens with a reason, not
  200 lines of `.text`.
- **Oracle-gated repair.** A near-miss gets fixed; a wrong-language answer gets
  reported rather than retried forever.
- **Survives its own experiments.** Every mechanism has a table here, including
  the ones that lost.

## Cons

- **The payload problem is unsolved.** No adapter in this repo beats the base
  model on held-out tasks (0/20). The harness is proven; the specialists are not.
- **Model-level routing is a trap** on this hardware: 5.6× slower per-prompt, and
  a pool of three costs 2.6× the wall time of one model.
- **Scale is a cliff, not a dial.** 0.7 hijacks the format, 0.4 doesn't. Reaching
  for `scale=1.0` on a low-confidence route is how you get assembly when you asked
  for Python.
- **Paths are hardcoded** per machine (`BIN`, `BASE`, `BANK_DIR`). No config file.
- **One user, one box.** No cross-session batching, no concurrency beyond `-np 4`,
  no queue depth.
- **Oracles are macOS-specific** as written (`clang -arch arm64`, `nasm -f macho64`).
- **The guard is heuristic.** It catches repetition; it cannot tell you an answer
  is wrong when the text looks fine.

---

## Results that shaped the design

Four experiments decided the architecture, and three were negative.

1. **Model swapping lost to adapters** — 5.6× slower per-prompt, 2.6× slower as a pool.
2. **Pooling lost to a single model** on a mixed workload, because the routed-to
   models weren't better.
3. **Cascading lost** because the escalation targets were worse on the target task.
4. **Planning and diagnosis loops lost** at 0.87B — capability comes from the
   model, not the orchestration.

What won was the smallest unit of specialisation, which is also the cheapest to
build and the easiest to test.

## Open problems

1. **Producing a specialist that works.** Everything else is downstream of this.
2. **Bank behaviour at 100+ adapters.** Growth is ~7 MB each; only 8 were measured.
3. **Concurrency beyond 4 slots**, and queueing under mixed load.
4. **Confidence-gated scale** — a low-confidence route should probably run at
   0.2–0.4, not 1.0.
5. **A config file**, so `BIN` / `BASE` / `BANK_DIR` stop being source edits.

---

## Layout

```
poc/harness.py      registry, pool, watchdog, router, streaming client
poc/chat.py         REPL, oracles, repair loop, degeneration guard
poc/bench.py        scheduler policies + load curve
poc/mb_test.py      T1 scale / T2 switch / T3 isolation / T4 reload
poc/adapters.py     one server N adapters vs N servers
poc/cascade.py      verifier-gated escalation
poc/think.py        plan / implement / diagnose comparison
poc/retry_probe.py  does retrying with variation ever succeed
tools/verify.sh     the gate behind `make test` (12 checks)
tools/mlx_lora_to_peft.py  MLX adapter -> PEFT layout
```

## Safety

Every server is spawned with `nice -n 20` and supervised by an RSS watchdog that
kills the largest child above the ceiling. Peak observed with three models
resident: **4.0 GB, zero kills**. The machine is never allowed to swap.

## Licence

MIT — see [LICENSE](LICENSE). The aarch64 corpus tooling assumes locally-owned
source material (a purchased book and a public repository); no corpus text is
committed.
