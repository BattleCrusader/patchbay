#!/usr/bin/env python
"""Interactive chat with the aarch64 adapter — and every answer is checked by the assembler.

`mlx_lm chat` works, but it only shows text. This REPL runs each reply through the three-level
oracle and prints the verdict, so a confident-looking program that does not assemble is caught
immediately instead of being mistaken for an answer.

Usage:
    .venv/bin/python tools/aarch64_chat.py                      # uses adapters/aarch64-v3
    .venv/bin/python tools/aarch64_chat.py --adapter none       # base model only
    .venv/bin/python tools/aarch64_chat.py --model <dir> --adapter <dir>

Commands: /exit  /help  /raw (show unparsed reply)  /verify <n> (re-check last reply)
"""
import argparse, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aarch64_eval import extract_asm
from aarch64_run import check

DEFAULT_MODEL = "/Volumes/Backup/lmstudio/models/Qwen"
DEFAULT_ADAPTER = "adapters/aarch64-v3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="'none' to skip the adapter")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    adapter = None if a.adapter.lower() in ("none", "") else a.adapter
    print(f"loading {a.model}" + (f" + {adapter}" if adapter else " (no adapter)") + " ...")
    model, tok = load(a.model, adapter_path=adapter)
    sampler = make_sampler(temp=a.temp)
    print("ready. describe an aarch64 program; each reply is assembled, linked and run.")
    print("/exit to quit, /help for commands.\n")

    history, last = [], None
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print("  /exit   quit\n  /raw    print the previous reply unparsed\n"
                  "  /verify re-run the oracle on the previous program")
            continue
        if line == "/raw":
            print(last or "(nothing yet)")
            continue
        if line == "/verify" and last:
            src = extract_asm(last)
            r = check(src)
            print(f"  level {r['level']}  ok={r['ok']}  rc={r.get('rc')}  "
                  f"{r.get('detail', '')}")
            continue

        history.append({"role": "user", "content": line})
        prompt = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        reply = generate(model, tok, prompt=tok.encode(prompt), max_tokens=a.max_tokens,
                         sampler=sampler, verbose=False)
        history.append({"role": "assistant", "content": reply})
        last = reply

        src = extract_asm(reply)
        r = check(src)
        verdict = {2: "RUNS", 1: "assembles, does not link", 0: "does not assemble"}[r["level"]]
        print(f"\n--- {verdict} ---")
        print(src.rstrip() or "(no assembly in reply)")
        if r["level"] == 2:
            print(f"--- exit {r.get('rc')}  stdout={r.get('stdout')!r}")
        elif r.get("detail"):
            print(f"--- {r['detail'][:120]}")
        print()
        # keep the transcript small: the model is tiny and long contexts degrade it
        history = history[-4:]


if __name__ == "__main__":
    main()
