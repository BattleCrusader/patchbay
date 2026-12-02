"""Interactive chat against one llama-server with an adapter bank.

The server's built-in web UI applies whatever adapters were set at startup.
Per-turn selection needs a client that sends the `lora` field, which is this.

  /adapter N        use adapter N (0-based)          /adapter none
  /blend N:S ...    blend, e.g. /blend 0:0.7 1:0.3
  /auto             route each turn by the structure/keyword router
  /adapters         list the bank
  /clear            reset the conversation
  /exit
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import REGISTRY, route

BASE = "/Volumes/Backup/Development/small-ai/out/Qwen3.5-0.8B-Base-Q4_K_M.gguf"
BANK_DIR = "/Volumes/Backup/Development/small-ai/adapters/bank"
PORT = 8501
MAXTOK = 200
# base with no adapter degenerates into token soup (3/3 greedy), so the
# unmapped-skill fallback anchors on a known adapter at low scale instead.
FALLBACK_ADAPTER = 0
FALLBACK_SCALE = 0.3
DEFAULT_SYSTEM = "You are a helpful assistant."
REPAIR = 2          # bounded: oracle-guided retries after a failed build

# "using X" / "in X" is the strongest signal in a coding prompt, and it is
# cheaper than asking a model. Only used when the keyword router is unsure.
LANG_RE = __import__("re").compile(r"\b(?:using|in|with)\s+([A-Za-z][\w+#.-]{0,20})", 2)
VERIFIED = {"Python", "Go", "C", "AArch64 assembly (GNU as)"}   # measured to build+run
LANGS = {"python": "Python", "py": "Python", "go": "Go", "golang": "Go", "c": "C",
         "cpp": "C++", "rust": "Rust", "js": "JavaScript", "javascript": "JavaScript",
         "sql": "SQL", "asm": "AArch64 assembly (GNU as)",
         "arm64": "AArch64 assembly (GNU as)", "aarch64": "AArch64 assembly (GNU as)",
         "gas": "AArch64 assembly (GNU as)", "nasm": "x86-64 assembly (NASM)"}

# which adapter id serves which skill (0-based, matching the --lora order)
SKILL_ADAPTER = {"asm_arm64": 0}


def bank(n=8):
    return [os.path.join(BANK_DIR, f"a{i}.gguf") for i in range(n)
            if os.path.exists(os.path.join(BANK_DIR, f"a{i}.gguf"))]


def start():
    """Start a server with the bank if one isn't already listening."""
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
        return None
    except Exception:
        pass
    import subprocess
    ads = bank()
    argv = ["/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server",
            "-m", BASE, "--port", str(PORT), "-c", "4096", "-t", "4", "-np", "1",
            "--no-warmup"]
    if ads:
        argv += ["--lora", ",".join(ads), "--lora-init-without-apply"]
    print(f"starting server with {len(ads)} adapters ...")
    p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         preexec_fn=lambda: os.nice(20))
    end = time.time() + 120
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                if r.status == 200:
                    print(f"ready\n")
                    return p
        except Exception:
            time.sleep(0.05)
    raise SystemExit("server did not come up")


def extract_code(text: str) -> str:
    t = re.sub(r"(?:<)?think>?.*?</think>", "", text, flags=re.S)
    t = t.replace("<|im_end|>", "").replace("</think>", "").strip()
    m = re.search(r"```[a-zA-Z0-9]*\n(.*?)```", t, re.S)
    return (m.group(1) if m else t).strip()


def verify_code(lang: str, code: str):
    """Oracle per language. Returns (ok, error) or (None, "") if no oracle."""
    d = tempfile.mkdtemp()
    if lang == "Python":
        f = os.path.join(d, "t.py"); open(f, "w").write(code)
        r = subprocess.run([sys.executable, "-m", "py_compile", f],
                           capture_output=True, text=True)
    elif lang == "C":
        f = os.path.join(d, "t.c"); open(f, "w").write(code)
        r = subprocess.run(["clang", "-c", f, "-o", os.path.join(d, "t.o")],
                           capture_output=True, text=True)
    elif lang == "Go":
        f = os.path.join(d, "t.go"); open(f, "w").write(code)
        r = subprocess.run(["gofmt", "-e", f], capture_output=True, text=True)
    elif lang.startswith("AArch64"):
        f = os.path.join(d, "t.s"); open(f, "w").write(code)
        r = subprocess.run(["clang", "-arch", "arm64", "-c", f, "-o", os.path.join(d, "t.o")],
                           capture_output=True, text=True)
    else:
        return None, ""
    return r.returncode == 0, r.stderr.strip()


def degenerate_reason(tail: str) -> str | None:
    """Detect a degenerate stream early. Repetition here means the model has no
    knowledge for the request -- a bigger model or a matching adapter is the fix,
    not a sampler tweak."""
    lines = tail.split("\n")
    if len(lines) >= 6:
        last5 = lines[-6:-1]
        if len(set(last5)) == 1 and last5[0].strip():
            return f"same line x5: {last5[0].strip()[:20]!r}"
    # period detector: catches alternating loops ( think /  end) that the
    # line check misses, because no single line repeats 5 times in a row
    if len(tail) >= 300:
        seg = tail[-300:]
        for per in range(1, 61):
            reps = len(seg) // per
            if reps >= 5 and seg == (seg[:per] * reps) + seg[: len(seg) - per * reps]:
                return f"repeating {per}-char cycle: {seg[:per].strip()[:18]!r}"
    # block detector: a whole answer repeated 3+ times. The cycle can be longer
    # than any period above (e.g. "## Answer" + a fenced program), so count how
    # often the current tail block recurs instead of assuming a fixed period.
    if len(tail) >= 600:
        win = tail[-1200:]
        probe = tail[-48:]
        if probe.strip() and win.count(probe) >= 3:
            return f"answer block repeated {win.count(probe)}x: {probe.strip()[:20]!r}"
    return None


def chat(history, lora, temp=0.0, stream=True):
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                     for m in history) + "<|im_start|>assistant\n"
    body = {"prompt": prompt, "n_predict": MAXTOK, "temperature": temp,
            "stream": True, "cache_prompt": True, "stop": ["<|im_end|>"]}
    if lora:
        body["lora"] = lora
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, ntok, out = None, 0, []
    tail = ""
    aborted = None
    with urllib.request.urlopen(req, timeout=300) as r:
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
            piece = d.get("content")
            if piece:
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                ntok += 1
                out.append(piece)
                if stream:
                    print(piece, end="", flush=True)
                # degenerate-stream guard: no knowledge -> repetition, not a bad sampler
                tail += piece
                reason = degenerate_reason(tail)
                if reason:
                    aborted = reason
                    break
            if d.get("stop"):
                break
    total = (time.perf_counter() - t0) * 1000
    if stream:
        print()
    if aborted:
        print(f"  [ABORTED at {ntok} tok — degenerate stream: {aborted}]")
        print(f"  [the model has no knowledge for this request; a larger model or a"
              f" matching adapter is required]")
    else:
        print(f"  [{ntok} tok  ttft {ttft or 0:.0f}ms  {total:.0f}ms  "
              f"{ntok/(total/1000):.1f} tok/s]")
    return "".join(out)


def main():
    proc = start()
    ads = bank()
    state = {"auto": False, "temp": 0.0, "lang": None,
             "lora": [{"id": FALLBACK_ADAPTER, "scale": FALLBACK_SCALE}]}
    # Qwen must see a system turn or it loops on the think marker (measured:
    # user-only -> end_think x30, with system -> clean answer)
    history: list[dict] = [{"role": "system", "content": DEFAULT_SYSTEM}]
    target = {"prev": None}
    print("adapters on this server:")
    for i, a in enumerate(ads):
        print(f"  {i}: {os.path.basename(a)}")
    print("\n/adapter N | /adapter none | /scale S | /blend 0:0.7 1:0.3 | "
          "/temp T | /auto | /clear | /exit   (temp 0)\n")
    try:
        while True:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("/?", "/help", "/commands"):
                print("  /adapter N | /adapter none | /scale S | /blend 0:0.7 1:0.3 | "
                      "/temp T | /auto | /clear | /exit")
                continue
            if line in ("/exit", "/quit"):
                break
            if line == "/clear":
                history[:] = [{"role": "system", "content": DEFAULT_SYSTEM}]
                target["prev"] = None
                print("  (cleared)")
                continue
            if line == "/auto":
                state["auto"] = not state["auto"]
                print(f"  auto-routing {'ON' if state['auto'] else 'OFF'}")
                continue
            if line == "/adapters":
                for i, a in enumerate(ads):
                    print(f"  {i}: {os.path.basename(a)}")
                continue
            if line.startswith("/adapter"):
                arg = line.split(maxsplit=1)[1].strip() if len(line.split()) > 1 else ""
                state["auto"] = False
                if arg == "none":
                    state["lora"] = None; print("  adapters off (auto off)")
                elif arg.isdigit() and int(arg) < len(ads):
                    state["lora"] = [{"id": int(arg), "scale": 1.0}]
                    print(f"  using adapter {arg} (auto off)")
                else:
                    print(f"  usage: /adapter 0..{len(ads)-1} | none")
                continue
            if line.startswith("/temp"):
                parts = line.split()
                try:
                    want = float(parts[1])
                except (IndexError, ValueError):
                    print("  usage: /temp 0 | /temp 0.3 force"); continue
                force = len(parts) > 2 and parts[2] == "force"
                if want > 0 and not force:
                    # measured: degenerate loops appear at >=0.3 and are intermittent,
                    # so 10 clean turns prove nothing. Greedy is reproducible.
                    print(f"  refusing temp {want}: this model loops at >=0.3 (measured).")
                    print("  staying at 0. Override with: /temp "
                          f"{want} force")
                    continue
                state["temp"] = want
                print(f"  temperature -> {state['temp']}"
                      f"{'  (0 = greedy, reproducible)' if state['temp'] == 0 else '  (measured: this 0.8B loops at >=0.3)'}")
                continue
            if line.startswith("/scale"):
                try:
                    sc = float(line.split()[1])
                except (IndexError, ValueError):
                    print("  usage: /scale 0.3"); continue
                if not state["lora"]:
                    state["lora"] = [{"id": 0, "scale": sc}]
                    print(f"  no adapter selected; anchoring adapter 0 @ {sc}")
                else:
                    state["lora"] = [{"id": m["id"], "scale": sc} for m in state["lora"]]
                    print(f"  scale -> {sc}")
                continue
            if line.startswith("/blend"):
                parts = line.split()[1:]
                mix = []
                for p in parts:
                    if ":" in p:
                        i, s = p.split(":")
                        mix.append({"id": int(i), "scale": float(s)})
                if mix:
                    state["auto"] = False
                    state["lora"] = mix
                    print(f"  blend: {mix} (auto off)")
                continue

            lora = state["lora"]
            tag = ""
            if state["auto"]:
                skill, conf, how = route(line)
                m = LANG_RE.search(line)
                lang = LANGS.get(m.group(1).lower()) if m else None
                pinned = REGISTRY["skills"].get(skill, {}).get("adapter")
                aid = pinned["id"] if pinned else SKILL_ADAPTER.get(skill)

                if conf >= 0.5 and aid is not None:
                    sysmsg = REGISTRY["skills"][skill]["system"]
                    lora = [{"id": aid, "scale": pinned["scale"] if pinned else 1.0}]
                    tag = f"{skill} -> adapter {aid} @ {lora[0]['scale']}"
                elif lang and not aid:
                    # measured: a terse "You write X. Reply with code only." makes a base
                    # model echo the directive ("print \"hello world\""); the natural
                    # prompt yields valid Python and Go at the same 0.3 anchor.
                    sysmsg = DEFAULT_SYSTEM
                    lora = [{"id": FALLBACK_ADAPTER, "scale": FALLBACK_SCALE}]
                    tag = f"language '{lang}' (no adapter) -> anchor {FALLBACK_ADAPTER} @ {FALLBACK_SCALE}"
                    if lang not in VERIFIED:
                        print(f"  [warning: no adapter for {lang} and it is unverified on this"
                              f" model — expect a degenerate answer]")
                elif conf >= 0.5:
                    sysmsg = REGISTRY["skills"][skill]["system"]
                    lora = state["lora"] or [{"id": FALLBACK_ADAPTER, "scale": FALLBACK_SCALE}]
                    tag = f"{skill} -> keeping adapter {[x['id'] for x in lora]}"
                else:
                    sysmsg = DEFAULT_SYSTEM
                    lora = [{"id": FALLBACK_ADAPTER, "scale": FALLBACK_SCALE}]
                    tag = f"unrecognised (conf {conf:.2f}) -> anchor {FALLBACK_ADAPTER} @ {FALLBACK_SCALE}"

                # a different language/skill means the old answers are contamination
                if target["prev"] is not None and target["prev"] != tag:
                    history[:] = [{"role": "system", "content": sysmsg}]
                    print(f"  [context reset: was {target['prev']}]")
                else:
                    history[0]["content"] = sysmsg
                target["prev"] = tag
                state["lang"] = (lang if (lang and not aid) else
                                 ("AArch64" if skill == "asm_arm64" else
                                  (lang or None)))
                print(f"  [auto: {tag}]")
            history.append({"role": "user", "content": line})
            reply = chat(history, lora, state["temp"])
            history.append({"role": "assistant", "content": reply})

            # bounded repair loop: only where an oracle says whether it works
            if state["auto"] and state.get("lang"):
                tries = 0
                while tries < REPAIR:
                    ok, err = verify_code(state["lang"], extract_code(reply))
                    if ok is None or ok:
                        if ok:
                            print("  [verify PASS]")
                        break
                    tries += 1
                    print(f"  [verify FAIL — repair {tries}/{REPAIR}: "
                          f"{err.splitlines()[0][:60] if err else ''}]")
                    history.append({"role": "user", "content":
                                    f"That did not compile:\n{err[:400]}\n"
                                    f"Fix it and reply with the corrected code only."})
                    reply = chat(history, lora, state["temp"])
                    history.append({"role": "assistant", "content": reply})
    finally:
        if proc:
            proc.terminate(); proc.wait()
            print("server stopped")


if __name__ == "__main__":
    main()
