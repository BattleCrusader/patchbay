"""Model harness POC: pool, router, watchdog, metrics.

Mechanisms under test:
  M1 mmap/no-warmup load cost (cold vs page-cache warm)
  M2 swap cost vs model size
  M3 skill pack resolution (prompt+schema) at ~0 ms
  M4 structure-first routing
  M6 scheduler policies: resident pool vs load-per-prompt
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

BIN = "/Volumes/Backup/Development/PrismML-llama.cpp/build/bin/llama-server"
HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = json.load(open(os.path.join(HERE, "skills.json")))


# ---------------------------------------------------------------- registry
@dataclass
class ModelSpec:
    name: str
    path: str
    port: int


def specs() -> dict[str, ModelSpec]:
    return {k: ModelSpec(k, v["path"], v["port"]) for k, v in REGISTRY["models"].items()}


# ---------------------------------------------------------------- watchdog
def _rss_mb(pid: int) -> float:
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out) / 1024.0 if out else 0.0
    except Exception:
        return 0.0


class Watchdog(threading.Thread):
    """Kills the largest child if total RSS exceeds the ceiling. Never let the box swap."""

    def __init__(self, limit_mb: float = 5200, interval: float = 0.5):
        super().__init__(daemon=True)
        self.limit_mb = limit_mb
        self.interval = interval
        self.children: list["ServerHandle"] = []
        self.kills = 0
        self.peak_mb = 0.0
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            live = [h for h in list(self.children) if h.alive()]
            total = sum(h.rss_mb() for h in live)
            self.peak_mb = max(self.peak_mb, total)
            if total > self.limit_mb and live:
                victim = max(live, key=lambda h: h.rss_mb())
                victim.kill(reason="watchdog")
                self.kills += 1
            self._stop_evt.wait(self.interval)

    def stop(self):
        self._stop_evt.set()


# ---------------------------------------------------------------- server
@dataclass
class ServerHandle:
    spec: ModelSpec
    proc: subprocess.Popen
    warmup: bool = False
    load_ms: float = 0.0
    loaded_at: float = field(default_factory=time.time)
    used: int = 0
    pid: int = 0

    def __post_init__(self):
        self.pid = self.proc.pid

    def alive(self) -> bool:
        return self.proc.poll() is None

    def rss_mb(self) -> float:
        return _rss_mb(self.pid) if self.alive() else 0.0

    def kill(self, reason: str = ""):
        if self.alive():
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass


class ModelPool:
    def __init__(self, limit_mb: float = 5200, ctx: int = 1024):
        self.specs = specs()
        self.ctx = ctx
        self.wd = Watchdog(limit_mb)
        self.wd.start()
        self.resident: dict[str, ServerHandle] = {}
        self.loads = 0

    # -- lifecycle
    def load(self, name: str, warmup: bool = False) -> ServerHandle:
        if name in self.resident and self.resident[name].alive():
            return self.resident[name]
        s = self.specs[name]
        argv = [BIN, "-m", s.path, "--port", str(s.port), "-c", str(self.ctx),
                "-t", "4", "-np", "1"]
        if not warmup:
            argv.append("--no-warmup")
        t0 = time.perf_counter()
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                preexec_fn=lambda: os.nice(20))
        h = ServerHandle(s, proc, warmup=warmup)
        self.wd.children.append(h)
        if not self._wait_health(s.port, proc, timeout=120):
            h.kill()
            raise RuntimeError(f"{name} failed to become healthy")
        h.load_ms = (time.perf_counter() - t0) * 1000
        self.resident[name] = h
        self.loads += 1
        return h

    def _wait_health(self, port: int, proc, timeout: float) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(0.02)
        return False

    def evict(self, name: str):
        h = self.resident.pop(name, None)
        if h:
            h.kill()

    def evict_all(self):
        for n in list(self.resident):
            self.evict(n)

    def close(self):
        self.evict_all()
        self.wd.stop()


# ---------------------------------------------------------------- router
def route(text: str, hint: str | None = None) -> tuple[str, float, str]:
    """Structure first (explicit hint), keyword fallback.

    Returns (skill, confidence, how).
    """
    if hint and hint in REGISTRY["skills"]:
        return hint, 1.0, "structure"
    low = text.lower()
    scores = {k: sum(1 for p in v["patterns"] if p in low)
              for k, v in REGISTRY["skills"].items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return REGISTRY["general"] if False else "explain", 0.3, "fallback"
    total = sum(scores.values()) or 1
    return best, scores[best] / total, "keyword"


# ---------------------------------------------------------------- inference
def complete(port: int, prompt: str, n_predict: int = 8, timeout: float = 120) -> tuple[float, float, str]:
    """Returns (ttft_ms, total_ms, text)."""
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0,
                       "stream": True, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    out = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except Exception:
                    continue
                if d.get("content"):
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    out.append(d["content"])
                if d.get("stop"):
                    break
    except Exception as e:
        return -1.0, (time.perf_counter() - t0) * 1000, f"ERR {e}"
    total = (time.perf_counter() - t0) * 1000
    return (ttft if ttft is not None else total), total, "".join(out)


def build_prompt(skill: str, user: str) -> str:
    pack = REGISTRY["skills"].get(skill)
    system = pack["system"] if pack else "You are a helpful assistant."
    schema = json.dumps(pack["schema"]) if pack else "{}"
    return (f"<|im_start|>system\n{system}\nReply as JSON matching {schema}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
