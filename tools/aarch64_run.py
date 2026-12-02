#!/usr/bin/env python
"""Three-level oracle for aarch64 assembly, weakest to strongest.

    assembles(src)  -> syntax valid          (clang -c)
    links(src)      -> linkable Mach-O        (clang driver, needs _main on macOS)
    runs(src, ...)  -> observable behaviour   (execute, compare rc/stdout)

The level matters. Assembly that "passes" at level 1 can still be a fragment that could never
be a program (80 of the book's 91 verified listings are exactly that), and level 2 separates a
macOS-style program from a Linux one — the book targets Linux `svc`, which assembles and links
as text but cannot link without `_main` on macOS and would trap with SIGSYS if it did.

Usage:
    tools/aarch64_run.py prog.s                        # levels 1-2, run if linkable
    tools/aarch64_run.py prog.s --expect-rc 42 --expect-stdout hi
    tools/aarch64_run.py --batch cases.json            # [{"name","src","expect_rc","expect_stdout"}]
Exit: 0 if every case meets its expectations, 1 otherwise.
"""
import json, os, re, subprocess, sys, tempfile

CLANG = "clang"
TIMEOUT = 5


def _write(src, d):
    p = os.path.join(d, "t.s")
    with open(p, "w") as f:
        f.write(src.rstrip("\n") + "\n")
    return p


def assembles(src):
    with tempfile.TemporaryDirectory() as d:
        s = _write(src, d)
        r = subprocess.run([CLANG, "-arch", "arm64", "-c", s, "-o", os.path.join(d, "t.o")],
                           capture_output=True, text=True)
        return r.returncode == 0, _first(r.stderr)


def links(src):
    with tempfile.TemporaryDirectory() as d:
        s = _write(src, d)
        ok, err, _ = _link_many([s], d)
        return ok, (err or "")


def runs(src, stdin="", expect_rc=0, expect_stdout=None, timeout=TIMEOUT):
    """Full pipeline. Returns a result dict with the stage that failed, so failures are diagnosable."""
    with tempfile.TemporaryDirectory() as d:
        s = _write(src, d)
        return runs_files([s], expect_rc=expect_rc, expect_stdout=expect_stdout,
                          timeout=timeout, stdin=stdin)


def _entry_of(paths):
    """Darwin asm comes in two shapes: C-runtime `_main`, or raw `_start` + Mach syscalls."""
    body = ""
    for p in paths:
        body += open(p, errors="ignore").read()
    if re.search(r"^\s*\.(global|globl)\s+_main\b", body, re.M):
        return "_main"
    if re.search(r"^\s*\.(global|globl)\s+_start\b", body, re.M):
        return "_start"
    return "_main"


def _link_many(paths, d):
    """Link a set of sources. `_start` programs need the C start files suppressed, or ld demands
    _main and the link fails on a program that is perfectly runnable."""
    exe = os.path.join(d, "t.exe")
    entry = _entry_of(paths)
    attempts = [[CLANG, "-arch", "arm64", *paths, "-o", exe]]
    if entry == "_start":
        attempts.insert(0, [CLANG, "-arch", "arm64", "-nostartfiles", "-e", "_start",
                            *paths, "-o", exe])
    err = ""
    for cmd in attempts:
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return True, entry, exe
        err = _first(r.stderr)
    return False, err, None


def runs_files(paths, expect_rc=0, expect_stdout=None, timeout=TIMEOUT, stdin=""):
    """Same contract as runs(), but for a set of sources linked into one executable."""
    with tempfile.TemporaryDirectory() as d:
        ok, err, exe = _link_many(paths, d)
        if not ok:
            return {"stage": "link", "ok": False, "level": 1, "detail": err}
        try:
            # binary out, always: programs print raw bytes and text=True raises UnicodeDecodeError
            p = subprocess.run([exe], input=stdin.encode(), capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"stage": "run", "ok": False, "level": 2, "detail": f"timeout after {timeout}s"}
        out, rc = p.stdout.decode("utf-8", "replace"), p.returncode
        ok = rc == expect_rc and (expect_stdout is None or out == expect_stdout)
        detail = "" if ok else (f"rc={rc} (want {expect_rc})" if rc != expect_rc
                                else f"stdout={out!r}")
        return {"stage": "run", "ok": ok, "level": 2, "rc": rc, "stdout": out,
                "stderr": p.stderr.decode("utf-8", "replace")[:400], "detail": detail}


def check_dir(path, expect_rc=0, expect_stdout=None):
    """Check the strongest program a directory can produce: its sources linked together."""
    srcs = sorted(str(p) for p in __import__("pathlib").Path(path).glob("*.s"))
    srcs += sorted(str(p) for p in __import__("pathlib").Path(path).glob("*.S"))
    if not srcs:
        return {"level": 0, "ok": False, "stage": "syntax", "detail": "no sources"}
    return runs_files(srcs, expect_rc, expect_stdout)


def _first(stderr):
    for line in (stderr or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def check(src, expect_rc=0, expect_stdout=None):
    """Report the strongest level reached, and whether expectations held."""
    ok, err = assembles(src)
    if not ok:
        return {"level": 0, "ok": False, "stage": "syntax", "detail": err}
    ok, err = links(src)
    if not ok:
        return {"level": 1, "ok": False, "stage": "link", "detail": err}
    r = runs(src, expect_rc=expect_rc, expect_stdout=expect_stdout)
    r["level"] = 2
    return r


def main(argv):
    if "--batch" in argv:
        path = argv[argv.index("--batch") + 1]
        cases = json.load(open(path))
        bad = 0
        for c in cases:
            r = check(c["src"], c.get("expect_rc", 0), c.get("expect_stdout"))
            print(f"  {c.get('name', '?'):20s} level {r['level']}  "
                  f"{'ok' if r['ok'] else r.get('stage', '?') + ': ' + str(r.get('detail', ''))}")
            bad += 0 if r["ok"] else 1
        print(f"RESULT: {len(cases) - bad}/{len(cases)} pass")
        return 0 if bad == 0 else 1

    path = argv[0]
    src = open(path).read()
    exp_rc, exp_out = 0, None
    if "--expect-rc" in argv:
        exp_rc = int(argv[argv.index("--expect-rc") + 1])
    if "--expect-stdout" in argv:
        exp_out = argv[argv.index("--expect-stdout") + 1]
    r = check(src, exp_rc, exp_out)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
