#!/usr/bin/env python
"""Build an aarch64 GNU-as corpus from the Apress book (PDF text layer) and the sample repo.

Outputs plain text to data/aarch64/, so everything downstream can be re-chunked without
re-parsing the PDF. Cleaning is deliberately conservative: remove only things that are certainly
scaffolding (running headers, page numbers, licence front matter), never code-looking lines.
"""
import collections, glob, os, re, sys

OUT = "data/aarch64"
PDF = glob.glob("/Volumes/Backup/Downloads/*ARM*Assembly*.pdf")[0]
REPO = "data/aarch64/repo"


def pdf_pages():
    from pypdf import PdfReader
    r = PdfReader(PDF)
    return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(r.pages)]


def clean_pages(pages):
    # running headers: lines that recur on many pages (chapter titles, book title)
    counter = collections.Counter()
    for _, t in pages:
        for line in set(t.splitlines()):
            s = line.strip()
            if 3 < len(s) < 80:
                counter[s] += 1
    n = len(pages)
    repeated = {s for s, c in counter.items() if c > n * 0.25}
    # APress chapter headers look like "CHAPTER 3 ■ ARM INSTRUCTION SET"
    chap = re.compile(r"^(CHAPTER|Chapter)\s+\d+\b.*$")
    pageno = re.compile(r"^\s*(page\s*)?\d{1,3}\s*$", re.I)
    out = []
    for num, t in pages:
        keep = []
        for line in t.splitlines():
            s = line.strip()
            if not s:
                keep.append("")
            elif s in repeated or chap.match(s) or pageno.match(s):
                continue
            else:
                keep.append(line.rstrip())
        body = "\n".join(keep)
        body = re.sub(r"\n{3,}", "\n\n", body)
        out.append((num, body))
    return out


def front_matter_end(pages):
    """Index the body at the first page that mentions an actual instruction, not the preface."""
    for num, t in pages:
        low = t.lower()
        if low.count("mov") + low.count("ldr") + low.count("add") >= 6 and len(t) > 1500:
            return num
    return 1


def main():
    os.makedirs(OUT, exist_ok=True)
    pages = pdf_pages()
    cleaned = clean_pages(pages)
    start = front_matter_end(cleaned)
    body = [(n, t) for n, t in cleaned if n >= start]

    with open(f"{OUT}/book.txt", "w") as f:
        for n, t in body:
            f.write(f"\n\n=== PAGE {n} ===\n")
            f.write(t)

    # repo: every source/makefile, chapter order
    files = []
    for dirpath, dirnames, filenames in os.walk(REPO):
        dirnames[:] = [d for d in dirnames if d not in (".git", "build")]
        for fn in filenames:
            if fn.endswith((".s", ".S", ".c", ".h", ".makefile", ".md", ".txt")) or fn == "makefile":
                files.append(os.path.join(dirpath, fn))
    files.sort()
    with open(f"{OUT}/repo.txt", "w") as f:
        for p in files:
            f.write(f"\n\n=== FILE: {os.path.relpath(p, REPO)} ===\n")
            f.write(open(p, encoding="utf-8", errors="ignore").read())

    for name in ("book", "repo"):
        s = open(f"{OUT}/{name}.txt").read()
        words = len(re.findall(r"\S+", s))
        print(f"{name}.txt  {len(s):>9,} chars  {words:>8,} words  ~{len(s)/3.4:>8,.0f} tokens")
    print(f"book body starts at pdf page {start} of {len(pages)}; repo files: {len(files)}")

    # crude quality signal: how much of the book text is code-looking
    s = open(f"{OUT}/book.txt").read()
    lines = [l for l in s.splitlines() if l.strip()]
    codey = sum(1 for l in lines if re.match(r"^\s*(mov|x\d|\w+:|\.\w+)", l))
    print(f"book lines: {len(lines):,}   code-looking: {codey:,} ({100*codey/len(lines):.1f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
