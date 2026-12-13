#!/usr/bin/env python3
"""Dry run: find benchmark (test) sentences inside the GlotLID corpus, under any label. Removes nothing.

Test sets: one JSONL per benchmark in TEST_DIR (`{"text": ..., "gold": [...]}` per line, as lid-eval caches them),
file name = benchmark name. Corpus: CORPUS/data/<LABEL>/*.txt, one text per line.

Units: NFKC, lowercase, everything but letters and combining marks (\p{L}\p{M}) becomes a space. Words, or characters for
text mostly in scripts written without spaces (Han, kana, Thai, Lao, Khmer, Myanmar, Tibetan).
A training line t and a test sentence s match by their longest common contiguous run of units (span).

Classes (only spans of at least MIN_SPAN units are recorded):
  exact   normalized t == normalized s (any length >= 3 units)
  copy    s has >= MIN_TEST units and span >= 0.8 * |s|      (t contains a near-whole copy of s)
  piece   t has >= MIN_TEST units and span >= 0.8 * |t|      (t is mostly a piece of s; s split over lines)
  near    span >= 0.5 of the shorter one, not above           (reported only, never removed)
Short test sentences (< MIN_TEST units) only ever match as exact. 4-grams (8-grams of characters) seen in more than
COMMON test sentences are not used to find candidates.

usage: decontam_scan.py TEST_DIR CORPUS OUT_DIR [--workers N] [--labels a,b]
Writes OUT_DIR/matches.tsv (one row per training line and its best test sentence) and OUT_DIR/summary.tsv.
"""
import argparse
import json
import os
import regex as re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import multiprocessing
from pathlib import Path

NOSPACE = re.compile(r"[฀-໿က-႟ក-៿ༀ-࿿぀-ヿ㐀-鿿豈-﫿]")
NONLETTER = re.compile(r"[^\p{L}\p{M}]+")
MIN_TEST = {"w": 6, "c": 15}
MIN_SPAN = {"w": 6, "c": 15}
N = {"w": 4, "c": 8}
COMMON = 50


def units(text):
    t = unicodedata.normalize("NFKC", text).lower()
    letters = re.sub(r"\s", "", t)
    if letters and len(NOSPACE.findall(letters)) > 0.5 * len(letters):
        return "c", [ch for ch in NONLETTER.sub("", t)]
    return "w", NONLETTER.sub(" ", t).split()


def grams(mode, u):
    n = N[mode]
    return {hash((mode, tuple(u[i:i + n]))) for i in range(len(u) - n + 1)}


TESTS = []        # (bench, gold, mode, units)
INDEX = {}        # gram hash -> list of test ids
EXACT = {}        # (mode, joined units) -> test id


def load_tests(test_dir):
    seen = {}
    for f in sorted(Path(test_dir).glob("*.jsonl")):
        bench = f.stem.split(".")[0]
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            mode, u = units(r["text"])
            if len(u) < 3:
                continue
            key = (mode, " ".join(u))
            if key in seen:          # the same sentence in several benchmarks/labels: keep the first
                continue
            tid = len(TESTS)
            seen[key] = tid
            TESTS.append((bench, "+".join(r.get("gold", [])), mode, u))
            EXACT[key] = tid
            if len(u) >= MIN_TEST[mode]:
                for g in grams(mode, u):
                    INDEX.setdefault(g, []).append(tid)
    for g in [g for g, v in INDEX.items() if len(v) > COMMON]:
        del INDEX[g]
    print(f"tests {len(TESTS)} grams {len(INDEX)}", file=sys.stderr, flush=True)


def classify(mode, tu, su):
    m = SequenceMatcher(None, tu, su, autojunk=False).find_longest_match(0, len(tu), 0, len(su))
    span = m.size
    if span < MIN_SPAN[mode]:
        return None, span
    if len(su) >= MIN_TEST[mode] and span >= 0.8 * len(su):
        return "copy", span
    if len(tu) >= MIN_TEST[mode] and span >= 0.8 * len(tu):
        return "piece", span
    if span >= 0.5 * min(len(tu), len(su)):
        return "near", span
    return None, span


RANK = {"exact": 0, "copy": 1, "piece": 2, "near": 3}


def scan(path):
    out = []
    label = path.parent.name
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln, text in enumerate(f, 1):
            mode, tu = units(text)
            if len(tu) < 3:
                continue
            tid = EXACT.get((mode, " ".join(tu)))
            if tid is not None:
                out.append((label, path.name, ln, "exact", tid, len(tu), len(tu), text.strip()))
                continue
            if len(tu) < N[mode]:
                continue
            hits = Counter()
            for g in grams(mode, tu):
                for t in INDEX.get(g, ()):
                    hits[t] += 1
            need = MIN_SPAN[mode] - N[mode] + 1
            best = None
            for t, c in hits.most_common(20):
                if c < need:
                    break
                cls, span = classify(mode, tu, TESTS[t][3])
                if cls and (best is None or (RANK[cls], -span) < (RANK[best[0]], -best[2])):
                    best = (cls, t, span)
            if best:
                out.append((label, path.name, ln, best[0], best[1], best[2], len(tu), text.strip()))
    return path, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir")
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--labels", default="")
    a = ap.parse_args()
    load_tests(a.test_dir)
    files = sorted(Path(a.corpus, "data").glob("*/*.txt"))
    if a.labels:
        keep = set(a.labels.split(","))
        files = [f for f in files if f.parent.name in keep]
    files.sort(key=lambda p: -p.stat().st_size)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = Counter()
    lines_per = Counter()
    with open(out / "matches.tsv", "w", encoding="utf-8") as w, multiprocessing.get_context("fork").Pool(a.workers) as pool:
        w.write("label\tfile\tline\tclass\tbenchmark\ttest_gold\tspan\ttest_units\ttrain_units\ttest\ttrain\n")
        for i, (path, rows) in enumerate(pool.imap_unordered(scan, files, chunksize=1), 1):
            for label, fn, ln, cls, tid, span, tlen, text in rows:
                bench, gold, mode, su = TESTS[tid]
                w.write(f"{label}\t{fn}\t{ln}\t{cls}\t{bench}\t{gold}\t{span}\t{len(su)}\t{tlen}\t"
                        f"{' '.join(su)[:300]}\t{text[:300]}\n")
                summ[(label, bench, cls)] += 1
                lines_per[cls] += 1
            if i % 200 == 0:
                print(f"{i}/{len(files)} files {dict(lines_per)}", file=sys.stderr, flush=True)
    with open(out / "summary.tsv", "w", encoding="utf-8") as w:
        w.write("label\tbenchmark\tclass\tlines\n")
        for (label, bench, cls), n in sorted(summ.items()):
            w.write(f"{label}\t{bench}\t{cls}\t{n}\n")
    print("done", dict(lines_per), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
