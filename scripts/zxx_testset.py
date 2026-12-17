#!/usr/bin/env python3
"""Held-out web test for zxx labels: WET files not used by zxx_build.py.
  zxx_testset.py CRAWL OUT.jsonl --files 2000-2003
Each line gets zxx_build.kind() (url, path, tags, template, js, css, php, json, sql, clike) or 'text' when it has a
run of >= 4 plain words and no type. Up to 5,000 lines per type and 200,000 text lines (seeded sample), deduped."""
import argparse, gzip, json, random, re, urllib.request
import fastwet
from isal import igzip
from zxx_build import BASE, PROSE, kind, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crawl"); ap.add_argument("out"); ap.add_argument("--files", default="2000-2003")
    a = ap.parse_args()
    paths = gzip.decompress(urllib.request.urlopen(f"{BASE}crawl-data/{a.crawl}/wet.paths.gz").read()).decode().split()
    lo, hi = map(int, a.files.split("-"))
    by = {}
    for i in range(lo, hi + 1):
        wet = igzip.decompress(urllib.request.urlopen(BASE + paths[i], timeout=600).read())
        _, out, *_ = fastwet.parse_clean(wet, 3)
        for page in out:
            for l in page.split("\n"):
                if len(l) < 6 or len(l) > 1000:
                    continue
                k = kind(l)
                if k:
                    by.setdefault(k, set()).add(clean(k, l))
                elif PROSE.search(l):
                    by.setdefault("text", set()).add(l.strip())
    random.seed(0)
    with open(a.out, "w", encoding="utf-8") as f:
        for k, s in sorted(by.items()):
            s = sorted(s); random.shuffle(s)
            for l in s[:200000 if k == "text" else 5000]:
                f.write(json.dumps({"type": k, "text": l}, ensure_ascii=False) + "\n")
            print(k, len(s))


if __name__ == "__main__":
    main()
