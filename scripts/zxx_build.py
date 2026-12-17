#!/usr/bin/env python3
"""Build zxx training lines (markup, templates, URLs, paths, code by type) from Common Crawl WET files.
  zxx_build.py CRAWL OUT_DIR --files 3000-3047 --procs 8
A line qualifies only when it has no run of >= 4 plain words (prose stays with its language) and matches one type.
At most --per-host lines per website and type; exact dedup. Emails are skipped (personal data); URL query strings cut.
Writes OUT_DIR/<type>.txt."""
import argparse, collections, gzip, os, re, urllib.request
from multiprocessing import Pool
import fastwet
from isal import igzip

BASE = "https://data.commoncrawl.org/"
PROSE = re.compile(r"(?:\b[^\W\d_]{2,}\b[ ,]+){3}\b[^\W\d_]{2,}\b")
TAG = re.compile(r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?/?>|&(?:[a-z]{2,8}|#\d{2,5});")
TPL = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}|<%.*?%>|\$\{[^}]*\}|\[/?[a-z_]{2,}[^\]]*\]|\{[A-Za-z_][\w.]*\}")
WIKI = re.compile(r"^\s*(\{\||\|\}|\|-|\|\+)")
URL = re.compile(r"^\W{0,3}((https?://|www\.)\S+)(\s+(https?://|www\.)\S+)*\W{0,3}$")
PATH = re.compile(r"^\s*((/[\w.@~-]+){3,}/?|[A-Z]:\\([\w. -]+\\)+[\w. -]*)\s*$")
CODE = {
 "php": re.compile(r"<\?php|\$[A-Za-z_]\w*\s*(->|=[^=>]|\[)|\becho\s+\$|\$_(GET|POST|SERVER|SESSION)\b|\bfunction\s+\w+\s*\(\$"),
 "sql": re.compile(r"(?i)\b(select\s+[\w*,. ]+\s+from\s+\w|insert\s+into\s+\w|update\s+\w+\s+set\s|create\s+table\s|delete\s+from\s|where\s+\w+\s*(=|like|in)\s)"),
 "json": re.compile(r"^\s*[\[{]?\s*\"[\w .$@-]+\"\s*:\s*(\"[^\"]*\"|-?\d|true|false|null|\[|\{)"),
 "css": re.compile(r"^\s*[.#@]?[\w-]+(\s*[,>:.#\[][\w\s,>:.#=\"'\[\]()-]*)?\s*\{\s*([\w-]+\s*:[^;{}]+;?\s*)*\}?\s*$|^\s*[a-z-]{3,}\s*:\s*[^;{}]*(\d(px|em|rem|%|vh|vw|pt|ms|s)\b|#[0-9a-fA-F]{3,8}\b|\b(none|auto|inherit|solid|bold|block|flex|absolute|relative|center|hidden|pointer|normal|transparent)\b)[^;{}]*;\s*$|!important|@media\s|@font-face|@keyframes"),
 "js": re.compile(r"\bfunction(\s+\w+)?\s*\(|=>\s*[{(\w]|\b(var|let|const)\s+\w+\s*=|\b(document|window|console|module|exports)\.\w+|jQuery\(|\$\(['\"]|addEventListener|\}\s*\)\s*;|\bimport\s+[\w{}*, ]+\s+from\s+['\"]|\brequire\(['\"]"),
 "clike": re.compile(r"^\s*(#include\s*[<\"]|(public|private|protected|static)\s+[\w<>\[\]]+\s+\w+\s*\(|(int|void|char|float|double|bool|auto)\s+\*?\w+\s*[(=;\[]|(std|ImGui)::|\w+::\w+\(|return\s+[^;]+;\s*$|(if|for|while|switch)\s*\(.*\)\s*\{?\s*$|def\s+\w+\(.*\)\s*:|class\s+\w+[\w\s(),:<>]*[:{]\s*$)"),
}


def kind(l):
    if PROSE.search(TAG.sub(" ", TPL.sub(" ", l))):
        return None
    if URL.match(l):
        return "url"
    if PATH.match(l):
        return None if re.search(r"/(home|Users|root)/", l) else "path"
    if "@" in l and re.search(r"[\w.+-]+@[\w-]+\.[\w.]{2,}", l):
        return None
    if sum(c.isalpha() and ord(c) > 127 for c in l) > 5:
        code_ok = False
    else:
        code_ok = True
    for k, r in CODE.items():
        if not code_ok:
            break
        if r.search(l):
            return k
    t = TPL.findall(l)
    if t:
        rest = TAG.sub("", TPL.sub("", l))
        if sum(c.isalpha() for c in rest) <= 3:
            return "template"
    tg = TAG.findall(l)
    if tg or WIKI.match(l):
        rest = TAG.sub("", l)
        if sum(c.isalpha() for c in rest) <= 3:
            return "tags"
    return None


def clean(k, l):
    l = l.strip()
    if k == "url":
        l = " ".join(u.split("?")[0].split("#")[0] for u in l.split())
    return l


def one(i_path):
    i, path = i_path
    try:
        wet = igzip.decompress(urllib.request.urlopen(BASE + path, timeout=600).read())
    except Exception as e:
        return i, {}, str(e)
    meta, out, *_ = fastwet.parse_clean(wet, 3)
    res = collections.defaultdict(list)
    for m, page in zip(meta, out):
        host = re.sub(r"^https?://([^/]+).*", r"\1", m[1] or "")
        for l in page.split("\n"):
            if len(l) < 6 or len(l) > 1000:
                continue
            k = kind(l)
            if k:
                res[k].append((host, clean(k, l)))
    return i, res, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crawl"); ap.add_argument("out")
    ap.add_argument("--files", default="3000-3047"); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--per-host", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = gzip.decompress(urllib.request.urlopen(f"{BASE}crawl-data/{a.crawl}/wet.paths.gz").read()).decode().split()
    lo, hi = map(int, a.files.split("-"))
    per = collections.defaultdict(collections.Counter)
    seen = collections.defaultdict(set)
    keep = collections.defaultdict(list)
    with Pool(a.procs) as p:
        for i, res, err in p.imap_unordered(one, [(i, paths[i]) for i in range(lo, hi + 1)]):
            if err:
                print("ERR", i, err, flush=True); continue
            for k, rows in res.items():
                for host, l in rows:
                    if l in seen[k] or per[k][host] >= a.per_host:
                        continue
                    seen[k].add(l); per[k][host] += 1; keep[k].append(l)
            print(i, {k: len(v) for k, v in sorted(keep.items())}, flush=True)
    for k, v in keep.items():
        with open(f"{a.out}/{k}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(v) + "\n")


if __name__ == "__main__":
    main()
