#!/usr/bin/env python3
"""Run a LID model over a new multilingual dataset and say, per language, where it stands in the corpus.

usage: dataset_lid_report.py LINES_JSONL CORPUS_TREE MODEL OUT_TSV [--label-map label_map.tsv] [--k 3]

LINES_JSONL  one line per text: {"label": "iso_Script", "text": ..., ...} (other fields are ignored)
CORPUS_TREE  the corpus file list, one path per line (path<TAB>size is fine): data/LABEL/LABEL_src.txt,
             pending/..., small/..., drop/...; files named LABEL_src+CODE.txt mean CODE is merged into LABEL
MODEL        fastText .bin (labels __label__iso_Script)

For each dataset label L the report gives:
  folder    where L is in the corpus: data | pending | small | drop | merged:<LABEL> (a +CODE file) | new
  target    the label a correct prediction must have (L itself, or the label L is merged into)
  in_model  whether the model has the target label
  n, recall share of lines predicted as the target (only meaningful when in_model)
  top       the k most frequent predictions with their shares
  conf      mean top-1 probability
"""
import argparse, collections, json, re

import fasttext


def corpus_index(tree):
    where, merged = {}, {}
    rank = {"data": 0, "pending": 1, "small": 2, "drop": 3}
    for line in open(tree, encoding="utf-8"):
        p = line.split("\t")[0].strip().split("/")
        if len(p) < 3 or p[0] not in rank:
            continue
        lab = p[1]
        if lab not in where or rank[p[0]] < rank[where[lab]]:
            where[lab] = p[0]
        m = re.search(r"\+([a-z]{3})\.txt$", p[2])
        if m and p[0] == "data":
            merged.setdefault(m.group(1) + "_" + lab.split("_")[1], lab)
    return where, merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lines"); ap.add_argument("tree"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--label-map", default=None, help="TSV benchmark_code<TAB>corpus_label (extra merges)")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    where, merged = corpus_index(a.tree)
    if a.label_map:
        for l in open(a.label_map, encoding="utf-8"):
            f = l.rstrip("\n").split("\t")
            if len(f) >= 2 and not f[0].startswith("#"):
                merged.setdefault(f[0], f[1])
    m = fasttext.load_model(a.model)
    have = {x.replace("__label__", "") for x in m.get_labels()}
    by = collections.defaultdict(list)
    for l in open(a.lines, encoding="utf-8"):
        r = json.loads(l)
        by[r["label"]].append(r["text"].replace("\n", " "))
    rows = []
    for lab, texts in sorted(by.items()):
        if lab in where:
            folder, target = where[lab], lab
        elif lab in merged:
            folder, target = "merged:" + merged[lab], merged[lab]
        else:
            folder, target = "new", lab
        labs, probs = m.predict(texts)
        pred = [x[0].replace("__label__", "") for x in labs]
        c = collections.Counter(pred)
        n = len(texts)
        rows.append((lab, folder, target, target in have, n, c[target] / n,
                     " ".join(f"{k}:{v / n:.3f}" for k, v in c.most_common(a.k)),
                     sum(float(p[0]) for p in probs) / n))
    with open(a.out, "w", encoding="utf-8") as o:
        o.write("label\tfolder\ttarget\tin_model\tn\trecall\ttop\tconf\n")
        for r in rows:
            o.write("\t".join([r[0], r[1], r[2], str(r[3]), str(r[4]), f"{r[5]:.3f}", r[6], f"{r[7]:.3f}"]) + "\n")
    print("labels", len(rows), "folders", collections.Counter(r[1].split(":")[0] for r in rows))


if __name__ == "__main__":
    main()
