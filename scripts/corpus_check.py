#!/usr/bin/env python3
"""Self-check of the GlotLID corpus: v4 and GlotScript on its own training lines, per file.
  corpus_check.py DATA_DIR MODEL OUT_DIR --gpu 0 --worker 0 --workers 8 [--max-lines 100000]
Per file data/LABEL/LABEL_src.txt (label = folder): lines checked (a seeded sample of --max-lines for big files),
  other:   top-1 is another label with p >= 0.5 (share), and the labels they go to;
  low:     top-1 p < 0.3 (share);
  script:  the label's script covers < 50% of the line's letters (share; zxx/und labels skipped);
  markup:  line has <tag>, {{ }} or &entity; (share).
Writes OUT_DIR/w<worker>.tsv and OUT_DIR/w<worker>.samples.jsonl (up to 8 'other' lines per file).
A trained model agrees with its own data too readily, so every disagreement is a strong hint of a mistake.
"""
import argparse, collections, glob, json, os, random, re
import numpy as np
import fasttext
from GlotScript import script_counts, script_covers, SCRIPTS

MARKUP = re.compile(r"</?[A-Za-z][^<>]{0,80}>|\{\{|\}\}|&[a-z]{2,8};")
NOT_LETTERS = {"Zyyy", "Zinh", "Zzzz"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--gpu", default="0"); ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--max-lines", type=int, default=100000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = f"cuda:{a.gpu}"
    m = fasttext.load_model(a.model)
    names = np.array([l[9:] for l in m.get_labels()], dtype=object)
    real = [i for i, s in enumerate(SCRIPTS) if s not in NOT_LETTERS]
    files = sorted(glob.glob(os.path.join(a.data, "*", "*.txt")))
    files = sorted(files, key=lambda f: -os.path.getsize(f))[a.worker::a.workers]  # spread big files over workers
    cover = {}
    with open(os.path.join(a.out, f"w{a.worker}.tsv"), "w") as ft, \
            open(os.path.join(a.out, f"w{a.worker}.samples.jsonl"), "w") as fs:
        ft.write("file\tlabel\tlines\tchecked\tother\tlow\tscript\tmarkup\tto\n")
        for f in files:
            label = os.path.basename(os.path.dirname(f))
            L = [l.rstrip("\n") for l in open(f, encoding="utf-8", errors="replace") if l.strip()]
            n = len(L)
            if not n:
                continue
            S = random.Random(f).sample(L, a.max_lines) if n > a.max_lines else L
            lab, p = m.predict(S, k=1, device=dev, as_arrays=True)
            top = names[np.maximum(lab[:, 0], 0)]; p0 = np.where(lab[:, 0] >= 0, p[:, 0], 0.0)
            other = (top != label) & (p0 >= 0.5)
            low = p0 < 0.3
            sc = label.rsplit("_", 1)[-1]
            if label.startswith(("zxx_", "und_")):
                smiss = np.zeros(len(S), bool)
            else:
                if sc not in cover:
                    cover[sc] = np.array([script_covers(sc, SCRIPTS[i]) for i in real])
                c = script_counts([s[:500] for s in S], device=dev)
                c = c.cpu().numpy()[:, real]
                let = c.sum(1)
                smiss = (let > 0) & ((c * cover[sc]).sum(1) < 0.5 * let)
            mk = np.array([bool(MARKUP.search(s)) for s in S])
            to = collections.Counter(top[other]).most_common(5)
            k = len(S)
            ft.write(f"{f[len(a.data):].lstrip('/')}\t{label}\t{n}\t{k}\t{other.mean():.4f}\t{low.mean():.4f}\t"
                     f"{smiss.mean():.4f}\t{mk.mean():.4f}\t{' '.join(f'{x}:{y}' for x, y in to)}\n")
            idx = np.flatnonzero(other)
            if len(idx):
                pick = random.Random(1).sample(list(idx), min(8, len(idx)))
                fs.write(json.dumps({"file": f[len(a.data):].lstrip('/'), "lines": [
                    [S[i], top[i], round(float(p0[i]), 2)] for i in pick]}, ensure_ascii=False) + "\n")
            ft.flush()
    print("DONE", a.worker, flush=True)


if __name__ == "__main__":
    main()
