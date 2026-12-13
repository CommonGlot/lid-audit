#!/usr/bin/env python3
"""Family proxy A/B: a small fastText trained from scratch on one label and its neighbours, with and without new data.

usage: family_proxy.py CORPUS_DATA NEW_FILE EVAL_JSONL OUT_DIR --target xxx --labels a,b,c [--script Latn]
       NEW_FILE may also be "label=path;label=path": arm B adds each file to its label (a label absent from A is new in B) [--labels a,b,...] [--cap 300000]
                   [--seeds 1,2,3] [--threads 32]   (labels are ISO codes of labels in --script; missing ones skipped)

Per label: all lines, at most CAP (uniform sample over its files); labels below the upsample target
CAP * (n / n_max) ** 0.3 are repeated up to it (n = real line count). Arm A = that; arm B = A plus NEW_FILE in the
target label. --temp-all: every label is sampled to exactly that target (big labels down too), so label shares follow
the 1/T = 0.3 upsample of the full train.
Recipe as v4 (softmax, dim 96, 2 epochs, lr 0.8, minn 2, maxn 5, 2M buckets, crop/norm 0.15) with minCount scaled down.
EVAL_JSONL: {"bench": name, "gold": ["iso_Script", ...], "text": ...} per line: the family's benchmark lines, other
labels' lines (for false positives) and any own test set. Writes OUT_DIR/results.json; score it with proxy_score.py.
"""
import argparse, collections, json, os, random, subprocess, zlib
from pathlib import Path

import fasttext



def count(p):
    return int(subprocess.run(["wc", "-l", str(p)], capture_output=True, text=True).stdout.split()[0])


def sample(path, k, rng):
    """reservoir sample of k lines"""
    res = []
    for i, l in enumerate(open(path, encoding="utf-8", errors="replace")):
        l = l.strip()
        if not l:
            continue
        if len(res) < k:
            res.append(l)
        else:
            j = rng.randrange(i + 1)
            if j < k:
                res[j] = l
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("new"); ap.add_argument("eval"); ap.add_argument("out")
    ap.add_argument("--cap", type=int, default=300000)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--target", required=True)
    ap.add_argument("--temp-all", action="store_true")
    ap.add_argument("--labels", required=True, help="comma list of iso (with --script) or iso_Script labels, or @file with one per line")
    ap.add_argument("--script", default="Latn")
    ap.add_argument("--arms", default="AB", help="arms to train, e.g. B to rerun one arm")
    ap.add_argument("--new-dir", default=None, help="folder of LABEL.txt files (iso_Script) added in arm B; NEW_FILE is then ignored")
    a = ap.parse_args()
    if a.labels.startswith("@"):
        a.labels = ",".join(x.strip() for x in open(a.labels[1:]) if x.strip())
    if a.new_dir:
        adds = {p.stem: [x.strip() for x in open(p, encoding="utf-8") if x.strip()] for p in sorted(Path(a.new_dir).glob("*.txt"))}
    elif "=" in a.new:
        adds = {k: [x.strip() for x in open(v, encoding="utf-8") if x.strip()] for k, v in (y.split("=") for y in a.new.split(";"))}
    else:
        adds = None
    full = lambda l: l if "_" in l else l + "_" + a.script     # a label given as iso uses --script
    if adds is not None:
        adds = {full(k): v for k, v in adds.items()}
    labels = [full(l) for l in a.labels.split(",")]
    labels = [l for l in labels if Path(a.data, l).is_dir() or (adds and l in adds)]
    print("labels", labels, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    files = {l: sorted(Path(a.data, full(l)).glob("*.txt")) for l in labels}
    if adds is None:
        adds = {} if a.new == "none" else {full(a.target): [x.strip() for x in open(a.new, encoding="utf-8") if x.strip()]}
    n = {l: {f: count(f) for f in fs} for l, fs in files.items()}
    tot = {l: sum(v.values()) for l, v in n.items()}
    nmax = max(tot.values())
    print("lines per label", tot, flush=True)

    def build(arm):
        p = out / f"train_{arm}.txt"
        sizes = {}
        lines_all = []
        for l in labels:
            lines = []
            for f, nf in n[l].items():
                k = nf if tot[l] <= a.cap else round(a.cap * nf / tot[l])
                lines += sample(f, k, random.Random(zlib.crc32(f"{l}/{f.name}".encode())))
            real = tot[l]
            if arm == "B" and l in adds:
                lines += adds[l]
                real += len(adds[l])
            if not lines:
                continue
            target = round(a.cap * (real / nmax) ** 0.3)
            if a.temp_all and len(lines) > target:
                lines = random.Random(7).sample(lines, target)
            if len(lines) < target:
                base = list(lines)
                while len(lines) < target:
                    lines.append(base[len(lines) % len(base)])
            sizes[l] = len(lines)
            lines_all += [f"__label__{full(l)} {x}" for x in lines]
        random.Random(1).shuffle(lines_all)
        with open(p, "w", encoding="utf-8") as fo:
            fo.write("\n".join(lines_all) + "\n")
        print(arm, "train sizes", sizes, flush=True)
        return p, sizes

    ev = [json.loads(l) for l in open(a.eval, encoding="utf-8")]
    results = {}
    for arm in a.arms:
        p, sizes = build(arm)
        for seed in [int(s) for s in a.seeds.split(",")]:
            kw = dict(input=str(p), loss="softmax", dim=96, epoch=2, lr=0.8, minn=2, maxn=5, wordNgrams=1,
                      bucket=2000000, minCount=200, minCountLabel=0, thread=a.threads, verbose=0, seed=seed)
            extra = dict(cropProb=0.15, cropMin=5, cropMax=40, cropUnit="char", normProb=0.15)
            try:
                m = fasttext.train_supervised(**kw, **extra)
                used = "crop+norm"
            except (TypeError, ValueError) as e:
                print("turbo extras not accepted:", e, flush=True)
                m = fasttext.train_supervised(**kw)
                used = "plain"
            preds = m.predict([r["text"].replace("\n", " ") for r in ev])[0]
            preds = [x[0].replace("__label__", "") for x in preds]
            results[f"{arm}{seed}"] = {"preds": preds, "recipe": used, "sizes": sizes}
            print("trained", arm, seed, used, flush=True)
    json.dump({"eval": [(r["bench"], r["gold"]) for r in ev], "runs": results}, open(out / f"results{'' if a.arms == 'AB' else '_' + a.arms}.json", "w"))
    for arm in a.arms:
        os.remove(out / f"train_{arm}.txt")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
