#!/usr/bin/env python3
"""Score models on the held-out zxx web test (zxx_testset.py output).
  zxx_eval.py TEST.jsonl NAME=MODEL.bin [NAME=MODEL.bin ...] --gpu 0
Per type: share of lines whose top-1 is any zxx label, and the top labels. For prose ('text'): lines pulled into
each zxx label (top-1, and top-1 with p >= 0.5), per 200k."""
import argparse, collections, json
import fasttext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test"); ap.add_argument("models", nargs="+"); ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.test, encoding="utf-8")]
    texts = [r["text"] for r in rows]; types = [r["type"] for r in rows]
    for spec in a.models:
        name, path = spec.split("=", 1)
        m = fasttext.load_model(path); names = [l[9:] for l in m.get_labels()]
        y, p = m.predict(texts, k=1, device=f"cuda:{a.gpu}", as_arrays=True)
        by = collections.defaultdict(collections.Counter); pulled = collections.Counter(); pulled5 = collections.Counter()
        for t, yi, pi in zip(types, y[:, 0], p[:, 0]):
            n = names[yi] if yi >= 0 else "-"
            by[t][n] += 1
            if t == "text" and n.startswith("zxx_"):
                pulled[n] += 1
                if pi >= 0.5:
                    pulled5[n] += 1
        print(f"### {name}")
        for t in sorted(by, key=lambda t: (t == "text", t)):
            c = by[t]; tot = sum(c.values()); z = sum(v for n, v in c.items() if n.startswith("zxx_")) / tot
            print(f"  {t:9s} {tot:6d} zxx={z:.3f}  " + " ".join(f"{n}:{v / tot:.3f}" for n, v in c.most_common(4)))
        print("  prose pulled into zxx (top-1 / p>=0.5):", {n: (pulled[n], pulled5[n]) for n in sorted(pulled)})


if __name__ == "__main__":
    main()
