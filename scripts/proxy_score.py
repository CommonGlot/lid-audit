#!/usr/bin/env python3
"""Score a family_proxy.py run: arm A (without the new data) vs arm B (with it), mean over seeds.

usage: proxy_score.py results.json TARGET [TARGET2 ...]      (labels as iso_Script)

Prints, for each TARGET:
  - recall per benchmark (A -> B) and where its missed lines go;
  - precision of TARGET over every line it was predicted for, and lines of other labels pulled into it (A -> B);
then per-label F1 over all lines (A -> B) and the seed spread, to compare a change with run noise.
A line counts as correct when the prediction is any of its gold labels.
"""
import collections, json, sys


def main():
    R = json.load(open(sys.argv[1]))
    targets = sys.argv[2:]
    ev = [(b, set(g if isinstance(g, list) else [g])) for b, g in R["eval"]]
    runs = R["runs"]
    arms = {a: sorted(k for k in runs if k[0] == a) for a in "AB"}
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    for tg in targets:
        print(f"== {tg}")
        for b in sorted({b for b, g in ev if tg in g}):
            idx = [i for i, (bb, g) in enumerate(ev) if bb == b and tg in g]
            r = {a: mean([mean([runs[k]["preds"][i] in ev[i][1] for i in idx]) for k in ks]) for a, ks in arms.items()}
            miss = collections.Counter(runs[k]["preds"][i] for k in arms["B"] for i in idx if runs[k]["preds"][i] not in ev[i][1])
            print(f"  recall {b:22s} n={len(idx):6d}  {r['A']:.3f} -> {r['B']:.3f}   B misses: "
                  + " ".join(f"{p}:{c / len(arms['B']) / len(idx):.3f}" for p, c in miss.most_common(3)))
        for a, ks in arms.items():
            pred = [mean([sum(1 for i in range(len(ev)) if runs[k]["preds"][i] == tg) for k in ks])]
            wrong = collections.Counter()
            for k in ks:
                for i, p in enumerate(runs[k]["preds"]):
                    if p == tg and tg not in ev[i][1]:
                        wrong[(ev[i][0], "/".join(sorted(ev[i][1])))] += 1
            w = sum(wrong.values()) / len(ks)
            prec = 1 - w / pred[0] if pred[0] else float("nan")
            print(f"  arm {a}: predicted {pred[0]:.0f}, wrong {w:.1f}, precision {prec:.4f}; from: "
                  + ", ".join(f"{b}:{g} {c / len(ks):.1f}" for (b, g), c in wrong.most_common(5)))
    print("\nper-label F1 over all lines (A -> B)")
    labs = sorted({g for _, gs in ev for g in gs})
    for g in labs:
        f = {}
        for a, ks in arms.items():
            vals = []
            for k in ks:
                p = runs[k]["preds"]
                tp = sum(1 for i, (_, gs) in enumerate(ev) if g in gs and p[i] in gs)
                fn = sum(1 for i, (_, gs) in enumerate(ev) if g in gs and p[i] not in gs)
                fp = sum(1 for i, (_, gs) in enumerate(ev) if g not in gs and p[i] == g)
                pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
                vals.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
            f[a] = mean(vals)
        print(f"  {g:10s} {f['A']:.3f} -> {f['B']:.3f}  {f['B'] - f['A']:+.3f}")
    print("\nseed spread (accuracy over all lines):")
    for k in sorted(runs):
        p = runs[k]["preds"]
        print(f"  {k} {mean([p[i] in gs for i, (_, gs) in enumerate(ev)]):.4f}")


if __name__ == "__main__":
    main()
