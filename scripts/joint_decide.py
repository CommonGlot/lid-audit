#!/usr/bin/env python3
"""Per-label decisions from a joint family_proxy.py run (arm A = corpus, arm B = corpus + a new dataset).

usage: joint_decide.py results.json REPORT_TSV OUT_TSV [--own omni] [--min-prec 0.99] [--min-rec 0.5]

REPORT_TSV: dataset_lid_report.py output (label, folder, target, n, recall, ...): the labels of the new dataset.
--own: the bench name of the own test set inside results.json (held-out split of the new dataset).

Per dataset label L (its target label T), mean over seeds:
  recA/recB    recall of T on the own test set
  benchA/benchB recall of T on all benchmark lines
  precB        precision of T over every test line predicted T in arm B
  pulled       benchmark lines of other labels predicted T, B minus A
Decision:
  folder data   recA >= 0.90                              -> eval-only (already good: the set stays a test set)
                recB >= recA + 0.05, precB >= precA - 0.01, benchB >= benchA - 0.02, pulled <= 2  -> add
                otherwise                                 -> no-add
  other folders precB >= MIN_PREC, recB >= MIN_REC, pulled <= 2 -> data
                precB < 0.90 or pulled > 2                -> drop
                otherwise                                 -> pending (small if the label has < 1,000 lines)
Also lists benchmarked labels whose F1 falls by more than 0.01 (B vs A) with the labels that took their lines.
"""
import argparse, collections, csv, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("report"); ap.add_argument("out")
    ap.add_argument("--own", default="omni")
    ap.add_argument("--min-prec", type=float, default=0.99)
    ap.add_argument("--min-rec", type=float, default=0.5)
    a = ap.parse_args()
    R = json.load(open(a.results))
    ev = [(b, set(g)) for b, g in R["eval"]]
    runs = R["runs"]
    arms = {x: sorted(k for k in runs if k[0] == x) for x in "AB"}
    P = {k: runs[k]["preds"] for k in runs}
    n_seeds = {x: len(v) for x, v in arms.items()}
    # per arm: counts per (label) of tp/fn on own and bench, predicted, wrong; pulled bench lines per (pred, gold)
    stat = {x: collections.defaultdict(lambda: collections.Counter()) for x in "AB"}
    took = {x: collections.Counter() for x in "AB"}
    for x, ks in arms.items():
        for k in ks:
            p = P[k]
            for i, (b, gs) in enumerate(ev):
                own = b == a.own
                ok = p[i] in gs
                for g in gs:
                    s = stat[x][g]
                    s["own_n" if own else "bench_n"] += 1
                    s[("own_tp" if own else "bench_tp")] += ok
                s = stat[x][p[i]]
                s["pred"] += 1
                if not ok:
                    s["wrong"] += 1
                    if not own:
                        s["pulled_bench"] += 1
                        took[x][(p[i], min(gs))] += 1
    m = lambda x, lab, key: stat[x][lab][key] / n_seeds[x]
    rate = lambda x, lab, tp, n: (stat[x][lab][tp] / stat[x][lab][n]) if stat[x][lab][n] else float("nan")
    prec = lambda x, lab: 1 - stat[x][lab]["wrong"] / stat[x][lab]["pred"] if stat[x][lab]["pred"] else float("nan")
    rows = list(csv.DictReader(open(a.report), delimiter="\t"))
    out = []
    for r in rows:
        L, T, folder = r["label"], r["target"], r["folder"].split(":")[0]
        recA, recB = rate("A", T, "own_tp", "own_n"), rate("B", T, "own_tp", "own_n")
        bA, bB = rate("A", T, "bench_tp", "bench_n"), rate("B", T, "bench_tp", "bench_n")
        pA, pB = prec("A", T), prec("B", T)
        pulled = m("B", T, "pulled_bench") - m("A", T, "pulled_bench")
        if folder in ("data", "merged"):
            if recA == recA and recA >= 0.90:
                d = "eval-only"
            elif recB >= (recA if recA == recA else 0) + 0.05 and (pA != pA or pB >= pA - 0.01) and (bA != bA or bB >= bA - 0.02) and pulled <= 2:
                d = "add"
            else:
                d = "no-add"
        else:
            if pB == pB and pB >= a.min_prec and recB >= a.min_rec and pulled <= 2:
                d = "data"
            elif pB != pB or pB < 0.90 or pulled > 2:
                d = "drop"
            else:
                d = "small" if int(r["n"]) < 1000 else "pending"
        top = collections.Counter()
        for (pr, g), c in took["B"].items():
            if pr == T:
                top[g] += c / n_seeds["B"] - took["A"].get((pr, g), 0) / n_seeds["A"]
        steals = " ".join(f"{g}:{c:.1f}" for g, c in top.most_common(3) if c > 0.5)
        out.append([L, folder, T, d, f"{recA:.3f}", f"{recB:.3f}", f"{bA:.3f}", f"{bB:.3f}", f"{pA:.3f}", f"{pB:.3f}", f"{pulled:.1f}", steals])
    with open(a.out, "w") as o:
        o.write("label\tfolder\ttarget\tdecision\trecA\trecB\tbenchA\tbenchB\tprecA\tprecB\tpulled\tsteals\n")
        for x in out:
            o.write("\t".join(x) + "\n")
    print(collections.Counter((x[1], x[3]) for x in out))
    # benchmarked labels that lose F1
    print("\nbenchmarked labels with F1 B - A < -0.01:")
    for lab in sorted(set(stat["A"]) | set(stat["B"])):
        if not stat["A"][lab]["bench_n"]:
            continue
        f = {}
        for x in "AB":
            s = stat[x][lab]
            tp = s["bench_tp"]; fn = s["bench_n"] - tp; fp = s["pulled_bench"]
            pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
            f[x] = 2 * pr * rc / (pr + rc) if pr + rc else 0
        if f["B"] - f["A"] < -0.01:
            lost = collections.Counter()
            for (pr_, g), c in took["B"].items():
                if g == lab:
                    lost[pr_] += c / n_seeds["B"] - took["A"].get((pr_, g), 0) / n_seeds["A"]
            print(f"  {lab:10s} {f['A']:.3f} -> {f['B']:.3f}  lines now to: " + " ".join(f"{k}:{v:.1f}" for k, v in lost.most_common(3) if v > 0.5))


if __name__ == "__main__":
    main()
