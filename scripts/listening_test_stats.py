#!/usr/bin/env python
"""Online columns of Table 1 and the agreement statistics, from the raw ratings.

    python scripts/listening_test_stats.py

* yes/no study (``*-blindconv.json``): per-method share of "returns to the theme"
* pairwise study (``*-blindpair.json``): per-method win-rate, ties as half a win
* Cohen's kappa between raters on the pairwise study (3 categories, and with ties dropped)
* Spearman rho between the offline return rate and the pooled yes-rate across methods,
  with an exact permutation p-value
"""
import glob
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RATINGS = os.path.join(ROOT, "listening_tests", "ratings")
sys.path.insert(0, ROOT)

RAW_NAMES = {"aria-short-lora": "transition-short", "aria-long-lora": "transition-long",
             "cont2-short-partial": "cont2"}
ORDER = ["base", "snip", "cfg-static", "cfg-sched", "transition-short", "transition-long", "cont2"]


def name(m):
    return RAW_NAMES.get(m, m)


def load(test):
    out = {}
    for f in sorted(glob.glob(os.path.join(RATINGS, f"*-{test}.json"))):
        out[os.path.basename(f).split("-")[0]] = json.load(open(f))
    return out


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe), po


def offline_return_rates():
    from aria_structure.metrics import notes_of, score_takes
    takes = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "offline_takes", "*", "*.mid"))):
        case, k = os.path.basename(f)[:-4].rsplit("_t", 1)
        takes.append((name(os.path.basename(os.path.dirname(f))), case, int(k), notes_of(f)))
    by = defaultdict(list)
    for r in score_takes(takes, 11.2):
        by[r["method"]].append(r["ret"])
    return {m: float(np.mean(v)) for m, v in by.items()}


def main():
    conv, pair = load("blindconv"), load("blindpair")
    print(f"raters: yes/no {sorted(conv)}, pairwise {sorted(pair)}\n")

    yes = defaultdict(list)
    for rows in conv.values():
        for r in rows:
            yes[name(r["method"])].append(r["rating"])
    wins, seen = defaultdict(float), defaultdict(int)
    for rows in pair.values():
        for r in rows:
            left, right = name(r["left"]), name(r["right"])
            seen[left] += 1
            seen[right] += 1
            if r["choice"] == "left":
                wins[left] += 1
            elif r["choice"] == "right":
                wins[right] += 1
            else:
                wins[left] += 0.5
                wins[right] += 0.5
    print(f"{'method':18s} {'return (yes)':>13s} {'n':>3s} {'win-rate':>9s} {'n':>3s}")
    for m in ORDER:
        print(f"{m:18s} {100 * np.mean(yes[m]):12.1f}% {len(yes[m]):3d} "
              f"{wins[m] / seen[m]:9.2f} {seen[m]:3d}")

    print()
    key = lambda r: (r["pattern"], r["left"], r["right"])  # noqa: E731
    for r1, r2 in itertools.combinations(sorted(pair), 2):
        a = {key(r): r["choice"] for r in pair[r1]}
        b = {key(r): r["choice"] for r in pair[r2]}
        common = sorted(set(a) & set(b))
        k3, raw = kappa([a[c] for c in common], [b[c] for c in common])
        no_tie = [c for c in common if a[c] != "tie" and b[c] != "tie"]
        k2, _ = kappa([a[c] for c in no_tie], [b[c] for c in no_tie])
        print(f"pairwise agreement {r1} vs {r2}: kappa = {k3:.2f} over {len(common)} "
              f"({100 * raw:.0f}% raw); {k2:.2f} excluding ties ({len(no_tie)})")

    off = offline_return_rates()
    x = np.array([off[m] for m in ORDER])
    y = np.array([np.mean(yes[m]) for m in ORDER])
    rho = spearmanr(x, y).statistic
    rx, ry = rankdata(x), rankdata(y)
    null = [np.corrcoef(rx, np.array(p))[0, 1] for p in itertools.permutations(ry)]
    p = float(np.mean([v >= rho - 1e-12 for v in null]))
    print(f"offline return vs pooled human yes-rate: Spearman rho = {rho:.2f}, "
          f"exact one-sided permutation p = {p:.3f} (n = {len(ORDER)} methods)")


if __name__ == "__main__":
    main()
