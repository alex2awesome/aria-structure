#!/usr/bin/env python
"""Offline columns of Table 1 from a folder of takes (default: the paper's takes).

    python scripts/score_offline_takes.py [results/offline_takes]

Takes are ``<folder>/<method>/<case>_t<k>.mid``; responses start at 11.2 s
(A 8 s + B 3 s + 0.2 s gap).
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from aria_structure.metrics import notes_of, score_takes  # noqa: E402

RAW_NAMES = {"aria-short-lora": "transition-short", "aria-long-lora": "transition-long",
             "cont2-short-partial": "cont2"}
ORDER = ["base", "snip", "cfg-static", "cfg-sched", "transition-short", "transition-long", "cont2"]
RESPONSE_START = 11.2


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "offline_takes")
    takes = []
    for f in sorted(glob.glob(os.path.join(folder, "*", "*.mid"))):
        method = os.path.basename(os.path.dirname(f))
        case, k = os.path.basename(f)[:-4].rsplit("_t", 1)
        takes.append((RAW_NAMES.get(method, method), case, int(k), notes_of(f)))
    rows = score_takes(takes, RESPONSE_START)
    print(f"{len(takes)} takes, {len({t[1] for t in takes})} cases\n")
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    print(f"{'method':18s} {'n':>3s} {'spec. gap':>10s} {'return':>7s} {'leap':>6s} {'chroma gap':>11s}")
    for m in ORDER + sorted(set(by) - set(ORDER)):
        rs = by.get(m)
        if not rs:
            continue
        leaps = [r["leap"] for r in rs if r["leap"] is not None]
        print(f"{m:18s} {len(rs):3d} {np.mean([r['sky_gap'] for r in rs]):+10.3f} "
              f"{100 * np.mean([r['ret'] for r in rs]):6.1f}% {np.mean(leaps):6.1f} "
              f"{np.mean([r['chr_gap'] for r in rs]):+11.3f}")


if __name__ == "__main__":
    main()
