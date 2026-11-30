#!/usr/bin/env python
"""Regenerate the offline evaluation takes: 7 methods x 8 cases x 3 takes.

Cases: the three Bach examples in ``examples/`` (A = first 8 s of the theme
file, B = first 3 s of the interruption file) and five contexts cut from
``examples/sweep_case{1..5}.mid`` (A = 0-8 s, B = 8-11 s). Sampling is
stochastic, so a rerun gives new takes; the takes scored in the paper are in
``results/offline_takes/``.

    python scripts/reproduce_offline_takes.py --out my_takes
    python scripts/score_offline_takes.py my_takes
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from aria_structure import device  # noqa: E402

A_SEC, B_SEC = 8.0, 3.0


def cases():
    from aria_structure.midi import notes_first, notes_window
    ex = os.path.join(ROOT, "examples")
    out = {}
    for i in (1, 2, 3):
        out[f"ex{i}"] = (notes_first(os.path.join(ex, f"example{i}_theme.mid"), A_SEC),
                         notes_first(os.path.join(ex, f"example{i}_interrupt.mid"), B_SEC))
    for i in (1, 2, 3, 4, 5):
        p = os.path.join(ex, f"sweep_case{i}.mid")
        out[f"sw{i}"] = (notes_window(p, 0.0, A_SEC), notes_window(p, A_SEC, A_SEC + B_SEC))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="offline_takes")
    ap.add_argument("--takes", type=int, default=3)
    ap.add_argument("--gen-len", type=int, default=220)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--methods", default="all")
    ap.add_argument("--device", default=None)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    device.use_device(args.device)
    from aria_structure.methods import METHODS, Models, run_method
    from aria_structure.midi import write_take

    todo = METHODS if args.methods == "all" else args.methods.split(",")
    ms = Models(args.weights)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "manifest.jsonl"), "a") as man:
        for case, (theme, interruption) in cases().items():
            for method in todo:
                os.makedirs(os.path.join(args.out, method), exist_ok=True)
                for k in range(args.takes):
                    path = os.path.join(args.out, method, f"{case}_t{k}.mid")
                    if os.path.exists(path):
                        continue
                    t0 = time.time()
                    ctx, response = run_method(method, ms, theme, interruption,
                                               args.gen_len, args.temp)
                    ok = write_take(ctx, response, path)
                    status = "ok" if ok else "too-few-notes"
                    print(f"[{method}/{case}_t{k}] {status} {len(response)} notes "
                          f"{time.time() - t0:.0f}s", flush=True)
                    man.write(json.dumps(dict(method=method, case=case, take=k,
                                              notes=len(response), status=status,
                                              gen_len=args.gen_len, temp=args.temp)) + "\n")


if __name__ == "__main__":
    main()
