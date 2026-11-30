#!/usr/bin/env python
"""Generate responses to a theme and an interruption with any of the seven methods.

    python scripts/generate.py --theme examples/example1_theme.mid \
        --interrupt examples/example1_interrupt.mid --method all --out takes/

Each output MIDI holds the context (A, then B) followed by the response. Pass
``--sf2 path/to/piano.sf2`` to also render .wav files with FluidSynth.
"""
import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from aria_structure import device  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", required=True, help="MIDI file for theme A")
    ap.add_argument("--interrupt", required=True, help="MIDI file for the interruption B")
    ap.add_argument("--theme-seconds", type=float, default=8.0)
    ap.add_argument("--interrupt-seconds", type=float, default=3.0)
    ap.add_argument("--method", default="all", help="a method name, a comma list, or 'all'")
    ap.add_argument("--takes", type=int, default=1)
    ap.add_argument("--gen-len", type=int, default=220, help="response length in tokens")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--weights", default=None,
                    help="folder with model-gen.safetensors and the fine-tunes "
                         "(default: download from Hugging Face)")
    ap.add_argument("--out", default="takes")
    ap.add_argument("--sf2", default=None, help="SoundFont for rendering .wav with fluidsynth")
    args = ap.parse_args()

    device.use_device(args.device)
    from aria_structure.methods import METHODS, Models, run_method
    from aria_structure.midi import notes_first, write_take

    todo = METHODS if args.method == "all" else args.method.split(",")
    theme = notes_first(args.theme, args.theme_seconds)
    interruption = notes_first(args.interrupt, args.interrupt_seconds)
    ms = Models(args.weights)
    os.makedirs(args.out, exist_ok=True)
    for method in todo:
        for k in range(args.takes):
            path = os.path.join(args.out, f"{method}_t{k}.mid")
            ctx, response = run_method(method, ms, theme, interruption, args.gen_len, args.temp)
            if not write_take(ctx, response, path):
                print(f"{method} take {k}: response too short, skipped")
                continue
            print(f"{method} take {k}: {len(response)} notes -> {path}")
            if args.sf2 and shutil.which("fluidsynth"):
                subprocess.run(["fluidsynth", "-ni", "-F", path[:-4] + ".wav", "-r", "44100",
                                args.sf2, path], check=False, capture_output=True)


if __name__ == "__main__":
    main()
