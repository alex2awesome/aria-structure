# Offline takes

The 168 takes scored in Table 1: 7 methods × 8 cases × 3 takes. They were generated with `scripts/reproduce_offline_takes.py` settings: 220 tokens, temperature 0.9, min-p 0.04.

`offline_takes/<method>/<case>_t<k>.mid` holds the context (A for 8 s, then B for 3 s, then a 0.2 s gap) followed by the response. `manifest.jsonl` logs each take. `metrics_rows.json` gives the per-take metrics. Folder names are the project's method names: `aria-short-lora` = `transition-short`, `aria-long-lora` = `transition-long`, `cont2-short-partial` = `cont2`.

Rescore with `python scripts/score_offline_takes.py`.
