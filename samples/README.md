# Samples

The top-rated takes. Every clip is theme A, then the interruption B, then the model's response. In the `online` and `overall` clips a low beep marks the start of B and a high beep marks the start of the response.

File names use the project's method names: `aria-short-lora` = transition (short), `aria-long-lora` = transition (long), `cfg-sched` = scheduled classifier-free guidance. `dpatNN` is a piece from the listening tests; `exN` and `swN` are offline-evaluation cases (see `examples/`).

**`overall-best/`**: the three clips with the strongest combined evidence. Both raters said the response returns to the theme in the yes/no study. The same method and piece won its pairwise comparisons under both raters. The method also leads the offline metrics. All three are transition (long).

| File | Evidence |
|---|---|
| `1_aria-long-lora_dpat03_5of6.mp3` | both yes; won 5 of 6 pairwise judgments |
| `2_aria-long-lora_dpat08_4of4.mp3` | both yes; won 4 of 4 |
| `3_aria-long-lora_dpat01_3of4.mp3` | both yes; won 3 of 4 |

**`online-best/`**: clips from the yes/no study that both raters independently judged as returning to the theme. They come from the two fine-tunes and from cfg-sched, the best method that needs no training.

**`offline-best/`**: offline takes (MIDI and MP3) with the largest specificity gap:

| File | Spec. gap | Theme |
|---|---|---|
| `aria-long-lora_ex2_t2_skygap0.36` | +0.36 | Jesu, Joy of Man's Desiring (BWV 147) |
| `aria-short-lora_ex1_t0_skygap0.32` | +0.32 | Solfeggio in C minor (C.P.E. Bach, H.220) |
| `aria-long-lora_sw3_t1_skygap0.32` | +0.32 | Capriccio in B-flat major (BWV 992) |
| `aria-short-lora_sw5_t0_skygap0.26` | +0.26 | Partita No. 1 in B-flat major (BWV 825) |
