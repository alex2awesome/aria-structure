# Aria-Structure

Code, model weights and listening-test materials for **Aria-Structure: Methods for Structural Reasoning in Music** (Dario Soatto\*, Alexander Spangher\*, Matthew Caren, Judy Fan, Diyi Yang; \* equal contribution).

A player performs a theme **A** on the piano and the model continues it. The player then interrupts with a new idea **B**. The model has to respond by developing B and finding its way back to A, producing an A-B-A form in a single left-to-right pass. The base model is [Aria](https://github.com/EleutherAI/aria), EleutherAI's 650M-parameter autoregressive model of expressive solo-piano MIDI. Aria was not trained to handle interruptions. This repository implements the three families of methods the paper compares for teaching it to:

1. **Context surgery**: edit the model's context between generation steps.
2. **Classifier-free guidance (CFG)**: mix a theme-conditioned and an interruption-conditioned logit stream, with the mixing weight following a schedule.
3. **Fine-tuning on mined interruptions**: train Aria on real performances that have been cut to look like a player interrupting.

<p align="center">
  <img src="assets/figure1.png" alt="Three approaches to real-time A-B-A generation: heuristic cut-and-paste, classifier-free guidance, and fine-tuning on synthetic interruption data" width="720">
</p>

**Figure 1 (from the paper).** Three approaches to real-time A-B-A generation. The user plays theme A and the model continues it. The user then interrupts with theme B, and the approaches differ in what happens next.
- **(1) Context surgery**, shown here in its cut-and-paste form: the model continues from B alone for a random number of measures, then theme A is spliced back in verbatim. The variant evaluated in the paper and implemented here, `snip`, is its mirror image: it deletes B from the model's context.
- **(2) Classifier-free guidance:** the next-token logits are interpolated between the B-continuation context and the theme-A context. The guidance weight γ(t) rises on a schedule, so generation is steered progressively back to A.
- **(3) Fine-tuning:** sections of existing MIDI performances are tagged, and the first A-section is truncated so that B₁ arrives early, like a player interruption. Aria is then fine-tuned on the resulting sequences.

| | |
|---|---|
| Listen | [`samples/`](samples/): the top-rated takes from the paper, as MP3 and MIDI |
| Weights | [huggingface.co/alex2awesome/aria-structure](https://huggingface.co/alex2awesome/aria-structure) |
| Listening tests | [`listening_tests/`](listening_tests/): ratings and manifests; the test pages and audio are on the Hugging Face repo |
| Base model | [`loubb/aria-medium-base`](https://huggingface.co/loubb/aria-medium-base) (`model-gen.safetensors`) |

## The seven methods

| Method | Family | What it does | Weights |
|---|---|---|---|
| `base` | control | Continues `[A][B]` with no steering; tends to wander off with B. | base Aria |
| `snip` | context surgery | Continues B for a moment (the listener hears it), then deletes B and that continuation from the context, so the model resumes A as if it was never interrupted. | base Aria |
| `cfg-static` | CFG | Mixes the logits of the `[A]` stream and the `[A][B]` stream with a constant weight (gamma = 1). | base Aria |
| `cfg-sched` | CFG | Same two streams; gamma follows an ease-in-out schedule that holds on B for the first 35% of the response and reaches A by 85%. | base Aria |
| `transition-short` | fine-tune | Trained on A/B/A structures mined from Aria's own pretraining performances, with an `<INT>` token at the moment the interruption starts; ~4 s interruptions. | `transition-short.safetensors` |
| `transition-long` | fine-tune | Same recipe with ~18 s interruptions. | `transition-long.safetensors` |
| `cont2` | fine-tune | Trained on score-aligned performances (PianoCoRe-A) with sections found by COSIATEC, and a `<RETURN>` cue token. This is the baseline the mined-data fine-tunes replace. | `cont2.safetensors` |

The CFG update at step t is `logits = logits[A][B] + gamma(t) * (logits[A] - logits[A][B])`. Both streams also see the tokens generated so far. See [`aria_structure/guidance.py`](aria_structure/guidance.py) for the code and the schedules (`const`, `ramp`, `smoothstep`).

## Results (Table 1 of the paper)

| Method | Spec. gap ↑ | Return (offline) ↑ | Leap (semitones) ↓ | Return (listeners) ↑ | Win-rate ↑ |
|---|---|---|---|---|---|
| base | +0.07 | 58% | 6.6 | 33% | 0.40 |
| snip | +0.03 | 58% | 6.3 | 38% | 0.46 |
| cfg-static | +0.03 | 67% | **4.4** | 58% | 0.50 |
| cfg-sched | +0.05 | 50% | 6.1 | 42% | **0.75** |
| transition-short | **+0.15** | **92%** | 5.4 | 63% | 0.64 |
| transition-long | +0.10 | 71% | 6.4 | **67%** | **0.75** |
| cont2 | +0.03 | 42% | 6.7 | 8% | 0.12 |

**Offline columns.** These come from 24 takes per method (8 pieces × 3 takes). The *specificity gap* is the similarity of the response's last 10 s to its own theme A, minus its mean similarity to the themes of the other pieces. Similarity is overlap of the skyline melody's interval pairs, and subtracting the other themes stops generic material from scoring. *Return* is the share of takes whose final window stays similar to A. *Leap* is the mean melodic interval of the response.

**Listener columns.** These come from two blind studies over 12 held-out pieces: a yes/no study ("does the response return to the opening theme?") and a pairwise forced-choice study, where ties count as half a win.

Every number above can be recomputed from this repository:

```bash
python scripts/score_offline_takes.py     # offline columns, from results/offline_takes/
python scripts/listening_test_stats.py    # listener columns, Cohen's kappa, offline-vs-listener correlation
```

## Installation

You need Python 3.11 or newer. Generation runs on an NVIDIA GPU (CUDA) or on Apple Silicon (MPS); about 4 GB of memory is enough for one model at a time.

```bash
git clone https://github.com/alex2awesome/aria-structure && cd aria-structure
pip install -e .
# pin the tokenizer to the version the paper used (Aria's own dependency pulls the latest one)
pip install --no-deps --force-reinstall \
  "ariautils @ git+https://github.com/EleutherAI/aria-utils.git@4ed0749d2d70918610f03a5316bf283479ff9d09"
```

`pip install -e .` installs Aria at commit [`c2f67bc`](https://github.com/EleutherAI/aria/commit/c2f67bc90b49335543c0249fe00fb84a9337faf8). The scoring scripts need only `numpy`, `scipy` and `pretty_midi`.

## Quick start

Generate a response to a theme and an interruption with every method. The weights download from Hugging Face on first use.

```bash
python scripts/generate.py \
  --theme examples/example1_theme.mid --interrupt examples/example1_interrupt.mid \
  --method all --out takes/
```

Each output file in `takes/` holds the context (8 s of A, then 3 s of B) followed by the response. To compare a subset, pass `--method transition-short,cfg-sched`. Other useful flags:

- `--takes 3` samples several takes per method.
- `--theme-seconds` and `--interrupt-seconds` change the context lengths.
- `--device mps` (or `cuda`, `cpu`) chooses the device.
- `--weights DIR` loads checkpoints from a local folder instead of downloading.
- `--sf2 piano.sf2` also renders `.wav` files with FluidSynth (you supply the SoundFont).

From Python:

```python
from aria_structure import device
device.use_device()                       # cuda, else mps, else cpu
from aria_structure.methods import Models, run_method
from aria_structure.midi import notes_first, write_take

theme = notes_first("examples/example1_theme.mid", 8.0)
interruption = notes_first("examples/example1_interrupt.mid", 3.0)
models = Models()
context, response = run_method("transition-short", models, theme, interruption, gen_len=220)
write_take(context, response, "take.mid")
```

## Reproducing the paper

**Offline evaluation.** `results/offline_takes/` holds the 168 takes scored in the paper (7 methods × 8 cases × 3 takes, 220 tokens, temperature 0.9, min-p 0.04). Their folder names are the ones used during the project: `aria-short-lora` = `transition-short`, `aria-long-lora` = `transition-long`, `cont2-short-partial` = `cont2`. To sample a fresh set and score it:

```bash
python scripts/reproduce_offline_takes.py --out my_takes
python scripts/score_offline_takes.py my_takes
```

The eight cases are the three Bach theme/interruption pairs in `examples/` and five contexts cut from `examples/sweep_case{1..5}.mid` (A = 0 to 8 s, B = 8 to 11 s). Sampling is stochastic, so new takes will differ from the paper's.

**Listening studies.** See [`listening_tests/README.md`](listening_tests/README.md). The test pages and their 158 audio clips are on the Hugging Face repo (`listening_tests/*.tar.gz`). The pages run locally with `python -m http.server`.

**Fine-tuning.** See [`training/README.md`](training/README.md) for the two data recipes.

## Repository layout

```
aria_structure/      the methods: surgery.py, guidance.py, methods.py, models.py, metrics.py, midi.py, device.py
scripts/             generate.py, reproduce_offline_takes.py, score_offline_takes.py, listening_test_stats.py
examples/            Bach theme/interruption pairs and the five sweep contexts used in the offline evaluation
results/             the paper's offline takes
listening_tests/     ratings (two raters, both studies) and the study manifests
samples/             top-rated takes, as MP3 and MIDI
training/            the fine-tuning data recipes
```

## Citation

```bibtex
@misc{soatto2026ariastructure,
  title  = {Aria-Structure: Methods for Structural Reasoning in Music},
  author = {Soatto, Dario and Spangher, Alexander and Caren, Matthew and Fan, Judy and Yang, Diyi},
  year   = {2026},
  note   = {Preprint}
}
```

Please also cite Aria: Bradshaw et al., *Scaling Self-Supervised Representation Learning for Symbolic Piano Performance* (2025).

## License

Apache-2.0, the same license as Aria. The fine-tuned checkpoints are derived from Aria's `model-gen.safetensors` (Apache-2.0, EleutherAI).
