# Fine-tuning data and training

Both fine-tune families teach Aria the shape [theme, interruption, grounded return]. No such dataset existed, so both build one from real performances.

## `transition-short` / `transition-long` (mined from raw performances)

1. Propose A/B/A restatements in Aria's own pretraining corpus of raw piano performances (Aria-MIDI) with a transposition-invariant self-similarity matrix.
2. Keep only clean structures, using a strict chroma-and-melody gate.
3. Truncate the first A-section so that B arrives early, which is exactly what a player interruption looks like to the model. Insert an `<INT>` token at the moment B begins. There is no return cue: the model learns when to come home.
4. Fine-tune Aria on the resulting sequences in two regimes: short (~4 s) and long (~18 s) interruptions.

At inference, `<INT>` goes where the tokens of [A|B] first diverge from the tokens of A alone (`aria_structure.midi.int_context`).

## `cont2` (score-aligned performances)

1. Take note-aligned score-performance pairs (PianoCoRe-A, mostly in Aria's distribution).
2. Run exact point-set pattern discovery (COSIATEC) on the clean scores to tag sectional structure.
3. Warp the section boundaries onto the human performance through the per-note alignment.
4. Truncate the first A-section and take the performer's real, continuous B-to-A window as the target, with a `<RETURN>` cue token at the cut.

The aligned corpus is small, and this fine-tune does not beat the base model (Table 1). Stitching A/B/A fragments together as targets taught the model to produce garbled output, and the continuous target fixes that.

## Status

The data-construction and training scripts for both recipes are being prepared for release in this folder. The trained checkpoints are on [Hugging Face](https://huggingface.co/alex2awesome/aria-structure).
