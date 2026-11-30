"""MIDI helpers: cutting themes, splicing A and B, tokenizing, writing takes."""
import os
import tempfile

import pretty_midi
from ariautils.midi import MidiDict


def _sorted_notes(path):
    pm = pretty_midi.PrettyMIDI(path)
    notes = sorted((n for inst in pm.instruments for n in inst.notes), key=lambda n: n.start)
    if not notes:
        raise ValueError(f"no notes in {path}")
    return notes


def notes_first(path, seconds):
    """The first ``seconds`` of a MIDI file (by onset), shifted to start at 0."""
    notes = _sorted_notes(path)
    t0 = notes[0].start
    return [pretty_midi.Note(n.velocity, n.pitch, n.start - t0, n.end - t0)
            for n in notes if n.start - t0 < seconds]


def notes_window(path, lo, hi):
    """Notes with onset in ``[lo, hi)`` seconds, shifted to start at 0."""
    window = [n for n in _sorted_notes(path) if lo <= n.start < hi]
    t0 = window[0].start
    return [pretty_midi.Note(n.velocity, n.pitch, n.start - t0, n.end - t0) for n in window]


def splice(segments):
    """Concatenate note lists, each starting where the previous one ends."""
    out, cursor = [], 0.0
    for seg in segments:
        if not seg:
            continue
        shift = cursor - min(n.start for n in seg)
        out += [pretty_midi.Note(n.velocity, n.pitch, n.start + shift, n.end + shift)
                for n in seg]
        cursor = max(n.end for n in out)
    return out


def to_tokens(tok, notes):
    """Tokenize a note list (via a 120-bpm MIDI file) as a continuation context."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(0)
    inst.notes = list(notes)
    pm.instruments.append(inst)
    fd, path = tempfile.mkstemp(suffix=".mid")
    os.close(fd)
    try:
        pm.write(path)
        return tok.tokenize(MidiDict.from_midi(path), add_dim_tok=False, add_eos_tok=False)
    finally:
        os.remove(path)


def int_context(tok, theme, interruption):
    """Context for the ``<INT>`` fine-tunes: tokens of [A|B] with ``<INT>`` inserted
    where they first diverge from the tokens of A alone, i.e. at B's onset."""
    t_a = to_tokens(tok, theme)
    t_ab = to_tokens(tok, splice([theme, interruption]))
    i = 0
    while i < min(len(t_a), len(t_ab)) and t_a[i] == t_ab[i]:
        i += 1
    return t_ab[:i] + ["<INT>"] + t_ab[i:]


def md_to_notes(md):
    """MidiDict -> list of (pitch, start_s, end_s), sorted by onset."""
    msgs = sorted(md.note_msgs, key=lambda m: m["data"]["start"])
    return [(int(m["data"]["pitch"]), m["data"]["start"] / 1000.0, m["data"]["end"] / 1000.0)
            for m in msgs]


def write_take(context_notes, response, path, gap=0.2, min_notes=4):
    """Write context followed by the response (``(pitch, start, end)`` tuples).

    The response starts ``gap`` seconds after the last context note ends. Returns
    False (and writes nothing) if the response has fewer than ``min_notes`` notes.
    """
    if len(response) < min_notes:
        return False
    ctx_end = max(n.end for n in context_notes) + gap
    g0 = response[0][1]
    notes = [pretty_midi.Note(70, n.pitch, n.start, n.end) for n in context_notes]
    notes += [pretty_midi.Note(70, p, s - g0 + ctx_end, e - g0 + ctx_end) for p, s, e in response]
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    inst = pretty_midi.Instrument(0)
    inst.notes = notes
    pm.instruments.append(inst)
    pm.write(path)
    return True
