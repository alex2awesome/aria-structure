"""Offline metrics (Table 1, offline columns).

Each take is a MIDI file holding the context (theme A for the first 8 s, then
the interruption B) followed by the model's response. Per take:

    late          = notes in the final 10 s of the take (and after the context)
    similarity    = skyline-melody similarity: Jaccard overlap of consecutive
                    interval pairs on the skyline (top-note) melody
    spec. gap     = sim(late, A of this piece) - mean sim(late, A of each other piece)
    return        = sim(late, A of this piece) >= 0.10
    leap          = mean absolute interval (semitones) of the response's skyline melody

The specificity gap compares against themes of *other* pieces so that generic
material, which resembles every theme, scores zero. ``chroma_gap`` is the same
gap computed on pitch-class histograms (cosine), reported for reference.
"""
import numpy as np
import pretty_midi

THEME_END = 8.0      # A occupies the first 8 s of every take
LATE_WINDOW = 10.0   # the return is judged on the final 10 s
RETURN_THRESHOLD = 0.10


def interval_pairs(pitches):
    iv = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
    return set((iv[i], iv[i + 1]) for i in range(len(iv) - 1))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def chroma(pitches):
    h = np.zeros(12)
    for p in pitches:
        h[int(p) % 12] += 1
    return h / h.sum() if h.sum() else h


def cosine(u, v):
    d = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / d) if d else 0.0


def skyline(pitches, onsets, bin_s=0.15):
    """Top note per 150 ms onset bin, with immediate repeats removed."""
    if len(pitches) < 2:
        return list(pitches)
    o = np.asarray(onsets, float)
    bins = np.floor((o - o.min()) / bin_s).astype(int)
    top = {}
    for b, p in zip(bins, pitches):
        if b not in top or p > top[b]:
            top[b] = int(p)
    line = [top[k] for k in sorted(top)]
    out = [line[0]]
    for x in line[1:]:
        if x != out[-1]:
            out.append(x)
    return out


def notes_of(path):
    pm = pretty_midi.PrettyMIDI(path)
    return sorted((n for inst in pm.instruments for n in inst.notes),
                  key=lambda n: (n.start, n.pitch))


def window(notes, t0, t1):
    sel = [n for n in notes if t0 <= n.start < t1]
    return [n.pitch for n in sel], [n.start for n in sel]


def mean_leap(notes, t0):
    line = skyline(*window(notes, t0, 1e9))
    if len(line) < 2:
        return None
    return float(np.mean([abs(line[i + 1] - line[i]) for i in range(len(line) - 1)]))


def score_takes(takes, response_start):
    """Score takes given as ``[(method, case, take, notes)]``.

    ``response_start`` is the time (s) at which responses begin (A + B + gap).
    Each case's theme A is compared against the themes of all other cases.
    """
    themes = {}
    for _, case, _, notes in takes:
        themes.setdefault(case, window(notes, 0, THEME_END))
    rows = []
    for method, case, take, notes in takes:
        ps_a, on_a = window(notes, 0, THEME_END)
        end = max(n.start for n in notes)
        ps_l, on_l = window(notes, max(response_start, end - LATE_WINDOW), 1e9)
        if len(ps_l) < 4 or len(ps_a) < 4:
            continue
        late_sky = interval_pairs(skyline(ps_l, on_l))
        sky = jaccard(late_sky, interval_pairs(skyline(ps_a, on_a)))
        chr_ = cosine(chroma(ps_l), chroma(ps_a))
        other_sky = [jaccard(late_sky, interval_pairs(skyline(p, o)))
                     for c, (p, o) in themes.items() if c != case]
        other_chr = [cosine(chroma(ps_l), chroma(p)) for c, (p, _) in themes.items() if c != case]
        rows.append(dict(method=method, case=case, take=take,
                         chr_corr=chr_, sky_corr=sky,
                         chr_gap=chr_ - float(np.mean(other_chr)),
                         sky_gap=sky - float(np.mean(other_sky)),
                         ret=int(sky >= RETURN_THRESHOLD),
                         leap=mean_leap(notes, response_start)))
    return rows
