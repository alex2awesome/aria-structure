"""Approach 1: context surgery.

Generation is a single ``continue_from`` call, which allocates a fresh KV cache
and re-prefills the given context, so editing the context between calls needs
no cache surgery. Context edits happen on an ``ariautils`` MidiDict in tick
space; for detokenized dicts (500 ticks per beat at 120 bpm) one tick is one
millisecond. The edited dict is re-tokenized, which regenerates the time and
onset tokens.
"""
import copy


def continue_from(model, tok, context_tokens, n_new, temp=0.98, min_p=0.035,
                  force_end=False):
    """Generate ``n_new`` tokens after ``context_tokens``; return only the new tokens."""
    from aria.inference.sample_cuda import sample_batch

    res = sample_batch(model=model, tokenizer=tok, prompt=list(context_tokens),
                       num_variations=1, max_new_tokens=n_new, temp=temp,
                       min_p=min_p, force_end=force_end)[0]
    gen = res[len(context_tokens):]
    return [t for t in gen if t != tok.pad_tok]


def tokens_to_md(tok, tokens):
    """Detokenize a token list to a MidiDict (adds the prefix, <S> and <E> if missing)."""
    seq = list(tokens)
    if not (isinstance(seq[0], tuple) and seq[0][0] == "prefix"):
        seq = [("prefix", "instrument", "piano"), tok.bos_tok] + seq
    if seq[-1] != tok.eos_tok:
        seq = seq + [tok.eos_tok]
    return tok.detokenize(seq)


def md_to_context(tok, md):
    """Tokenize a MidiDict as a continuation context (no trailing <E>, no dim token)."""
    return tok.tokenize(md, add_dim_tok=False, add_eos_tok=False)


def md_end_tick(md):
    return max((m["data"]["end"] for m in md.note_msgs), default=0)


def md_start_tick(md):
    return min((m["data"]["start"] for m in md.note_msgs), default=0)


def append_md(base, add, gap_ticks=200):
    """Append ``add``'s notes ``gap_ticks`` after the end of ``base``.

    Returns ``(merged, b_start_tick, b_end_tick)``.
    """
    out = copy.deepcopy(base)
    shift = md_end_tick(base) + gap_ticks - md_start_tick(add)
    b_start = md_end_tick(base) + gap_ticks
    for m in add.note_msgs:
        nm = copy.deepcopy(m)
        nm["data"]["start"] += shift
        nm["data"]["end"] += shift
        nm["tick"] = nm["data"]["start"]
        out.note_msgs.append(nm)
    out.note_msgs.sort(key=lambda m: m["tick"])
    return out, b_start, md_end_tick(out)


def delete_time_range(md, start_tick, end_tick, close_gap=True):
    """Drop notes starting in ``[start_tick, end_tick)``.

    With ``close_gap``, later notes slide earlier by the removed span, so the
    model sees a context in which the deleted passage never happened.
    """
    span = end_tick - start_tick
    kept = []
    for m in md.note_msgs:
        s = m["data"]["start"]
        if start_tick <= s < end_tick:
            continue
        nm = copy.deepcopy(m)
        if close_gap and s >= end_tick:
            nm["data"]["start"] -= span
            nm["data"]["end"] -= span
            nm["tick"] = nm["data"]["start"]
        kept.append(nm)
    out = copy.deepcopy(md)
    out.note_msgs = sorted(kept, key=lambda m: m["tick"])
    return out


def snip(model, tok, ctx_a, ctx_b, n_new, temp=0.9, min_p=0.04, b_tokens=110):
    """The *snip* variant.

    The model first continues the interruption B (``b_tokens`` tokens, which the
    listener hears); B and that continuation are then deleted from the context,
    and the model continues from A alone, as if it had never been interrupted.

    Returns ``(heard_md, response_tokens)``: ``heard_md`` is A + B + the
    B-continuation as the listener heard it.
    """
    md_a = tokens_to_md(tok, list(ctx_a))
    md_b = tokens_to_md(tok, list(ctx_b))
    md_ab, b_start, b_end = append_md(md_a, md_b, gap_ticks=200)
    ctx_ab = md_to_context(tok, md_ab)
    cont_b = continue_from(model, tok, list(ctx_ab), n_new=b_tokens, temp=temp, min_p=min_p)
    heard = tokens_to_md(tok, list(ctx_ab) + list(cont_b))
    snipped = delete_time_range(heard, b_start, b_end, close_gap=True)
    response = continue_from(model, tok, list(md_to_context(tok, snipped)), n_new=n_new,
                             temp=temp, min_p=min_p)
    return heard, response
