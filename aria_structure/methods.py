"""The seven method variants evaluated in the paper (Table 1), with the settings used.

    base              control: unsteered continuation of [A][B]
    snip              context surgery: continue B, then delete B from the context
    cfg-static        classifier-free guidance toward [A], constant gamma = 1
    cfg-sched         classifier-free guidance on smoothstep(hold=0.35, arrive=0.85)
    transition-short  fine-tune with <INT> at B's onset, ~4 s interruptions
    transition-long   fine-tune with <INT> at B's onset, ~18 s interruptions
    cont2             fine-tune on aligned score-performance data, <RETURN> cue

Every method receives the theme A and the interruption B as note lists and
returns ``(context_notes, response)``: the context as the listener heard it
(pretty_midi notes) and the generated response as ``(pitch, start, end)``.
"""
import pretty_midi

from . import device, guidance, models, surgery
from .midi import int_context, md_to_notes, splice, to_tokens

METHODS = ["base", "snip", "cfg-static", "cfg-sched",
           "transition-short", "transition-long", "cont2"]

# Names used in the saved takes, listening-test manifests and ratings.
RAW_NAMES = {"aria-short-lora": "transition-short", "aria-long-lora": "transition-long",
             "cont2-short-partial": "cont2"}

CFG_SCHED = dict(hold=0.35, arrive=0.85, gmax=1.0)
CFG_STATIC_GAMMA = 1.0
MIN_P = 0.04


class Models:
    """Loads the base model and fine-tunes on first use."""

    def __init__(self, local_dir=None):
        self.local_dir = local_dir
        self._base = None
        self._ft = {}
        # base-model methods use the tokenizer with <RETURN> added, as in the paper's runs
        self.base_tok = models.tokenizer("<RETURN>")

    @property
    def base(self):
        if self._base is None:
            self._base = models.load_base(self.local_dir)
        return self._base

    def finetune(self, method):
        if method not in self._ft:
            self._ft[method] = models.load_finetune(method, self.local_dir)
        return self._ft[method]


def run_method(method, ms, theme, interruption, gen_len=220, temp=0.9):
    method = RAW_NAMES.get(method, method)
    tok = ms.base_tok
    ctx_notes = splice([theme, interruption])

    if method == "snip":
        heard, response = surgery.snip(ms.base, tok, to_tokens(tok, theme),
                                       to_tokens(tok, interruption), n_new=gen_len,
                                       temp=temp, min_p=MIN_P)
        heard_notes = [pretty_midi.Note(70, p, s, e) for p, s, e in md_to_notes(heard)]
        return heard_notes, md_to_notes(surgery.tokens_to_md(tok, response))

    if method == "base":
        gen = surgery.continue_from(ms.base, tok, to_tokens(tok, ctx_notes), n_new=gen_len,
                                    temp=temp, min_p=MIN_P)
    elif method in ("cfg-static", "cfg-sched"):
        schedule = (guidance.const(CFG_STATIC_GAMMA) if method == "cfg-static"
                    else guidance.smoothstep(**CFG_SCHED))
        gen = guidance.continue_from_cfg(ms.base, tok, to_tokens(tok, theme),
                                         to_tokens(tok, ctx_notes), n_new=gen_len,
                                         gamma_fn=schedule, temp=temp, min_p=MIN_P,
                                         device=device.DEVICE)
    elif method == "cont2":
        model, tok = ms.finetune(method)
        gen = surgery.continue_from(model, tok, to_tokens(tok, ctx_notes) + ["<RETURN>"],
                                    n_new=gen_len, temp=temp, min_p=MIN_P)
    elif method in ("transition-short", "transition-long"):
        model, tok = ms.finetune(method)
        gen = surgery.continue_from(model, tok, int_context(tok, theme, interruption),
                                    n_new=gen_len, temp=temp, min_p=MIN_P)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return ctx_notes, md_to_notes(surgery.tokens_to_md(tok, gen))
