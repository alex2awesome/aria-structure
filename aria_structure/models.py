"""Loading the frozen base model and the fine-tuned checkpoints.

The base model is EleutherAI's Aria generative checkpoint
(``model-gen.safetensors`` in ``loubb/aria-medium-base``, Apache-2.0). The
fine-tunes released with the paper live in ``alex2awesome/aria-structure``.
Pass ``local_dir`` (or set ``ARIA_STRUCTURE_WEIGHTS``) to load from a folder
holding the same file names instead of downloading.
"""
import os

from ariautils.tokenizer import AbsTokenizer

from . import device

BASE_REPO, BASE_FILE = "loubb/aria-medium-base", "model-gen.safetensors"
FT_REPO = "alex2awesome/aria-structure"

# method name -> (checkpoint file in FT_REPO, special token the model was trained with)
FINETUNES = {
    "transition-short": ("transition-short.safetensors", "<INT>"),
    "transition-long": ("transition-long.safetensors", "<INT>"),
    "cont2": ("cont2.safetensors", "<RETURN>"),
}


def tokenizer(special=None):
    """Aria's AbsTokenizer, optionally with one added special token."""
    tok = AbsTokenizer()
    if special:
        tok.add_tokens_to_vocab([special])
    return tok


def _path(repo, filename, local_dir=None):
    local_dir = local_dir or os.environ.get("ARIA_STRUCTURE_WEIGHTS")
    if local_dir and os.path.exists(os.path.join(local_dir, filename)):
        return os.path.join(local_dir, filename)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, filename=filename)


def load_base(local_dir=None):
    """Frozen base Aria (powers base, snip, cfg-static and cfg-sched)."""
    from aria.run import _load_inference_model_torch

    model = _load_inference_model_torch(
        checkpoint_path=_path(BASE_REPO, BASE_FILE, local_dir),
        config_name="medium", strict=False)
    return device.prepare(model)


def load_finetune(method, local_dir=None):
    """One of the paper's fine-tunes; returns ``(model, tokenizer)``."""
    from aria.config import load_model_config
    from aria.inference.model_cuda import TransformerLM
    from aria.model import ModelConfig
    from safetensors.torch import load_file

    filename, special = FINETUNES[method]
    tok = tokenizer(special)
    cfg = ModelConfig(**load_model_config("medium"))
    cfg.set_vocab_size(tok.vocab_size)
    model = TransformerLM(cfg)
    model.load_state_dict(load_file(_path(FT_REPO, filename, local_dir)), strict=True)
    return device.prepare(model), tok
