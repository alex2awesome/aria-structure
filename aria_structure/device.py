"""Device selection for Aria's CUDA inference stack.

Aria's inference code (``aria.inference.model_cuda`` / ``sample_cuda``) calls
``.cuda()`` directly. On a CUDA machine nothing needs to change. On Apple
Silicon, ``use_device("mps")`` redirects ``.cuda()`` to the MPS device and turns
off the CUDA-only bf16 check, so the same code runs unmodified (fp16).

Call ``use_device`` once, before loading any model.
"""
import os

import torch

DEVICE = "cuda"
FP16 = True


def _redirect(self, *args, **kwargs):
    return self.to(DEVICE)


def use_device(name=None, fp32=False):
    """Select ``cuda`` (default when available), ``mps``, or ``cpu``.

    Returns the device name in use. ``fp32=True`` disables the fp16 cast that is
    otherwise applied on non-CUDA devices (slower, but useful if outputs look
    degenerate on a given backend).
    """
    global DEVICE, FP16
    if name is None:
        name = os.environ.get("ARIA_DEVICE")
    if name is None:
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    DEVICE = name
    FP16 = not fp32
    if name != "cuda":
        torch.Tensor.cuda = _redirect
        torch.nn.Module.cuda = _redirect
        torch.cuda.is_bf16_supported = lambda *a, **k: False
        if fp32:
            import aria.inference.sample_cuda as sample_cuda
            sample_cuda.DTYPE = torch.float32
    return name


def prepare(model):
    """Cast to fp16 on non-CUDA devices (CUDA code paths autocast on their own)."""
    if DEVICE != "cuda" and FP16:
        model = model.half()
    return model.eval()
