"""Load a released checkpoint into a ``RelSGG`` model.

A released ``model.pth`` holds the EMA weights (as ``model``), the training ``args`` (from which the config is
rebuilt), the backbone's Hugging Face config (so the tower is built without any download, and without the gated DINOv3
repository), and the training predicate names.

Vision Lab change: the file is read with ``torch.load(weights_only=True)``, never with the full unpickler. Besides
plain data and tensors, ``args`` carries two training leftovers: a NumPy array of training-set indices
(``_source_of_index``) and a dtype (``amp_dtype_t``). The dtype is allowed by ``weights_only`` as it is; the four NumPy
names the array needs are mapped to ``_Dropped``, an inert placeholder, so nothing from NumPy (or from anywhere else)
is called while unpickling, and every other global still makes the load fail.
"""
from __future__ import annotations

import json
import os
import tempfile

import torch

from .config import config_from_args
from .model import RelSGG

#: State-dict entries older training checkpoints carry that the model no longer defines; dropped on load.
OBSOLETE_KEYS = ("vocab_head.gate_u", "vocab_head.gate_b", "vocab_head.beta")

#: Buffers whose size depends on the installed vocabulary. They are not loaded: ``set_vocabulary`` replaces them (the
#: released W and alpha hold the 19,103-string training vocabulary; ``W_obj`` is a training-only object table).
VOCAB_SIZED = ("vocab_head.W", "vocab_head.alpha", "W_obj")


class _Dropped:
    """Stands in for a training-time NumPy value in a checkpoint's ``args``: built from nothing, holds nothing."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


#: (placeholder, the global's name in the pickle). A NumPy array pickles as _reconstruct(ndarray, shape, dtype) plus
#: its state; NumPy 2 writes numpy._core, NumPy 1 numpy.core.
_TRAINING_LEFTOVERS = [
    (_Dropped, "numpy._core.multiarray._reconstruct"),
    (_Dropped, "numpy.core.multiarray._reconstruct"),
    (_Dropped, "numpy.ndarray"),
    (_Dropped, "numpy.dtype"),
]


def load_checkpoint(path: str) -> dict:
    """The checkpoint as a dict of plain data and CPU tensors (``weights_only=True``, memory-mapped)."""
    with torch.serialization.safe_globals(_TRAINING_LEFTOVERS):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_state(model: RelSGG, sd: dict, strict: bool = True) -> None:
    """Load ``sd`` into ``model``: obsolete and vocabulary-sized entries are skipped. With ``strict`` any other
    mismatch raises, which is what a release must do."""
    sd = {k: v for k, v in sd.items() if k not in OBSOLETE_KEYS and k not in VOCAB_SIZED}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k not in VOCAB_SIZED]
    if strict and (missing or unexpected):
        raise RuntimeError(f"strict load failed: missing={missing[:6]} unexpected={unexpected[:6]}")
    if missing or unexpected:
        print(f"[relsgg] checkpoint: missing={missing[:4]} unexpected={unexpected[:4]}")


def build_model_from_ckpt(ckpt: dict, weights: str = "ema", strict: bool = True) -> RelSGG:
    """A ``RelSGG`` with the checkpoint's config and weights (``weights``: ``"ema"`` when the checkpoint has them, else
    the raw weights; a released checkpoint stores its EMA weights as ``model``)."""
    a = dict(ckpt["args"] if isinstance(ckpt["args"], dict) else vars(ckpt["args"]))
    cfg = ckpt.get("backbone_config")
    if not cfg:
        raise ValueError("the checkpoint has no embedded backbone_config: not a released RelateAnything model")
    with tempfile.TemporaryDirectory(prefix="ra_backbone_") as d:
        with open(os.path.join(d, "config.json"), "w") as fh:
            json.dump(cfg, fh)
        a["backbone_model"] = d
        model = RelSGG(config_from_args(a, backbone_pretrained=False))
    sd = ckpt["ema_model"] if (weights == "ema" and ckpt.get("ema_model")) else ckpt["model"]
    load_state(model, sd, strict=strict)
    return model
