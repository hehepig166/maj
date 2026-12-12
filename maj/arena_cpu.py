"""CPU inference for the released two-layer discard Transformer."""

from functools import lru_cache
from math import erf, sqrt

import numpy as np

from .call_policy import POLICIES
from .discard_features import DiscardPolicy, public_value_features


@lru_cache(maxsize=1)
def weights():
    with np.load(POLICIES / "arena_scale_64.npz", allow_pickle=False) as archive:
        return dict(archive)


def linear(x, name):
    w = weights()
    return x @ w[name + ".weight"].T + w[name + ".bias"]


def normalize(x, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    w = weights()
    return centered / np.sqrt(variance + 1e-5) * w[name + ".weight"] + w[name + ".bias"]


def encoder_layer(x, prefix):
    # One unpadded hand per call, with four attention heads of width twelve.
    w = weights()
    projection = prefix + "self_attn.in_proj_"
    qkv = x @ w[projection + "weight"].T + w[projection + "bias"]
    q, k, v = qkv.reshape(len(x), 3, 4, 12).transpose(1, 2, 0, 3)
    scores = q @ k.transpose(0, 2, 1) / sqrt(12)
    attention = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attention /= attention.sum(axis=-1, keepdims=True)
    context = (attention @ v).transpose(1, 0, 2).reshape(x.shape)
    x = normalize(x + linear(context, prefix + "self_attn.out_proj"), prefix + "norm1")
    hidden = linear(x, prefix + "linear1")
    # Match the exact GELU used during training.
    gelu = 0.5 * hidden * (1 + np.vectorize(erf, otypes=[np.float32])(hidden / sqrt(2)))
    return normalize(x + linear(gelu, prefix + "linear2"), prefix + "norm2")


class ReleasedDiscard(DiscardPolicy):
    def logits(self, d, indices, rows):
        x = linear(np.asarray(rows, dtype=np.float32), "project")
        for layer in range(2):
            x = encoder_layer(x, f"encoder.layers.{layer}.")
        public = np.asarray(public_value_features(d, indices, rows), dtype=np.float32)
        values = linear(x, "score").ravel() + public @ weights()["public_value_weights"]
        # Identical feature rows can differ by a few float32 ulps across BLAS
        # implementations. Keep the first representative for reproducible saves.
        scores = {}
        return [scores.setdefault((tuple(row), tuple(extra)), float(value))
                for row, extra, value in zip(rows, public, values)]
