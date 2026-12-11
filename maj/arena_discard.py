"""Research discard models for ordinary turns without an opposing riichi."""

from collections import Counter
from dataclasses import replace
import math

import torch
from torch import nn
from riichienv import ActionType as T
from .call_policy import situational_riichi
from .efficiency import RED, discard_options, unseen_counts, softmax
from .environment import PolicyTrace
from .hand_value import declaration_pending


def eligible(d):
    return (
        len(d.legal) > 1
        and not any(d.riichi)
        and not declaration_pending(d)
        and all(a.action_type == T.Discard for a in d.legal)
    )


def inputs(d, baseline):
    """One token per distinct legal discard, with value, availability and local shape."""
    trace = PolicyTrace()
    incumbent = baseline.act(replace(d, trace=trace))
    options = discard_options(
        replace(d, trace=None), range(len(d.legal)), allow_retreat=True
    )
    counts = Counter(t // 4 for t in d.hand)
    unseen = unseen_counts(d)
    turn = len(d.discards[d.seat])
    seatwind = 27 + (d.seat - d.dealer) % 4
    indices = [i for i, _, _ in options]
    base = [trace.scores[trace.equivalent.get(i, i)] for i in indices]
    best = max(base)
    rows = []
    for (i, f, _), score in zip(options, base):
        tile = d.legal[i].tile
        k = tile // 4
        honor = k >= 27
        value = k >= 31 or k in (seatwind, 27 + d.round_wind)
        nb = [
            (
                counts[k + j] / 4
                if not honor and 0 <= k + j < 27 and (k + j) // 9 == k // 9
                else 0
            )
            for j in (-2, -1, 1, 2)
        ]
        rows.append(
            [
                *f,
                *nb,
                float(honor),
                float(value),
                float(counts[k] == 1),
                unseen[k] / 4,
                float(tile in RED),
                float(tile == d.drawn_tile),
                min(1, turn / 18),
                float(d.seat == d.dealer),
                d.round_wind / 3,
                d.hand_index / 3,
                (d.scores[d.seat] - max(d.scores)) / 40000,
                sum(d.open_meld_counts) / 8,
                max(-8.0, (score - best) / max(0.01, baseline.temperature)) / 4,
                *[float(not honor and k % 9 == r) for r in range(9)],
            ]
        )
    picked = indices.index(trace.equivalent.get(incumbent, incumbent))
    return indices, rows, picked


class ChoiceModel(nn.Module):
    def __init__(self, width, arch):
        super().__init__()
        self.arch = arch
        self.encoder = None
        if arch == "linear":
            self.score = nn.Linear(width, 1)
        elif arch in ("mlp1", "mlp3"):
            layers = []
            for _ in range(1 if arch == "mlp1" else 3):
                layers.extend([nn.Linear(width, 64), nn.GELU()])
                width = 64
            self.score = nn.Sequential(*layers, nn.Linear(width, 1))
        elif arch == "transformer":
            self.project = nn.Linear(width, 48)
            layer = nn.TransformerEncoderLayer(
                48, 4, 96, 0.0, batch_first=True, activation="gelu"
            )
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.score = nn.Linear(48, 1)
        else:
            raise ValueError(arch)

    def forward(self, x, mask):
        if self.encoder is not None:
            x = self.encoder(self.project(x), src_key_padding_mask=~mask)
        return self.score(x).squeeze(-1).masked_fill(~mask, -1e8)


class ArenaDiscard:
    def __init__(self, checkpoint):
        p = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = ChoiceModel(p["width"], p["arch"]).eval()
        self.model.load_state_dict(p["state"])
        self.base = situational_riichi()

    def act(self, d):
        if not eligible(d):
            return self.base.act(d)
        indices, rows, _ = inputs(d, self.base)
        with torch.inference_mode():
            x = torch.tensor(rows, dtype=torch.float32)[None]
            logits = self.model(x, torch.ones(x.shape[:2], dtype=torch.bool))[
                0
            ].tolist()
        if d.trace is not None:
            discard_options(d, range(len(d.legal)), allow_retreat=True)
            d.trace.scores.update(zip(indices, logits))
            d.trace.probabilities.update(zip(indices, softmax(logits, 1.0)))
            d.trace.temperature = 1.0
            d.trace.metric = "Arena discard score"
        return indices[max(range(len(logits)), key=logits.__getitem__)]
