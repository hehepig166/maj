"""Trainable discard models for ordinary turns without an opposing riichi."""

import torch
from torch import nn

from .discard_features import DiscardPolicy, eligible, inputs, public_value_features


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


class ArenaDiscard(DiscardPolicy):
    def __init__(self, checkpoint):
        p = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = ChoiceModel(p["width"], p["arch"]).eval()
        self.model.load_state_dict(p["state"])
        super().__init__()
        self.public_value_weights = p.get("public_value_weights")

    def logits(self, d, indices, rows):
        with torch.inference_mode():
            x = torch.tensor(rows, dtype=torch.float32)[None]
            logits = self.model(x, torch.ones(x.shape[:2], dtype=torch.bool))[
                0
            ].tolist()
        if self.public_value_weights is not None:
            public = torch.tensor(public_value_features(d, indices, rows), dtype=x.dtype)
            logits = (torch.tensor(logits) + public @ self.public_value_weights).tolist()
        return logits
