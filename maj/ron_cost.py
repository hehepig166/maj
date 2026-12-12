"""Visible features and CPU inference for immediate ron probability and payment."""

from functools import lru_cache

import numpy as np

from .efficiency import RED, dora_kind, unseen_counts
from .ron_risk import tile_evidence, trained_predictor


@lru_cache(maxsize=1)
def prior():
    return trained_predictor("ron_predictor_v2.json")


def evidence(d, indices):
    """Each row describes one tile and the three opponents ordered by prior hazard."""
    kinds = {d.legal[i].tile // 4 for i in indices}
    paths = tile_evidence(d, kinds)
    unseen = unseen_counts(d)
    dora = [dora_kind(t) for t in d.indicators]
    opponents = [s for s in range(4) if s != d.seat]
    public = {}
    for s in opponents:
        melded = [t for m in d.public_melds[s] for t in m]
        bonus = sum((t in RED) + dora.count(t // 4) for t in melded)
        honors = [31, 32, 33, 27 + d.round_wind, 27 + (s - d.dealer) % 4]
        yakuhai = sum(
            honors.count(m[0] // 4)
            for m in d.public_melds[s]
            if len({t // 4 for t in m}) == 1
        )
        public[s] = (
            int(s == d.dealer),
            int(d.riichi[s]),
            d.open_meld_counts[s] / 4,
            min(len(d.discards[s]), 20) / 20,
            bonus / 3,
            yakuhai / 3,
        )
    rows = []
    for i in indices:
        tile = d.legal[i].tile
        kind = tile // 4
        prob = prior().from_paths(paths[kind])
        threat = []
        for s, path in zip(opponents, paths[kind]):
            p = prior().from_paths([path])
            suit_melds = sum(
                m[0] < 108 and m[0] // 36 == tile // 36 for m in d.public_melds[s]
            )
            threat.append((p * 10, int(path == 0), *public[s], suit_melds / 4))
        rows.append(
            [
                prob,
                int(tile in RED),
                dora.count(kind),
                int(kind >= 27),
                unseen[kind] / 4,
                len(d.indicators) / 5,
                min(d.honba, 8) / 8,
                *[v for fields in sorted(threat, reverse=True) for v in fields],
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def estimates(x, checkpoint):
    """Probability of immediate ron and expected gross loss, in points."""
    p = x[:, 0]
    if checkpoint["family"] == "prior":
        return p, p * checkpoint["mean"]
    logits = []
    for net in checkpoint["nets"]:
        h = np.maximum(0, x @ net["w"] + net["b"])
        logits.append(h @ net["out"] + net["bias"])
    adjustment, severity = np.concatenate(logits, axis=1).T
    odds = np.exp(np.clip(adjustment, -12, 12))
    chance = p * odds / (1 - p + p * odds)
    return chance, chance * (8000 * np.logaddexp(0, severity))


def unpack(checkpoint):
    return dict(
        checkpoint,
        nets=[
            {k: np.asarray(v, dtype=np.float32) for k, v in net.items()}
            for net in checkpoint.get("nets", [])
        ],
    )
