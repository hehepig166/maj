"""Estimate immediate legal ron on candidate discards from one seat's public information."""

import json
import math
from functools import lru_cache
from pathlib import Path

from .efficiency import unseen_counts

DEPTH = 6
SAFE = 0


def safe_tiles(d):
    safe = [{t // 4 for t in river} for river in d.discards]
    for seat, mask in enumerate(d.passed_since_riichi):
        if mask:
            safe[seat].update(k for k in range(34) if mask & (1 << k))
    return safe


def tile_evidence(d, kinds):
    """Three categorical feature paths per tile, one for each opponent in seat order."""
    unseen = unseen_counts(d)
    safe = safe_tiles(d)
    opponents = [s for s in range(4) if s != d.seat]
    features = {}
    for kind in kinds:
        rank = kind % 9
        honor = kind >= 27
        rank_band = 4 if honor else min(rank, 8 - rank, 3)
        middle = not honor and 0 < rank < 8 and min(unseen[kind - 1], unseen[kind + 1]) > 0
        paths = []
        for seat in opponents:
            if kind in safe[seat]:
                paths.append(SAFE)
                continue
            status = 5 if d.riichi[seat] else d.open_meld_counts[seat]
            phase = min(4, len(d.discards[seat]) // 4)
            live = thin = 0
            if not honor:
                for step in (-1, 1):
                    if 0 <= rank + 3 * step < 9 and kind + 3 * step not in safe[seat]:
                        copies = min(unseen[kind + step], unseen[kind + 2 * step])
                        live += copies > 0
                        thin += copies == 1
            # Each digit fits in three bits. Dropping a suffix pools sparse observations.
            path = 1
            for digit in (status, phase, rank_band, unseen[kind], live, int(middle) + 2 * thin):
                path = (path << 3) | digit
            paths.append(path)
        features[kind] = tuple(paths)
    return features


def recalibrate(p, slope, intercept):
    if p == 0.0 or p == 1.0 or (slope == 1.0 and intercept == 0.0):
        return p
    z = slope * math.log(p / (1 - p)) + intercept
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    odds = math.exp(z)
    return odds / (1 + odds)


class RonRisk:
    def __init__(self, rates, depth, calibration=(1.0, 0.0)):
        self.rates = rates
        self.depth = depth
        self.calibration = tuple(calibration)

    def from_paths(self, paths):
        log_survival = 0.0
        for path in paths:
            if path != SAFE:
                key = path >> (3 * (DEPTH - self.depth))
                while key not in self.rates:
                    key >>= 3
                log_survival += math.log1p(-self.rates[key])
        return recalibrate(-math.expm1(log_survival), *self.calibration)

    def predict(self, d, kinds):
        return {k: self.from_paths(paths) for k, paths in tile_evidence(d, kinds).items()}

    def dump(self):
        return dict(version=1, depth=self.depth, calibration=self.calibration, rates=self.rates)

    @classmethod
    def load(cls, data):
        if data['version'] != 1 or data['depth'] not in (2, DEPTH):
            raise ValueError('incompatible ron-risk model')
        rates = {int(k): v for k, v in data['rates'].items()}
        if 1 not in rates or any(k < 1 or not 0 < v < 1 for k, v in rates.items()):
            raise ValueError('invalid ron-risk rates')
        slope, intercept = data['calibration']
        if not math.isfinite(slope) or slope <= 0 or not math.isfinite(intercept):
            raise ValueError('invalid ron-risk calibration')
        return cls(rates, data['depth'], (slope, intercept))


@lru_cache(maxsize=4)
def trained_predictor(filename):
    path = Path(__file__).resolve().parents[1] / 'data/policies' / filename
    return RonRisk.load(json.loads(path.read_text()))
