"""Final-placement probabilities from a public start-of-hand score sheet."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

UTILITIES = np.array([1.5, 0.5, -0.5, -1.5])
SCHEMA = 'public-placement-v1'


def rank_at(scores, seat):
    return 1 + sum(s > scores[seat] or (s == scores[seat] and i < seat)
                   for i, s in enumerate(scores))


def features(boundary, previous_scores, seat):
    scores = boundary['scores']
    order = [(seat + i) % 4 for i in range(4)]
    return [
        *[(scores[i] - 25000) / 10000 for i in order],
        *[(scores[i] - previous_scores[i]) / 10000 for i in order],
        *[rank_at(scores, i) - 2.5 for i in order],
        *[float(i == boundary['oya']) for i in order],
        *[float(seat == i) for i in range(4)],
        *[float(boundary['bakaze'] == wind) for wind in 'ESWN'],
        boundary['kyoku'], boundary['honba'], boundary['kyotaku'],
    ]


class PlacementPredictor:
    def __init__(self, data):
        if data['schema'] != SCHEMA:
            raise ValueError('Unknown placement feature schema')
        self.mean, self.scale, self.w1, self.b1, self.w2, self.b2 = [
            np.asarray(data[k], dtype=np.float64) for k in ('mean','scale','w1','b1','w2','b2')]

    def probabilities(self, rows):
        x = (np.asarray(rows) - self.mean) / self.scale
        logits = np.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return probs / probs.sum(axis=-1, keepdims=True)

    def hand_rewards(self, starts, seat, final_place):
        previous = starts[0]['scores']
        rows = []
        for boundary in starts:
            rows.append(features(boundary, previous, seat))
            previous = boundary['scores']
        values = self.probabilities(rows) @ UTILITIES
        terminal = UTILITIES[final_place - 1]
        rewards = np.diff(values, append=terminal)
        if not np.isclose(rewards.sum(), terminal - values[0], rtol=0., atol=1e-10):
            raise ValueError('Placement rewards do not telescope')
        return rewards


@lru_cache(maxsize=1)
def load_predictor(path, expected_sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('Frozen placement model digest mismatch')
    return PlacementPredictor(json.loads(raw))
