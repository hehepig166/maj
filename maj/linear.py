"""REINFORCE over equal-shanten discards. Features describe the discarded tile."""
from math import exp
from random import Random
from riichienv import calculate_shanten
from .agents import Shanten


class LinearAgent(Shanten):
    def __init__(self, weights, rng: Random | None = None):
        self.weights = weights
        self.rng = rng
        self.gradient = [0.0] * len(weights)

    def discard(self, d, candidates):
        if len(candidates) == 1:
            if d.trace:
                d.trace.detail = 'Only one eligible discard.'
            return candidates[0]
        options = []
        counts = [0] * 34
        for tile in d.hand:
            counts[tile // 4] += 1
        for i in candidates:
            tile = d.legal[i].tile
            kind = tile // 4
            hand = list(d.hand)
            hand.remove(tile)
            connected = sum(counts[n] for n in range(max(0, kind-2), min(27, kind+3))
                            if n != kind and n // 9 == kind // 9)
            features = (counts[kind]-1, connected, int(kind >= 27),
                        int(tile in (16, 52, 88)), int(tile == d.drawn_tile))
            value = sum(w*f for w, f in zip(self.weights, features))
            options.append((calculate_shanten(hand), value, features, i))
        best = min(row[0] for row in options)
        if d.trace:
            d.trace.metric = 'Policy score'
            d.trace.detail = ('Maximize the weighted score among minimum-shanten discards.' if self.rng is None
                              else 'Sampled from minimum-shanten discards using their weighted scores.')
            d.trace.scores.update((i, value) for distance, value, _, i in options if distance == best)
            d.trace.notes.update((i, 'Higher shanten') for distance, _, _, i in options if distance != best)
        options = [row for row in options if row[0] == best]
        if self.rng is not None or d.trace:
            peak = max(row[1] for row in options)
            masses = [exp(row[1] - peak) for row in options]
            total = sum(masses)
            if d.trace:
                d.trace.temperature = 1.
                d.trace.probabilities.update((row[3], mass/total) for row, mass in zip(options, masses))
        if self.rng is None:
            return max(options, key=lambda r: (r[1], -r[2][3], r[2][4], -r[3]))[3]
        chosen = self.rng.choices(options, weights=masses)[0]
        for j, observed in enumerate(chosen[2]):
            expected = sum(m*r[2][j] for m, r in zip(masses, options))/total
            self.gradient[j] += observed - expected
        return chosen[3]
