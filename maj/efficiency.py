"""Closed-hand discard policies. All features are computed from seat-visible tiles."""

import json
import math
from functools import lru_cache
from random import Random
from pathlib import Path

from riichienv import calculate_shanten

from .agents import Shanten

RED = (16, 52, 88)
FEATURES = (
    'log_unseen_improvements',
    'discarded_bonus',
    'same_kind_partners',
    'nearby_suited_tiles',
    'discarded_value_honor',
    'unsafe_riichi_opponents',
    'unsafe_when_far',
    'unsafe_with_final_round_lead',
)
INITIAL = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def dora_kind(indicator):
    kind = indicator // 4
    if kind < 27:
        return kind // 9 * 9 + (kind % 9 + 1) % 9
    if kind < 31:
        return 27 + (kind - 27 + 1) % 4
    return 31 + (kind - 31 + 1) % 3


def unseen_counts(d):
    known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
    remaining = [4] * 34
    for tile in known:
        remaining[tile // 4] -= 1
    return remaining


@lru_cache(maxsize=32768)
def improvement_kinds(hand, distance):
    """Canonical physical IDs, sorted by tile kind; identical shapes share a cache key."""
    improving = []
    existing = set(hand)
    for kind in range(34):
        tile = kind * 4
        while tile in existing:
            tile += 1
        if tile // 4 == kind and calculate_shanten([*hand, tile]) < distance:
            improving.append(kind)
    return tuple(improving)


def discard_options(d, candidates, *, allow_retreat=False):
    counts = [0] * 34
    for t in d.hand:
        counts[t // 4] += 1
    # Equivalent copies share their ranking. Preserve the baseline's tsumogiri tie-break.
    representatives = {}
    for i in sorted(candidates, key=lambda j: (d.legal[j].tile != d.drawn_tile, j)):
        tile = d.legal[i].tile
        rep = representatives.setdefault((tile // 4, tile in RED), i)
        if d.trace and rep != i:
            d.trace.equivalent[i] = rep
    distances = {}
    hands = {}
    for kind, _ in representatives:
        if kind in hands:
            continue
        hand = tuple(
            4 * k + c for k, count in enumerate(counts) for c in range(count - (k == kind))
        )
        hands[kind] = hand
        distances[kind] = calculate_shanten(list(hand))
    best = min(distances.values())
    unseen = unseen_counts(d)
    bonuses = [dora_kind(t) for t in d.indicators]
    threats = [
        {t // 4 for t in d.discards[s]} for s, ready in enumerate(d.riichi) if ready and s != d.seat
    ]
    late_lead = (d.round_wind > 1 or (d.round_wind == 1 and d.hand_index == 3)) and (
        d.scores[d.seat] == max(d.scores)
    )
    if allow_retreat:
        own_river = {tile // 4 for tile in d.discards[d.seat]}
        all_simple_melds = bool(d.own_melds) and all(
            t < 108 and t // 4 % 9 not in (0, 8) for meld in d.own_melds for t in meld)
        outside = sum(n for k, n in enumerate(counts) if k >= 27 or k % 9 in (0, 8))
        phase = min(len(d.discards[d.seat]) / 18, 1)
    options = []
    for (kind, red), i in representatives.items():
        distance = distances[kind]
        if not allow_retreat and distance != best:
            if d.trace:
                d.trace.notes[i] = 'Higher shanten'
            continue
        improving = improvement_kinds(hands[kind], distance)
        copies = sum(unseen[t] for t in improving)
        neighbors = sum(
            counts[n]
            for n in range(max(0, kind - 2), min(27, kind + 3))
            if n != kind and n // 9 == kind // 9
        )
        unsafe = sum(kind not in river for river in threats)
        honor = kind >= 31 or kind in (27 + d.round_wind, 27 + (d.seat - d.dealer) % 4)
        features = (
            math.log1p(copies),
            bonuses.count(kind) + red,
            counts[kind] - 1,
            neighbors / 4,
            int(honor),
            unsafe,
            unsafe * (best >= 2),
            unsafe * late_lead,
        )
        if allow_retreat:
            step_back = distance - best
            furiten = distance == 0 and any(t == kind or t in own_river for t in improving)
            outside_cut = kind >= 27 or kind % 9 in (0, 8)
            breaks_tanyao = all_simple_melds and outside == 1 and not outside_cut
            features += (step_back, phase * step_back, float(furiten), float(breaks_tanyao), 0.)
            if d.trace:
                d.trace.notes[i] = f'{distance} shanten · {copies} unseen improving ' + ('tile' if copies == 1 else 'tiles')
                if furiten:
                    d.trace.notes[i] += ' · furiten'
        tie = (not red, d.legal[i].tile == d.drawn_tile, -i)
        options.append((i, features, tie))
    return options


class Ukeire(Shanten):
    def discard(self, d, candidates):
        if len(candidates) == 1:
            if d.trace:
                d.trace.detail = 'Only one eligible discard.'
            return candidates[0]
        options = discard_options(d, candidates)
        if d.trace:
            d.trace.metric = 'Log ukeire'
            d.trace.detail = 'Among minimum-shanten discards, prefer more unseen improving tiles.'
            d.trace.scores.update((i, f[0]) for i, f, _ in options)
        return max(options, key=lambda o: (o[1][0], o[2]))[0]


def softmax(scores, temperature):
    peak = max(scores)
    masses = [math.exp((score - peak) / temperature) for score in scores]
    total = sum(masses)
    return [m / total for m in masses]


class DiscardModel(Shanten):
    temperature = 0.5

    @classmethod
    def from_checkpoint(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data.get('version') != 1 or tuple(data['features']) != FEATURES:
            raise ValueError('incompatible discard model features')
        model = cls(data['weights'])
        temperature = data.get('temperature', model.temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('invalid discard model temperature')
        model.temperature = temperature
        return model

    def __init__(self, weights, rng: Random | None = None):
        if len(weights) != len(FEATURES) or not all(math.isfinite(w) for w in weights):
            raise ValueError('invalid discard model weights')
        self.weights = tuple(weights)
        self.rng = rng
        self.gradient = [0.0] * len(FEATURES)

    def discard(self, d, candidates):
        if len(candidates) == 1:
            if d.trace:
                d.trace.detail = 'Only one eligible discard.'
            return candidates[0]
        options = discard_options(d, candidates)
        scores = [sum(w * f for w, f in zip(self.weights, features)) for _, features, _ in options]
        if d.trace:
            d.trace.metric = 'Policy score'
            d.trace.detail = ('Higher weighted score wins among minimum-shanten discards. Ties preserve red fives, then prefer the draw.'
                              if self.rng is None else 'Sampled from minimum-shanten discards using their weighted scores.')
            d.trace.scores.update((o[0], score) for o, score in zip(options, scores))
        return options[self.choose(d, options, scores)][0]

    def choose(self, d, options, scores):
        probabilities = softmax(scores, self.temperature) if self.rng or d.trace else None
        if d.trace:
            d.trace.temperature = self.temperature
            d.trace.probabilities.update((o[0], p) for o, p in zip(options, probabilities))
        if self.rng is None:
            return max(range(len(options)), key=lambda j: (scores[j], options[j][2]))
        selected = self.rng.choices(range(len(options)), weights=probabilities)[0]
        for k, observed in enumerate(options[selected][1]):
            expected = sum(p * o[1][k] for p, o in zip(probabilities, options))
            self.gradient[k] += (observed - expected) / self.temperature
        return selected


class PushFold(Shanten):
    """Fit hand value and the point to fold against riichi by direct policy search."""

    @classmethod
    def from_checkpoint(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data.get('version') != 1:
            raise ValueError('incompatible push/fold checkpoint')
        return cls(data['value_weight'], data['fold_shanten'])

    def __init__(self, value_weight, fold_shanten):
        self.value_weight = value_weight
        self.fold_shanten = fold_shanten

    def discard(self, d, candidates):
        if len(candidates) == 1:
            if d.trace:
                d.trace.detail = 'Only one eligible discard.'
            return candidates[0]
        if self.fold_shanten is not None and not d.riichi[d.seat]:
            threats = [
                {t // 4 for t in d.discards[s]}
                for s, ready in enumerate(d.riichi)
                if s != d.seat and ready
            ]
            if threats and calculate_shanten(list(d.hand)) >= self.fold_shanten:
                safe = [
                    i for i in candidates if all(d.legal[i].tile // 4 in river for river in threats)
                ]
                if safe:
                    if d.trace:
                        d.trace.notes.update((i, 'Defense filter') for i in candidates if i not in safe)
                    candidates = safe
        unseen = unseen_counts(d)

        def priority(option):
            i, f, tie = option
            kind = d.legal[i].tile // 4
            # Adjacent draws that form a two-sided block with this numbered tile.
            side_copies = 0
            if kind < 27:
                rank = kind % 9 + 1
                if 3 <= rank <= 8:
                    side_copies += unseen[kind - 1]
                if 2 <= rank <= 7:
                    side_copies += unseen[kind + 1]
            keep_value = 2 * f[1] + f[2] + f[3] + side_copies / 8
            score = f[0] - self.value_weight * keep_value
            if d.trace:
                d.trace.metric = 'Push/fold score'
                d.trace.detail = 'Prefer the highest adjusted tile-efficiency score among eligible discards.'
                d.trace.scores[i] = score
            return score, tie

        return max(discard_options(d, candidates), key=priority)[0]
