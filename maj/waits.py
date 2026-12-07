"""Look ahead from one-shanten to the quality of the tenpai waits."""

from functools import lru_cache
from math import log1p, log

from riichienv import calculate_shanten
from .call_policy import CallPolicy, champion
from .efficiency import discard_options, improvement_kinds, unseen_counts


@lru_cache(maxsize=65536)
def canonical(kinds):
    return tuple(4 * k + i for k in sorted(set(kinds)) for i in range(kinds.count(k)))


@lru_cache(maxsize=65536)
def continuations(kinds):
    """Tenpai discard kinds and their structural waits after an improving draw."""
    results = []
    for cut in set(kinds):
        after = list(kinds)
        after.remove(cut)
        hand = canonical(tuple(after))
        if calculate_shanten(list(hand)) == 0:
            results.append((cut, improvement_kinds(hand, 0)))
    return tuple(results)


def quality(hand, distance, unseen, river):
    improving = improvement_kinds(canonical(hand), distance)
    if distance == 0:
        return log(0.30) if river.intersection(improving) else 0.0
    count = 0
    weighted = 0.0
    for draw in improving:
        available = unseen[draw]
        if not available:
            continue
        count += available
        best = 0.0
        for cut, waits in continuations(tuple(sorted((*hand, draw)))):
            width = sum(unseen[k] - (k == draw) for k in waits)
            if cut in waits or river.intersection(waits):
                width *= 0.30
            best = max(best, width)
        weighted += available * best
    return log1p(weighted / count) if count else 0.0


class WaitPolicy(CallPolicy):
    def __init__(self, strength):
        base = champion()
        super().__init__(base.weights, base.tanyao, base.value_gain)
        self.strength = strength

    def discard(self, d, candidates):
        candidates = self.discard_candidates(d, candidates)
        if len(candidates) == 1:
            if d.trace:
                d.trace.detail = 'Only one eligible discard.'
            return candidates[0]
        options = discard_options(d, candidates)
        if len(options) == 1:
            if d.trace:
                d.trace.detail = 'Only one minimum-shanten discard.'
            return options[0][0]
        unseen = unseen_counts(d)
        river = {t // 4 for t in d.discards[d.seat]}
        ranked = []
        for i, features, tie in options:
            score = sum(a * b for a, b in zip(self.weights, features))
            after = list(d.hand)
            cut = d.legal[i].tile
            after.remove(cut)
            distance = calculate_shanten(after)
            if distance in (0, 1):
                kinds = tuple(sorted(t // 4 for t in after))
                score += self.strength * quality(kinds, distance, unseen, river | {cut // 4})
            ranked.append((score, tie, i))
            if d.trace:
                d.trace.metric = 'Wait-adjusted score'
                d.trace.detail = 'Rank eligible discards by their weighted score and wait quality.'
                d.trace.scores[i] = score
        return max(ranked)[-1]
