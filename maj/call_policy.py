"""Look one call ahead, keeping a reliable route to an open yaku."""

from functools import partial
import json
from pathlib import Path

from riichienv import ActionType as T, calculate_shanten
from .efficiency import DiscardModel

POLICIES = Path(__file__).resolve().parents[1] / 'data/policies'


def simple(tile):
    return tile < 108 and tile // 4 % 9 not in (0, 8)


class CallPolicy(DiscardModel):
    def __init__(self, weights, tanyao, value_gain):
        super().__init__(weights)
        self.tanyao = tanyao
        self.value_gain = value_gain

    @classmethod
    def load(cls):
        settings = json.loads((POLICIES / 'calls.json').read_text())
        return cls(DiscardModel.from_checkpoint(POLICIES / 'discard_v1.json').weights, **settings)

    def act(self, d):
        calls = [(i, a) for i, a in enumerate(d.legal) if a.action_type in (T.Chi, T.Pon)]
        if not calls or any(a.action_type == T.Ron for a in d.legal):
            return super().act(d)
        values = {31, 32, 33, 27 + d.round_wind, 27 + (d.seat - d.dealer) % 4}
        secured = any(m[0] // 4 in values and len({t // 4 for t in m}) == 1 for m in d.own_melds)
        before = calculate_shanten(list(d.hand))
        ranked = []
        for i, a in calls:
            if d.trace:
                d.trace.notes[i] = 'Call rules'
            kind = a.tile // 4
            value_pon = a.action_type == T.Pon and kind in values
            after = list(d.hand)
            for tile in a.consume_tiles:
                after.remove(tile)
            meld = [a.tile, *a.consume_tiles]
            can_tanyao = self.tanyao and all(simple(t) for m in (*d.own_melds, meld) for t in m)
            if not (value_pon or secured or can_tanyao):
                continue
            forbidden = {kind}
            if a.action_type == T.Chi:
                lo, _, hi = sorted(t // 4 for t in meld)
                if kind == lo and hi % 9 < 8:
                    forbidden.add(hi + 1)
                if kind == hi and lo % 9 > 0:
                    forbidden.add(lo - 1)
            for j, tile in enumerate(after):
                if tile // 4 in forbidden:
                    continue
                hand = after[:j] + after[j + 1 :]
                if not (value_pon or secured or all(simple(t) for t in hand)):
                    continue
                distance = calculate_shanten(hand)
                gain = before - distance
                if gain < (self.value_gain if value_pon else 1):
                    continue
                if any(d.riichi) and distance > 0:
                    continue
                ranked.append((gain, value_pon, sum(t in (16, 52, 88) for t in meld), -i))
                if d.trace:
                    d.trace.metric = 'Shanten gain'
                    d.trace.detail = 'Compare the best follow-up discard for each eligible call. Ties favor a value pon, then more red fives in the meld.'
                    d.trace.scores[i] = max(gain, d.trace.scores.get(i, gain))
                    d.trace.notes[i] = 'Value pon' if value_pon else 'Eligible call'
        return -max(ranked)[-1] if ranked else super().act(d)

    def discard_candidates(self, d, candidates):
        # Preserve open tanyao when it is the only established yaku route.
        if self.tanyao and d.own_melds and all(simple(t) for m in d.own_melds for t in m):
            outside = [i for i in candidates if not simple(d.legal[i].tile)]
            if outside and sum(not simple(t) for t in d.hand) == 1:
                if d.trace:
                    d.trace.notes.update((i, 'Open tanyao filter') for i in candidates if i not in outside)
                candidates = outside
        if any(d.riichi) and not d.riichi[d.seat] and calculate_shanten(list(d.hand)) >= 2:
            threats = [
                {t // 4 for t in d.discards[s]} for s in range(4) if s != d.seat and d.riichi[s]
            ]
            safe = [
                i for i in candidates if all(d.legal[i].tile // 4 in river for river in threats)
            ]
            if safe:
                if d.trace:
                    d.trace.notes.update((i, 'Defense filter') for i in candidates if i not in safe)
                candidates = safe
        return candidates

    def discard(self, d, candidates):
        return super().discard(d, self.discard_candidates(d, candidates))


def refined(bonus_penalty, risk_penalty):
    policy = CallPolicy.load()
    weights = list(policy.weights)
    weights[1] -= bonus_penalty
    weights[5] -= risk_penalty
    return CallPolicy(weights, policy.tanyao, policy.value_gain)


def champion():
    params = json.loads((POLICIES / 'refined.json').read_text())
    return refined(**params)


def hand_v1():
    base = CallPolicy.load()
    checkpoint = DiscardModel.from_checkpoint(POLICIES / 'hand_v1.json')
    policy = CallPolicy(checkpoint.weights, base.tanyao, base.value_gain)
    policy.temperature = checkpoint.temperature
    return policy


def full_discard(filename):
    from .full_discard import FullDiscard
    return FullDiscard.load(filename)


MATCH_POLICIES = {
    'calls': CallPolicy.load, 'calls-v2': champion, 'hand-v1': hand_v1,
    'retreat-rl': partial(full_discard, 'retreat_rl.json'),
    'retreat-expert': partial(full_discard, 'retreat_expert.json'),
    'retreat-context': partial(full_discard, 'retreat_context.json'),
    'value-context': partial(full_discard, 'value_context.json'),
}
DEFAULT_OPPONENT = 'value-context'
