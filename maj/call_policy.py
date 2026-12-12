"""Look one call ahead, keeping a reliable route to an open yaku."""

from functools import partial
import json
import math
from pathlib import Path

from riichienv import ActionType as T, calculate_shanten
from .efficiency import DiscardModel, RED, dora_kind, improvement_kinds, unseen_counts

POLICIES = Path(__file__).resolve().parents[1] / 'data/policies'


def simple(tile):
    return tile < 108 and tile // 4 % 9 not in (0, 8)


class CallPolicy(DiscardModel):
    compare_chi_shapes = False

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
        compare = self.compare_chi_shapes and len({
            tuple(sorted(t // 4 for t in a.consume_tiles)) for _, a in calls if a.action_type == T.Chi
        }) > 1
        if compare:
            unseen = unseen_counts(d)
            bonuses = [dora_kind(t) for t in d.indicators]
        for i, a in calls:
            kind = a.tile // 4
            value_pon = a.action_type == T.Pon and kind in values
            after = list(d.hand)
            for tile in a.consume_tiles:
                after.remove(tile)
            meld = [a.tile, *a.consume_tiles]
            can_tanyao = self.tanyao and all(simple(t) for m in (*d.own_melds, meld) for t in m)
            if not (value_pon or secured or can_tanyao or d.trace):
                continue
            forbidden = {kind}
            if a.action_type == T.Chi:
                lo, _, hi = sorted(t // 4 for t in meld)
                if kind == lo and hi % 9 < 8:
                    forbidden.add(hi + 1)
                if kind == hi and lo % 9 > 0:
                    forbidden.add(lo - 1)
            best_gain = yaku_gain = None
            minimum_gain = self.value_gain if value_pon else 1
            for j, tile in enumerate(after):
                if tile // 4 in forbidden:
                    continue
                hand = after[:j] + after[j + 1 :]
                has_yaku_route = value_pon or secured or (can_tanyao and all(simple(t) for t in hand))
                if not has_yaku_route and not d.trace:
                    continue
                distance = calculate_shanten(hand)
                gain = before - distance
                if d.trace:
                    best_gain = gain if best_gain is None else max(best_gain, gain)
                if not has_yaku_route:
                    continue
                if d.trace:
                    yaku_gain = gain if yaku_gain is None else max(yaku_gain, gain)
                if gain < minimum_gain:
                    continue
                if any(d.riichi) and distance > 0:
                    continue
                continuation = 0.
                if compare and a.action_type == T.Chi:
                    waits = improvement_kinds(tuple(sorted(hand)), distance)
                    copies = sum(unseen[t] for t in waits)
                    lost = bonuses.count(tile // 4) + (tile in RED)
                    continuation = self.weights[0] * math.log1p(copies) + self.weights[1] * lost
                ranked.append((gain, value_pon, sum(t in RED for t in meld), continuation, -i))
                if d.trace:
                    d.trace.metric = 'Shanten gain'
                    d.trace.detail = 'Compare the best follow-up discard for each eligible call. Ties favor a value pon, then more red fives in the meld.'
                    d.trace.scores[i] = max(gain, d.trace.scores.get(i, gain))
            if d.trace:
                if i in d.trace.scores:
                    reason = 'Value pon' if value_pon else 'Eligible call'
                    gain = d.trace.scores[i]
                elif yaku_gain is None:
                    reason = 'No open yaku route recognized by this policy'
                    gain = best_gain
                elif yaku_gain < minimum_gain:
                    reason = f'Requires a shanten gain of {minimum_gain}'
                    gain = yaku_gain
                else:
                    reason = 'Against riichi this call must reach tenpai'
                    gain = yaku_gain
                d.trace.notes[i] = f'{reason} · shanten gain {gain:+d}' if gain is not None else reason
        if compare and ranked and d.trace:
            priority = max(row[:3] for row in ranked)
            finalists = {}
            for row in ranked:
                if row[:3] == priority:
                    i = -row[-1]
                    finalists[i] = max(finalists.get(i, -math.inf), row[-2])
            if len(finalists) > 1:
                d.trace.metric = 'Chi continuation score'
                d.trace.detail = 'For calls tied on shanten gain, value pon and red tiles, compare the improving draws and dora cost of the next legal discard.'
                for i in d.trace.scores.keys() - finalists.keys():
                    d.trace.notes[i] += ' · lower call priority'
                d.trace.scores = finalists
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


def value_calls(filename='value_context.json'):
    policy = full_discard(filename)
    policy.compare_chi_shapes = True
    return policy


def tournament_model(name):
    # FullDiscard derives from CallPolicy, so load the subclass after registry initialization.
    from .wait_scaling import ScalingPolicy, checkpoints
    return ScalingPolicy.from_parameters(checkpoints()[name])


def situational_riichi():
    from .riichi_choice import policy
    return policy(json.loads((POLICIES / 'situational_riichi.json').read_text()))


def arena_scale_64():
    from .arena_cpu import ReleasedDiscard
    return ReleasedDiscard()


def push_balanced():
    from .push_value import PushValue
    return PushValue(json.loads((POLICIES / 'push_balanced.json').read_text()))


MATCH_POLICIES = {
    'push-balanced': push_balanced,
    'arena-scale-64': arena_scale_64,
    'calls': CallPolicy.load, 'calls-v2': champion, 'hand-v1': hand_v1,
    'retreat-rl': partial(full_discard, 'retreat_rl.json'),
    'retreat-expert': partial(full_discard, 'retreat_expert.json'),
    'retreat-context': partial(full_discard, 'retreat_context.json'),
    'value-context': partial(full_discard, 'value_context.json'), 'value-calls': value_calls,
    'value-defensive': partial(value_calls, 'value_defensive.json'),
    'ron-risk': partial(value_calls, 'ron_risk.json'),
    'wait-value': partial(value_calls, 'wait_value.json'),
    'situational-riichi': situational_riichi,
    **{f'rl-{arm.lower()}{rep}': partial(tournament_model, f'{arm}{rep}')
       for arm in 'ABC' for rep in range(3)},
}
DEFAULT_OPPONENT = 'value-context'
