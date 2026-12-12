"""Compare immediate loss exposure, actual wait payments and future flexibility."""

from dataclasses import replace
import json
import math

import numpy as np
from riichienv import ActionType as T, calculate_shanten

from .arena_cpu import ReleasedDiscard
from .efficiency import RED, dora_kind, softmax, unseen_counts
from .environment import PolicyTrace
from .hand_value import declaration_pending, wait_profile
from .own_win import context, trained_forecast
from .ron_cost import estimates, evidence, unpack
from .waits import quality


def considered(d):
    if len(d.legal) < 2 or declaration_pending(d):
        return False
    if not all(a.action_type in (T.Discard, T.Riichi) for a in d.legal):
        return False
    return (
        any(d.riichi)
        or any(n >= 2 for i, n in enumerate(d.open_meld_counts) if i != d.seat)
        or any(a.action_type == T.Riichi for a in d.legal)
        or calculate_shanten(list(d.hand)) == 0
    )


def declaration_cut(d, parent):
    """Reconstruct the forced second choice after a declaration using public tiles."""
    candidates = []
    for i, a in enumerate(d.legal):
        if a.action_type == T.Discard:
            hand = list(d.hand)
            hand.remove(a.tile)
            if calculate_shanten(hand) == 0:
                candidates.append(i)
    after = replace(
        d,
        legal=tuple(d.legal[i] for i in candidates),
        trace=None,
        events=(json.dumps(dict(type="reach", actor=d.seat)),),
    )
    return candidates[parent.base.act(after)]


def wait_values(d, tile, known, declare):
    w = wait_profile(d, tile, known, declare)
    ron, tsumo = trained_forecast().predict(context(d, w, declare))
    pay_r = w.ron_points / max(1, w.ron_copies)
    pay_t = w.tsumo_points / max(1, w.tsumo_copies)
    gain = ron * pay_r + tsumo * pay_t
    return w, ron + tsumo, gain, gain / max(1e-9, ron + tsumo)


def alternatives(d, parent, risk):
    trace = d.trace or PolicyTrace()
    choice = parent.act(replace(d, trace=trace))
    indices = list(trace.scores)
    cuts = [
        declaration_cut(d, parent) if d.legal[i].action_type == T.Riichi else i
        for i in indices
    ]
    prob, loss = estimates(evidence(d, cuts), risk)
    known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
    unseen = unseen_counts(d)
    river = {t // 4 for t in d.discards[d.seat]}
    dora = [dora_kind(t) for t in d.indicators]
    bonus = sum((t in RED) + dora.count(t // 4) for t in d.hand)
    phase = min(len(d.discards[d.seat]) / 18, 1.0)
    threatened = float(any(d.riichi))
    leader = float(d.scores[d.seat] == max(d.scores) and d.round_wind > 0)
    top = trace.scores[choice]
    rows = []
    for j, (i, cut) in enumerate(zip(indices, cuts)):
        declare = d.legal[i].action_type == T.Riichi
        tile = d.legal[cut].tile
        hand = list(d.hand)
        hand.remove(tile)
        distance = calculate_shanten(hand)
        kept = bonus - (tile in RED) - dora.count(tile // 4)
        p, cost = float(prob[j]), float(loss[j])
        prior = (trace.scores[i] - top) / trace.temperature
        copies = furiten = live = payment = gain = win = width = 0.0
        if distance == 0:
            wait, win, gain, payment = wait_values(d, tile, known, declare)
            copies = wait.unseen
            live = wait.ron_copies
            furiten = float(wait.furiten)
        elif distance == 1:
            width = quality(
                tuple(sorted(t // 4 for t in hand)), 1, unseen, river | {tile // 4}
            )
        cheap = float(distance == 0 and payment < 4000)
        narrow = float(distance == 0 and live <= 3)
        value = min(gain / 4000, 3)
        loss_k = cost / 1000
        offense = [
            distance,
            distance == 0,
            distance == 1,
            max(-12.0, prior) / 6,
            kept / 3,
            copies / 8,
            live / 8,
            furiten,
            win,
            value,
            min(payment / 8000, 3),
            width / 2,
            declare,
            declare * phase,
            narrow,
            cheap,
            phase * win,
            value * phase,
            value * declare,
            win * declare,
            declare * narrow,
        ]
        defense = [
            10 * p,
            loss_k,
            loss_k * phase,
            loss_k * leader,
            loss_k * distance,
            loss_k * value,
            loss_k * cheap,
            loss_k * narrow,
            threatened * win,
            threatened * declare,
            threatened * distance,
            threatened * value,
            threatened * cheap,
            threatened * narrow,
            threatened * kept / 3,
        ]
        rows.append(
            dict(
                i=i,
                cut=cut,
                prior=prior,
                cost=cost,
                p=p,
                gain=gain,
                live=live,
                copies=copies,
                payment=payment,
                distance=distance,
                declare=declare,
                offense=offense,
                defense=defense,
            )
        )
    return choice, rows


class PushValue:
    def __init__(self, model):
        self.parent = ReleasedDiscard()
        self.risk = unpack(model["risk"])
        self.scale = model["scale"]
        self.surplus = model.get("surplus")
        self.targeted = model.get("targeted")
        self.monitor = None
        self.weights = np.asarray(model["weights"], dtype=float)

    def act(self, d):
        if not considered(d):
            i = self.parent.act(d)
            if d.trace is not None:
                indices = [
                    j for j, a in enumerate(d.legal) if a.action_type == T.Discard
                ]
                if indices:
                    p, loss = estimates(evidence(d, indices), self.risk)
                    for j, chance, cost in zip(indices, p, loss):
                        d.trace.ron_risk[j] = float(chance)
                        d.trace.notes[j] = (
                            d.trace.notes.get(j, "")
                            + f" · immediate expected loss {cost:.0f} pts"
                        ).lstrip(" ·")
            return i
        choice, rows = alternatives(d, self.parent, self.risk)
        scores = []
        for row in rows:
            if self.targeted:
                reward, defense = self.targeted
                excess = max(0, row["cost"] - 140)
                if row["distance"] == 0:
                    # A higher expected return justifies more immediate exposure.
                    gain = row["gain"]
                    adjustment = -8 * excess / (500 + gain)
                    adjustment += (
                        reward * min(1.0, excess / 300) * math.log1p(gain / 1500)
                    )
                else:
                    adjustment = -defense * excess / 1000
            elif self.surplus:
                gain_scale, risk_scale = self.surplus
                reference = 1000 - 600 * min(len(d.discards[d.seat]) / 18, 1.0)
                gain = row["gain"] if row["distance"] == 0 else reference
                adjustment = gain_scale * math.log((500 + gain) / (500 + reference))
                adjustment -= risk_scale * row["cost"] / (500 + gain)
                if self.weights.size:
                    adjustment += 2 * float(
                        self.weights @ (row["offense"] + row["defense"])
                    )
            elif not self.weights.size:
                adjustment = -row["cost"] / 1000
            else:
                x = row["offense"] + row["defense"]
                adjustment = float(self.weights @ x[: len(self.weights)])
            # Keep the full original prior in play, even outside the training shortlist.
            scores.append(row["prior"] + self.scale * adjustment)
        if d.trace is not None:
            trace = d.trace
            trace.metric = "Push and wait value"
            trace.detail = "Immediate ron chance and average loss per discard include all opponents."
            trace.temperature = 1.0
            trace.probabilities.clear()
            for r, score, share in zip(rows, scores, softmax(scores, 1.0)):
                i = r["i"]
                trace.scores[i] = score
                trace.probabilities[i] = share
                trace.ron_risk[i] = r["p"]
                note = f" · immediate expected loss {r['cost']:.0f} pts"
                if r["distance"] == 0:
                    note += (
                        f" · {r['live']}/{r['copies']} unseen copies legal for ron"
                        f" · estimated payment on win {r['payment']:.0f} pts"
                    )
                trace.notes[i] = (trace.notes.get(i, "") + note).lstrip(" ·")
        pick = rows[
            max(range(len(rows)), key=lambda j: (scores[j], rows[j]["i"] == choice))
        ]
        if self.monitor is not None:
            self.monitor(d, choice, rows, pick)
        return pick["i"]
