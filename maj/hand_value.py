"""Seat-visible discard flexibility and conditional payments for a tenpai wait."""
import json
import math
from dataclasses import dataclass, replace

from riichienv import Conditions, HandEvaluator, calculate_shanten

from .efficiency import RED, unseen_counts


def adjacent_copies(kind, unseen):
    if kind >= 27:
        return 0
    return sum(unseen[k] for k in range(max(0, kind - 2), min(27, kind + 3))
               if k != kind and k // 9 == kind // 9)


@dataclass(frozen=True)
class WaitProfile:
    waits: tuple
    furiten: bool
    unseen: int
    ron_copies: int
    tsumo_copies: int
    ron_points: int
    tsumo_points: int

    def payments(self):
        if not self.unseen:
            return 0., 0.
        return self.ron_points / self.unseen, self.tsumo_points / self.unseen


def wait_profile(d, cut, known, riichi, *, respect_pass=True):
    hand = list(d.hand)
    hand.remove(cut)
    evaluator = HandEvaluator(hand, list(d.hand_melds))
    waits = evaluator.get_waits()
    river = {t // 4 for t in (*d.discards[d.seat], cut)}
    furiten = bool(river.intersection(waits)) or (respect_pass and d.passed_ron_after_riichi)
    ron = Conditions(riichi=riichi, player_wind=(d.seat-d.dealer) % 4, round_wind=d.round_wind)
    tsumo = replace(ron, tsumo=True)
    total_ron = total_tsumo = count = ron_copies = tsumo_copies = 0
    for kind in waits:
        available = [t for t in range(4*kind, 4*kind+4) if t not in known]
        # Ordinary copies of the same tile pay identically. Red fives can pay more.
        for red in (False, True):
            group = [t for t in available if (t in RED) == red]
            if not group:
                continue
            n = len(group)
            if not furiten:
                win = evaluator.calc(group[0], list(d.indicators), ron)
                if win.is_win:
                    ron_copies += n
                    total_ron += n * win.ron_agari
            win = evaluator.calc(group[0], list(d.indicators), tsumo)
            if win.is_win:
                points = (3 * win.tsumo_agari_ko if d.seat == d.dealer else
                          win.tsumo_agari_oya + 2 * win.tsumo_agari_ko)
                tsumo_copies += n
                total_tsumo += n * points
            count += n
    return WaitProfile(tuple(sorted(waits)), furiten, count, ron_copies, tsumo_copies, total_ron, total_tsumo)


def wait_payments(d, cut, known, riichi):
    """Historical payment feature used in saved policies."""
    return wait_profile(d, cut, known, riichi, respect_pass=False).payments()


def declaration_pending(d):
    if d.riichi[d.seat]:
        return True
    if not d.events:
        return False
    last = json.loads(d.events[-1])
    return last.get('type') == 'reach' and last.get('actor') == d.seat


def value_options(d, options, loss_index, *, riichi, use_shape=True, use_value=True, annotate=False, profiles=None):
    unseen = unseen_counts(d)
    known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
    scored = []
    for i, features, tie in options:
        cut = d.legal[i].tile
        shape = -adjacent_copies(cut // 4, unseen) / 8 if use_shape else 0.
        value = 0.
        if use_value and features[loss_index] == 0:
            # Positive ukeire also occurs far from tenpai. Check the actual shape.
            hand = list(d.hand)
            hand.remove(cut)
            if calculate_shanten(hand) == 0:
                profile = wait_profile(d, cut, known, riichi, respect_pass=profiles is not None)
                if profiles is not None:
                    profiles[i] = profile
                ron, tsumo = profile.payments()
                value = math.log1p((2*ron + tsumo) / 9000)
                if annotate and d.trace:
                    d.trace.notes[i] += f' · mean base ron {ron:,.0f} / tsumo {tsumo:,.0f} pts on unseen waits'
        scored.append((i, (*features, shape, value), tie))
    return scored
