"""Seat-visible probabilities of winning on the current tenpai wait."""

import json
from math import log1p
from functools import lru_cache
from pathlib import Path

from riichienv.convert import tid_to_mjai
from .efficiency import unseen_counts
from .hand_value import wait_profile


def width(copies):
    return sum(copies >= edge for edge in (1, 3, 5, 8))


def context(d, profile, riichi):
    threat = any(ready for seat, ready in enumerate(d.riichi) if seat != d.seat)
    return (
        min(5, len(d.discards[d.seat]) // 3),
        width(profile.ron_copies),
        width(profile.tsumo_copies),
        int(threat),
        int(riichi),
    )


class WinForecast:
    def __init__(self, depth, rates):
        self.depth = depth
        self.rates = rates

    def predict(self, features):
        path = tuple(features[: self.depth])
        while path and path not in self.rates:
            path = path[:-1]
        ron, tsumo = self.rates[path]
        return (ron if features[1] else 0.0, tsumo if features[2] else 0.0)

    def dump(self):
        return dict(
            version=1, depth=self.depth, rows=[[*key, *val] for key, val in sorted(self.rates.items())]
        )

    @classmethod
    def load(cls, data):
        if data['version'] != 1 or data['depth'] not in (2, 5):
            raise ValueError('Invalid win forecast')
        rates = {tuple(r[:-2]): tuple(r[-2:]) for r in data['rows']}
        if () not in rates or any(min(p) < 0 or sum(p) > 1 for p in rates.values()):
            raise ValueError('Invalid outcome probabilities')
        return cls(data['depth'], rates)


@lru_cache(maxsize=1)
def trained_forecast():
    return WinForecast.load(
        json.loads((Path(__file__).resolve().parents[1] / 'data/policies/own_win.json').read_text())
    )


ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def yaku_route(counts, sets, unseen, closed):
    """Bounded shape bonus. Compare competing routes without adding overlapping han."""
    routes = [(0.0, '')]
    free = 4 - len(sets)

    def target(label, value, needed, slots):
        if slots > free:
            return
        missing = 0
        for kind, count in needed:
            short = max(0, count - counts[kind])
            if short > unseen[kind]:
                return
            missing += short
            if missing > 2:
                return
        routes.append((value / (2**missing), label))

    for suit in range(3):
        if any(k < 27 and k // 9 != suit for meld in sets for k in meld):
            continue
        off = sum(counts[: 9 * suit]) + sum(counts[9 * suit + 9 : 27])
        if off <= 3:
            routes.append(((3 if closed else 2) / 2**off, 'honitsu'))
            outside = off + sum(counts[27:])
            if outside <= 3 and all(k < 27 for meld in sets for k in meld):
                routes.append(((6 if closed else 5) / 2**outside, 'chinitsu'))
    for rank in range(7):
        missing_suits = []
        for suit in range(3):
            start = 9 * suit + rank
            sequence = (start, start + 1, start + 2)
            if sequence not in sets:
                missing_suits.extend(sequence)
            if closed and sum(counts[k] for k in sequence) >= 4:
                target('iipeikou', 1, ((k, 2) for k in sequence), 2)
        target(
            'sanshoku doujun',
            2 if closed else 1,
            ((k, 1) for k in missing_suits),
            len(missing_suits) // 3,
        )
    dragons = [k for k in (31, 32, 33) if not any(m[0] == m[-1] == k for m in sets)]
    target('daisangen', 4, ((k, 3) for k in dragons), len(dragons))
    if not sets:
        missing = [k for k in ORPHANS if counts[k] == 0]
        pair = any(counts[k] >= 2 for k in ORPHANS)
        if (
            len(missing) + (not pair) <= 2
            and all(unseen[k] for k in missing)
            and (pair or any(counts[k] + unseen[k] >= 2 for k in ORPHANS))
        ):
            routes.append((4 / 2 ** (len(missing) + (not pair)), 'kokushi musou'))
    return max(routes)


def offense_options(d, options, profiles, riichi, declaring, use_routes, annotate):
    """Project ordinary win payments and express riichi's commitment on the probability scale."""
    predictor = trained_forecast()
    sets = tuple(tuple(sorted(t // 4 for t in meld)) for meld in d.own_melds)
    closed = not any(m.opened for m in d.hand_melds)
    counts = [0] * 34
    for tile in d.hand:
        counts[tile // 4] += 1
    unseen = unseen_counts(d) if use_routes and not profiles else ()
    routes = {}
    scored = []
    for i, features, tie in options:
        wait = profiles.get(i)
        return_value = commitment = route = 0.0
        if wait is not None:
            ron, tsumo = predictor.predict(context(d, wait, riichi))
            expected = ron * wait.ron_points / max(
                1, wait.ron_copies
            ) + tsumo * wait.tsumo_points / max(1, wait.tsumo_copies)
            return_value = log1p(expected / 1000)
            commitment = (1 - ron - tsumo) if declaring else 0.0
            if d.trace and annotate:
                d.trace.notes[i] += (
                    f' · win on this wait {100*(ron+tsumo):.1f}%'
                    f' (ron {100*ron:.1f}%, tsumo {100*tsumo:.1f}%)'
                    f' · unseen ron/tsumo copies {wait.ron_copies}/{wait.tsumo_copies}'
                )
                if wait.furiten and 'furiten' not in d.trace.notes[i]:
                    d.trace.notes[i] += ' · furiten'
        elif unseen:
            kind = d.legal[i].tile // 4
            if kind not in routes:
                counts[kind] -= 1
                routes[kind] = yaku_route(counts, sets, unseen, closed)
                counts[kind] += 1
            route, name = routes[kind]
            if d.trace and annotate and name:
                d.trace.notes[i] += f' · potential {name}'
        scored.append((i, (*features, return_value, commitment, route), tie))
    return scored


def locked_wait_note(d, i):
    cut = d.legal[i].tile
    known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
    wait = wait_profile(d, cut, known, True)
    ron, tsumo = trained_forecast().predict(context(d, wait, True))
    note = (
        f'Declare and discard {tid_to_mjai(cut)} · win on locked wait {100*(ron+tsumo):.1f}%'
        f' (ron {100*ron:.1f}%, tsumo {100*tsumo:.1f}%)'
    )
    return note + (' · furiten' if wait.furiten else '')
