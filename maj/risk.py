"""Seat-visible riichi wait risk and a discard policy using the fitted estimate."""

import json
from math import exp
from riichienv.convert import mjai_to_tid
from .call_policy import CallPolicy, champion
from .efficiency import discard_options, dora_kind, unseen_counts


class PassedTiles:
    """Tile kinds discarded after an opponent's accepted riichi, tracked per hand."""

    def __init__(self):
        self.active = set()
        self.safe = [set() for _ in range(4)]

    def update(self, events):
        for message in events:
            event = json.loads(message)
            kind = event['type']
            if kind == 'start_kyoku':
                self.active.clear()
                self.safe = [set() for _ in range(4)]
            elif kind == 'reach_accepted':
                self.active.add(event['actor'])
            elif kind == 'dahai':
                t = mjai_to_tid(event['pai']) // 4
                for s in self.active:
                    self.safe[s].add(t)


def risk_features(kind, unseen, river, indicators, turn):
    rank = kind % 9 + 1
    honor = kind >= 27
    routes = []
    if not honor:
        if rank <= 6:
            routes.append((kind + 1, kind + 2, kind + 3))
        if rank >= 4:
            routes.append((kind - 1, kind - 2, kind - 3))
    live = sum(end not in river and min(unseen[a], unseen[b]) > 0 for a, b, end in routes)
    narrow = sum(end not in river and min(unseen[a], unseen[b]) == 1 for a, b, end in routes)
    middle = not honor and 1 < rank < 9 and unseen[kind - 1] > 0 and unseen[kind + 1] > 0
    return (
        1,
        int(honor),
        int(not honor and rank in (1, 9)),
        int(not honor and rank in (2, 8)),
        int(not honor and rank in (3, 7)),
        unseen[kind] / 4,
        int(unseen[kind] >= 2),
        live / 2,
        narrow / 2,
        int(middle),
        int(kind in indicators),
        min(18, turn) / 18,
    )


def probability(weights, features):
    z = sum(w * x for w, x in zip(weights, features))
    return 1 / (1 + exp(-max(-35, min(35, z))))


class RiskPolicy(CallPolicy):
    def __init__(self, risk_weights, cost):
        base = champion()
        super().__init__(base.weights, base.tanyao, base.value_gain)
        self.risk_weights = risk_weights
        self.cost = cost
        self.passed = PassedTiles()

    def act(self, d):
        self.passed.update(d.events)
        return super().act(d)

    def discard(self, d, candidates):
        threats = [s for s in range(4) if s != d.seat and d.riichi[s]]
        if not threats or len(candidates) == 1:
            return super().discard(d, candidates)
        safe = {s: self.passed.safe[s] | {t // 4 for t in d.discards[s]} for s in threats}
        candidates = self.discard_candidates(d, candidates)
        options = discard_options(d, candidates)
        unseen = unseen_counts(d)
        indicators = {dora_kind(t) for t in d.indicators}

        def priority(option):
            i, features, tie = option
            kind = d.legal[i].tile // 4
            score = sum(w * x for w, x in zip(self.weights, features))
            for s in threats:
                if kind not in safe[s]:
                    f = risk_features(kind, unseen, safe[s], indicators, len(d.discards[s]))
                    score -= (
                        self.cost
                        * probability(self.risk_weights, f)
                        * (1.5 if s == d.dealer else 1)
                    )
            if d.trace:
                d.trace.metric = 'Risk-adjusted score'
                d.trace.detail = 'Prefer the highest weighted score after allowing for deal-in risk.'
                d.trace.scores[i] = score
            return score, tie

        return max(options, key=priority)[0]
