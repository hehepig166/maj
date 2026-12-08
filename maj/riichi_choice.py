"""Learn the value of declaring now versus the best quiet tenpai discard."""
from dataclasses import dataclass
import math

from riichienv import HandEvaluator, calculate_shanten
from riichienv.convert import tid_to_mjai

from .call_policy import tournament_model
from .hand_value import wait_profile


FEATURES = (
    "live_copies", "wait_kinds", "furiten", "upgrade_draw_share", "dama_ron_fraction",
    "dama_ron_k", "dama_tsumo_k", "extra_ron_k", "extra_tsumo_k", "reach_live_copies",
    "turn_fraction", "riichi_opponents", "open_opponents", "dealer", "round_progress",
    "late_leader", "late_last", "stick_costs_rank", "lead_over_second_k", "gap_to_first_k",
    "narrow_late", "narrow_threat", "narrow_upgrade", "dama_value_late", "dama_value_threat",
    "no_ron_early", "late_leader_dama", "last_with_upside", "furiten_late", "honba", "sticks",
)


def wider_draw_share(d, cut, profile, known):
    """Unseen draws allowing a non-furiten structural wait at least two copies wider."""
    hand = list(d.hand)
    hand.remove(cut)
    river = {t // 4 for t in (*d.discards[d.seat], cut)}
    available = [[t for t in range(4*k, 4*k+4) if t not in known] for k in range(34)]
    total = sum(map(len, available))
    target = 2 + (0 if profile.furiten else profile.unseen)
    improved = 0
    for kind, copies in enumerate(available):
        if not copies or kind in profile.waits:
            continue
        drawn = copies[0]
        for discard_kind in {t // 4 for t in hand}:
            other = next(t for t in hand if t // 4 == discard_kind)
            after = hand.copy()
            after.remove(other)
            after.append(drawn)
            if calculate_shanten(after) != 0:
                continue
            waits = HandEvaluator(after, list(d.hand_melds)).get_waits()
            if discard_kind in waits or river.intersection(waits):
                continue
            width = sum(len(available[w]) - (w == kind) for w in waits)
            if width >= target:
                improved += len(copies)
                break
    return improved / max(1, total)


def feature_row(d, reach_tile, dama_tile):
    known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
    quiet = wait_profile(d, dama_tile, known, False)
    reach = wait_profile(d, reach_tile, known, True)
    upgrade = wider_draw_share(d, dama_tile, quiet, known)
    qr, qt = (x / 1000 for x in quiet.payments())
    rr, rt = (x / 1000 for x in reach.payments())
    turn = min(1., len(d.discards[d.seat]) / 18)
    threats = sum(ready for i, ready in enumerate(d.riichi) if i != d.seat)
    opens = sum(bool(n) for i, n in enumerate(d.open_meld_counts) if i != d.seat)
    others = [score for i, score in enumerate(d.scores) if i != d.seat]
    own = d.scores[d.seat]
    rank = 1 + sum((s, -i) > (own, -d.seat) for i, s in enumerate(d.scores))
    after_stick = 1 + sum((s, -i) > (own-1000, -d.seat) for i, s in enumerate(d.scores) if i != d.seat)
    progress = min(1., (4*d.round_wind+d.hand_index) / 7)
    late = d.round_wind >= 1 and (d.hand_index >= 2 or d.round_wind >= 2)
    lead, last = late and rank == 1, late and rank == 4
    narrow = quiet.unseen <= 3
    return (quiet.unseen, len(quiet.waits), int(quiet.furiten), upgrade,
            quiet.ron_copies / max(1, quiet.unseen), qr, qt, rr-qr, rt-qt, reach.unseen,
            turn, threats, opens, int(d.seat == d.dealer), progress, int(lead), int(last),
            after_stick-rank, min(30, max(0,own-max(others))/1000),
            min(30,max(0,max(others)-own)/1000), narrow*turn, narrow*threats,
            narrow*upgrade, qr*turn, qr*threats, (quiet.ron_copies == 0)*(1-turn),
            lead*qr, last*(rr-qr), quiet.furiten*turn, d.honba, d.sticks)


# Fixed bins preserve discontinuities such as losing ron or crossing a payment limit.
AXES = (
    ("width", (1, 2, 3, 4, 5, 7)), ("silent_ron_k", (0, 1.9, 3.9, 7.9, 11.9, 17.9)),
    ("upgrade", (0, .08, .18)), ("turn", (.32, .65)), ("threat", (0,)),
    ("end_lead", (0,)), ("end_last", (0,)), ("furiten", (0,)),
    ("deposit_rank_cost", (0,)), ("ron_gain_k", (0, 2, 5)),
)
PAIRS = ((0,1),(0,2),(0,3),(0,4),(0,7),(1,3),(1,4),(1,5),(1,6),(1,9),(3,4),(4,5),(5,8))
BIN_NAMES = tuple(f"{name}_bin_{i}" for name,edges in AXES for i in range(len(edges)+1)) + tuple(
    f"{AXES[a][0]}_{i}_by_{AXES[b][0]}_{j}"
    for a,b in PAIRS for i in range(len(AXES[a][1])+1) for j in range(len(AXES[b][1])+1)
)


def expand(row):
    values = [row[i] for i in (0,5,3,10,11,15,16,2,17,7)]
    bins = [sum(v > e for e in edges) for v, (_,edges) in zip(values,AXES)]
    main = [int(k == bins[a]) for a,(_,edges) in enumerate(AXES) for k in range(len(edges)+1)]
    interactions = [int(i == bins[a] and j == bins[b]) for a,b in PAIRS
                    for i in range(len(AXES[a][1])+1) for j in range(len(AXES[b][1])+1)]
    return (*row, *main, *interactions)


@dataclass(frozen=True)
class RiichiHead:
    bias: float
    weights: tuple
    margin: float
    nonlinear: bool = False
    deadband: float = 0.

    @classmethod
    def load(cls, model):
        nonlinear = model['version'] == 2
        names = (*FEATURES, *BIN_NAMES) if nonlinear else FEATURES
        if model['version'] not in (1, 2) or tuple(model['features']) != names:
            raise ValueError("Incompatible riichi checkpoint")
        values = model['weights']
        band = model.get('deadband', 0.)
        if band < 0 or len(values) != len(names) or not all(map(math.isfinite, [*values, model['bias'], model['margin'], band])):
            raise ValueError("Invalid riichi coefficients")
        return cls(model['bias'], tuple(values), model['margin'], nonlinear, band)

    def advantage(self, row):
        if self.nonlinear:
            row = expand(row)
        return self.bias + sum(w*x for w, x in zip(self.weights, row)) - self.margin

    def __call__(self, d, reach, reach_cut, dama, quiet_score, base_score, temperature):
        row = feature_row(d, d.legal[reach_cut].tile, d.legal[dama].tile)
        advantage = self.advantage(row)
        fallback = self.nonlinear and abs(advantage) <= self.deadband
        if d.trace:
            known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
            profile = wait_profile(d, d.legal[dama].tile, known, False)
            waits = ", ".join(
                f"{tid_to_mjai(k*4+1)}×{sum(tile not in known for tile in range(4*k,4*k+4))}"
                for k in profile.waits
            )
            note = (f"Estimated riichi advantage {advantage:+.2f} utility units vs dama on "
                    f"{tid_to_mjai(d.legal[dama].tile)} · dama waits {waits} ({row[0]} unseen)"
                    f" · turn {len(d.discards[d.seat])+1}, {row[11]} opposing riichi"
                    f" · silent base ron {row[5]*1000:,.0f} pts averaged over unseen waits"
                    f" · {round(100*row[3])}% of unseen draws can widen the quiet wait")
            if fallback:
                note += " · within the fitted override threshold, using B0 scores"
            d.trace.notes[reach] += " · " + note
            d.trace.notes[dama] += " · " + note
        return base_score if fallback else quiet_score + temperature * advantage


def policy(model):
    agent = tournament_model("B0")
    agent.declaration_head = RiichiHead.load(model)
    return agent
