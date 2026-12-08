"""One seeded four-player match. Seat 0 is initial East."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from riichienv import Action, ActionType, GameRule, Meld, RiichiEnv


@dataclass
class PolicyTrace:
    """Optional record of the comparisons made during a single act() call."""
    metric: str = ''
    detail: str = ''
    scores: dict[int, float] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)
    ron_risk: dict[int, float] = field(default_factory=dict)
    equivalent: dict[int, int] = field(default_factory=dict)
    recommendation: int | None = None
    temperature: float | None = None
    probabilities: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    seat: int
    hand: tuple[int, ...]
    drawn_tile: int | None
    scores: tuple[int, ...]
    round_wind: int
    hand_index: int
    dealer: int
    honba: int
    sticks: int
    indicators: tuple[int, ...]
    discards: tuple[tuple[int, ...], ...]
    riichi: tuple[bool, ...]
    events: tuple[str, ...]  # Incremental seat-filtered MJAI, including public calls.
    legal: tuple[Action, ...]
    meld_tiles: tuple[int, ...] = ()
    own_melds: tuple[tuple[int, ...], ...] = ()
    trace: PolicyTrace | None = field(default=None, compare=False, repr=False)
    hand_melds: tuple[Meld, ...] = field(default=(), compare=False, repr=False)
    open_meld_counts: tuple[int, ...] = (0, 0, 0, 0)
    # Bit sets of tile kinds discarded since each player's accepted riichi.
    passed_since_riichi: tuple[int, ...] = (0, 0, 0, 0)
    passed_ron_after_riichi: bool = False
    public_melds: tuple[tuple[tuple[int, ...], ...], ...] = ((), (), (), ())


class Agent(Protocol):
    def act(self, decision: Decision) -> int:
        """Return an index into this decision's legal actions."""
        ...


class DiscardHistory:
    """Public discard chronology shared by every seat, including after a policy switch."""
    def __init__(self):
        self.hand_id = None
        self.passed = (0, 0, 0, 0)
        self.declined_ron = set()

    @staticmethod
    def hand_key(obs):
        return obs.round_wind, obs.kyoku_index, obs.honba, obs.oya

    def masks(self, obs):
        return self.passed if self.hand_key(obs) == self.hand_id else (0, 0, 0, 0)

    def record(self, pending, moves):
        if not moves:
            return
        key = self.hand_key(next(iter(pending.values())))
        if key != self.hand_id:
            self.hand_id = key
            self.passed = (0, 0, 0, 0)
            self.declined_ron.clear()
        for seat, action in moves.items():
            if action.action_type in (ActionType.Pass, ActionType.Chi, ActionType.Pon, ActionType.Daiminkan):
                obs = pending[seat]
                if obs.riichi_declared[seat] and any(a.action_type == ActionType.Ron for a in obs.legal_actions()):
                    self.declined_ron.add(seat)
            if action.action_type == ActionType.Discard:
                obs = pending[seat]
                passed = self.masks(obs)
                bit = 1 << (action.tile // 4)
                self.passed = tuple((mask | bit) if ready else mask
                                    for mask, ready in zip(passed, obs.riichi_declared))


def observe(obs, *, trace=False, history=None):
    melds = obs.melds
    riichi = tuple(obs.riichi_declared)
    return Decision(
        obs.player_id, tuple(obs.hand), obs.drawn_tile, tuple(obs.scores),
        obs.round_wind, obs.kyoku_index, obs.oya, obs.honba, obs.riichi_sticks,
        tuple(obs.dora_indicators), tuple(map(tuple, obs.discards)),
        riichi, tuple(obs.new_events()), tuple(obs.legal_actions()),
        tuple(tile for seat_melds in melds for meld in seat_melds for tile in meld.tiles),
        tuple(tuple(m.tiles) for m in melds[obs.player_id]),
        PolicyTrace() if trace else None, tuple(melds[obs.player_id]),
        tuple(sum(m.opened for m in player) for player in melds),
        history.masks(obs) if history is not None else (0, 0, 0, 0),
        history is not None and history.hand_id == history.hand_key(obs) and obs.player_id in history.declined_ron,
        tuple(tuple(tuple(m.tiles) for m in player) for player in melds),
    )


def engine(seed=0):
    return RiichiEnv(seed=seed, game_mode="4p-red-half", rule=GameRule.default_mjsoul())


def play(seed: int, agents: Sequence[Agent]) -> dict:
    return run_match(engine(seed), seed, agents)


def run_match(game: RiichiEnv, seed: int, agents: Sequence[Agent],
              on_choice: Callable[[Decision, int], None] | None = None, *, trace_scores=False) -> dict:
    """Run the same match loop with optional capture of validated policy choices."""
    if len(agents) != 4:
        raise ValueError("A match requires four seats")
    pending = game.reset(seed=seed)
    history = DiscardHistory()
    decisions = 0
    while not game.done():
        moves = {}
        for seat, raw in pending.items():
            decision = observe(raw, trace=trace_scores, history=history)
            index = agents[seat].act(decision)
            if type(index) is not int or not 0 <= index < len(decision.legal):
                raise ValueError(f"Illegal action index {index!r} from seat {seat}")
            if on_choice is not None:
                on_choice(decision, index)
            moves[seat] = decision.legal[index]
        decisions += len(moves)
        history.record(pending, moves)
        pending = game.step(moves)
    return dict(seed=seed, scores=game.scores(), ranks=game.ranks(), decisions=decisions)
