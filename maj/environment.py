"""One seeded four-player match. Seat 0 is initial East."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from riichienv import Action, GameRule, Meld, RiichiEnv


@dataclass
class PolicyTrace:
    """Optional record of the comparisons made during a single act() call."""
    metric: str = ''
    detail: str = ''
    scores: dict[int, float] = field(default_factory=dict)
    notes: dict[int, str] = field(default_factory=dict)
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


class Agent(Protocol):
    def act(self, decision: Decision) -> int:
        """Return an index into this decision's legal actions."""
        ...


def observe(obs, *, trace=False):
    melds = obs.melds
    return Decision(
        obs.player_id, tuple(obs.hand), obs.drawn_tile, tuple(obs.scores),
        obs.round_wind, obs.kyoku_index, obs.oya, obs.honba, obs.riichi_sticks,
        tuple(obs.dora_indicators), tuple(map(tuple, obs.discards)),
        tuple(obs.riichi_declared), tuple(obs.new_events()), tuple(obs.legal_actions()),
        tuple(tile for seat_melds in melds for meld in seat_melds for tile in meld.tiles),
        tuple(tuple(m.tiles) for m in melds[obs.player_id]),
        PolicyTrace() if trace else None, tuple(melds[obs.player_id]),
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
    decisions = 0
    while not game.done():
        moves = {}
        for seat, raw in pending.items():
            decision = observe(raw, trace=trace_scores)
            index = agents[seat].act(decision)
            if type(index) is not int or not 0 <= index < len(decision.legal):
                raise ValueError(f"Illegal action index {index!r} from seat {seat}")
            if on_choice is not None:
                on_choice(decision, index)
            moves[seat] = decision.legal[index]
        decisions += len(moves)
        pending = game.step(moves)
    return dict(seed=seed, scores=game.scores(), ranks=game.ranks(), decisions=decisions)
