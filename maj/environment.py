"""One seeded four-player match. Seat 0 is initial East."""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from riichienv import Action, GameRule, RiichiEnv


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


class Agent(Protocol):
    def act(self, decision: Decision) -> int:
        """Return an index into this decision's legal actions."""
        ...


def observe(obs):
    return Decision(
        obs.player_id, tuple(obs.hand), obs.drawn_tile, tuple(obs.scores),
        obs.round_wind, obs.kyoku_index, obs.oya, obs.honba, obs.riichi_sticks,
        tuple(obs.dora_indicators), tuple(map(tuple, obs.discards)),
        tuple(obs.riichi_declared), tuple(obs.new_events()), tuple(obs.legal_actions()),
    )


def engine(seed=0):
    return RiichiEnv(seed=seed, game_mode="4p-red-half", rule=GameRule.default_mjsoul())


def play(seed: int, agents: Sequence[Agent]) -> dict:
    if len(agents) != 4:
        raise ValueError("A match requires four seats")
    game = engine(seed)
    pending = game.reset(seed=seed)
    decisions = 0
    while not game.done():
        moves = {}
        for seat, raw in pending.items():
            decision = observe(raw)
            index = agents[seat].act(decision)
            if type(index) is not int or not 0 <= index < len(decision.legal):
                raise ValueError(f"Illegal action index {index!r} from seat {seat}")
            moves[seat] = decision.legal[index]
        decisions += len(moves)
        pending = game.step(moves)
    return dict(seed=seed, scores=game.scores(), ranks=game.ranks(), decisions=decisions)
