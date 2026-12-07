"""One resumable local table. The human is initial East (seat zero)."""

import json
import secrets
from pathlib import Path

from riichienv import ActionType as T
from riichienv.convert import tid_to_mjai

from .call_policy import CallPolicy, champion
from .environment import engine, observe
from .replay import action_label


class Table:
    def __init__(self, seed, policy='calls-v2'):
        self.seed = seed
        self.policy = policy
        self.id = secrets.token_hex(12)
        self.picks = []
        self.game = engine(seed)
        self.pending = self.game.reset(seed=seed)
        self.agents = [None] + [self.opponent() for _ in range(3)]
        self.advance()

    def opponent(self):
        if self.policy == 'calls-v2':
            return champion()
        if self.policy == 'calls':
            return CallPolicy.load()
        raise ValueError('unknown saved opponent')

    def advance(self, human=None):
        while not self.game.done():
            if 0 in self.pending and human is None:
                return
            moves = {}
            for seat, raw in self.pending.items():
                d = observe(raw)
                i = human if seat == 0 else self.agents[seat].act(d)
                moves[seat] = d.legal[i]
            self.pending = self.game.step(moves)
            human = None

    def choose(self, i):
        if (
            self.game.done()
            or type(i) is not int
            or not 0 <= i < len(self.pending[0].legal_actions())
        ):
            raise ValueError('This move is unavailable.')
        self.advance(i)
        self.picks.append(i)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        data = dict(version=1, policy=self.policy, seed=self.seed, id=self.id, picks=self.picks)
        temp.write_text(json.dumps(data), encoding='utf8')
        temp.replace(path)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data['version'] != 1:
            raise ValueError('unknown save format')
        table = cls(data['seed'], data['policy'])
        table.id = data['id']
        for i in data['picks']:
            table.choose(i)
        return table

    def state(self):
        game = self.game
        done = game.done()
        state = dict(
            id=self.id,
            revision=len(self.picks),
            done=done,
            scores=game.scores(),
            ranks=game.ranks(),
            policy=self.policy,
        )
        last_hand = None
        outcomes = []
        recent = []
        for e in game.mjai_log:
            kind = e['type']
            if kind == 'start_kyoku':
                last_hand = f"{e['bakaze']}{e['kyoku']} · {e['honba']} honba"
                recent = []
            elif kind in ('hora', 'ryukyoku'):
                outcomes.append(
                    dict(
                        hand=last_hand,
                        kind=kind,
                        actor=e.get('actor'),
                        target=e.get('target'),
                        reason=e.get('reason'),
                        deltas=e['deltas'],
                    )
                )
            elif kind in ('dahai', 'reach', 'pon', 'chi', 'ankan', 'kakan', 'daiminkan'):
                recent.append(dict(actor=e['actor'], kind=kind, tile=e.get('pai')))
        state.update(outcomes=outcomes, recent=recent[-8:])
        if done:
            return state
        raw = self.pending[0]
        d = observe(raw)

        def tile(t):
            return tid_to_mjai(t)

        ordered = sorted(d.hand, key=lambda t: (t == d.drawn_tile, t))
        state.update(
            wind=d.round_wind,
            number=d.hand_index + 1,
            honba=d.honba,
            sticks=d.sticks,
            dealer=d.dealer,
            indicators=list(map(tile, d.indicators)),
            riichi=d.riichi,
            rivers=[[tile(t) for t in river] for river in d.discards],
            melds=[[[tile(t) for t in m.tiles] for m in melds] for melds in raw.melds],
            hand=[dict(tile=tile(t), drawn=t == d.drawn_tile) for t in ordered],
            actions=[
                dict(
                    label=action_label(d, a),
                    hand=ordered.index(a.tile) if a.action_type == T.Discard else None,
                )
                for a in d.legal
            ],
        )
        return state
