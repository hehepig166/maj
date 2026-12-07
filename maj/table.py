"""One resumable local table. The human is initial East (seat zero)."""

import json
import secrets
from pathlib import Path

from riichienv import ActionType as T
from riichienv.convert import tid_to_mjai

from .call_policy import DEFAULT_OPPONENT, MATCH_POLICIES
from .environment import DiscardHistory, engine, observe
from .replay import action_label, policy_decision, public_policy_decision


class Table:
    def __init__(self, seed, policy=DEFAULT_OPPONENT):
        self.seed = seed
        self.initial_policy = policy
        self.policy_changes = []
        self.choices = {}
        self.id = secrets.token_hex(12)
        self.picks = []
        self.acknowledged = 0
        self.review = None
        self.discard_history = DiscardHistory()
        self.game = engine(seed)
        self.pending = self.game.reset(seed=seed)
        self._set_policy(policy)
        self.recent_policy = []
        self.policy_history = {}
        self.advance()

    def _set_policy(self, policy):
        if not isinstance(policy, str) or policy not in MATCH_POLICIES:
            raise ValueError('Unknown opponent model.')
        factory = MATCH_POLICIES[policy]
        advisor, *opponents = [factory() for _ in range(4)]
        self.policy = policy
        self.advisor = advisor
        self.agents = [None, *opponents]

    def switch_policy(self, policy):
        if policy != self.policy:
            self._set_policy(policy)
            self.policy_changes.append(dict(revision=self.revision, policy=policy))

    @property
    def revision(self):
        return len(self.picks) + self.acknowledged + len(self.policy_changes)

    def advance(self, human=None, *, ai_frames=None):
        while not self.game.done():
            if 0 in self.pending and human is None:
                return
            moves = {}
            decisions = {}
            log_start = len(self.game.mjai_log)
            recorded = self.choices.setdefault(log_start - 1, [])
            for seat, raw in self.pending.items():
                d = observe(raw, trace=True, history=self.discard_history)
                if seat == 0:
                    d.trace.recommendation = self.advisor.act(d)
                    i = human
                else:
                    i = self.agents[seat].act(d)
                choice = dict(policy_decision(d, i), policy=self.policy)
                recorded.append(choice)
                moves[seat] = d.legal[i]
                if seat != 0 and moves[seat].action_type != T.Pass:
                    decisions[seat] = choice
            # Capture the visible board before an opponent acts, even if the move ends the hand.
            if ai_frames is not None and any(
                seat != 0 and move.action_type != T.Pass for seat, move in moves.items()
            ):
                ai_frames.append(self.state(watching=True))
            winning_moves = {s: m for s, m in moves.items() if m.action_type in (T.Ron, T.Tsumo)}
            self.discard_history.record(self.pending, moves)
            if winning_moves:
                self._step_with_win(moves, winning_moves)
            else:
                self.pending = self.game.step(moves)
            if decisions:
                for event_id, event in enumerate(self.game.mjai_log[log_start:], log_start):
                    seat = event.get('actor')
                    if seat in decisions and event['type'] == json.loads(moves[seat].to_mjai())['type']:
                        choice = decisions.pop(seat)
                        self.policy_history[event_id] = choice
                        public = public_policy_decision(choice)
                        self.recent_policy.append(dict(public, event=event_id, policy=self.policy))
                self.recent_policy = self.recent_policy[-3:]
            if self.review is not None:
                self.review['recent_policy'] = self.recent_policy.copy()
                return
            human = None

    def _step_with_win(self, moves, winning_moves):
        # step() may deal immediately. Retain the old board and claiming observations
        # and reveal only players whose wins the engine actually awards.
        board = self.state(watching=True)
        observations = self.pending
        # RiichiEnv clears win_results when it deals the next hand. Settle a
        # copy from zero balances so the first payment ends that copy's match
        # and retains the engine's exact han, fu and yaku for every winner.
        settlement = self.game.clone()
        settlement.set_scores([0] * 4)
        settlement.step(moves)
        breakdowns = settlement.win_results
        log_start = len(self.game.mjai_log)
        self.pending = self.game.step(moves)
        winners = []
        hand = f"{'ESWN'[board['wind']]}{board['number']} · {board['honba']} honba"
        for event in self.game.mjai_log[log_start:]:
            if event['type'] != 'hora':
                continue
            seat = event['actor']
            raw = observations[seat]
            tile = winning_moves[seat].tile
            concealed = sorted(t for t in raw.hand if t != tile)
            result = dict(actor=seat, target=event['target'], deltas=event['deltas'])
            score = breakdowns[seat]
            winners.append(dict(
                han=score.han, fu=score.fu, yakuman=score.yakuman,
                yaku=[y.name_en for y in score.yaku_list()],
                **result, tile=tid_to_mjai(tile), concealed=list(map(tid_to_mjai, concealed)),
                melds=[list(map(tid_to_mjai, m.tiles)) for m in raw.melds[seat]],
            ))
            board['outcomes'].append(dict(hand=hand, kind='hora', **result))
        if winners:
            board.update(winners=winners, done=self.game.done(),
                         scores=self.game.scores(), ranks=self.game.ranks())
            self.review = board

    def next_hand(self, *, ai_frames=None):
        if self.review is None:
            raise ValueError('There is no winning hand to continue from.')
        self.review = None
        self.acknowledged += 1
        self.advance(ai_frames=ai_frames)

    def choose(self, i, *, ai_frames=None):
        if (
            self.review is not None or self.game.done()
            or type(i) is not int
            or not 0 <= i < len(self.pending[0].legal_actions())
        ):
            raise ValueError('This move is unavailable.')
        self.advance(i, ai_frames=ai_frames)
        self.picks.append(i)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        data = dict(version=2, policy=self.policy, seed=self.seed, id=self.id, picks=self.picks,
                    acknowledged=self.acknowledged)
        if self.policy_changes:
            data.update(version=3, initial_policy=self.initial_policy, policy_changes=self.policy_changes)
        temp.write_text(json.dumps(data), encoding='utf8')
        temp.replace(path)

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding='utf8'))
        if data['version'] not in (1, 2, 3):
            raise ValueError('unknown save format')
        table = cls(data['seed'], data.get('initial_policy', data['policy']))
        table.id = data['id']
        if data['version'] == 1:
            # Legacy saves advanced through earlier wins automatically.
            for pick in data['picks']:
                while table.review is not None:
                    table.next_hand()
                table.choose(pick)
            while table.review is not None and not table.game.done():
                table.next_hand()
            return table
        # A revision counts a human move, a win acknowledgement, or a switch.
        switches = data.get('policy_changes', [])
        end = len(data['picks']) + data['acknowledged'] + len(switches)
        for revision in range(end):
            n = len(table.policy_changes)
            if n < len(switches) and switches[n]['revision'] == revision:
                table.switch_policy(switches[n]['policy'])
            elif table.review is not None:
                table.next_hand()
            else:
                table.choose(data['picks'][len(table.picks)])
        if table.revision != end or table.policy != data['policy'] or table.policy_changes != switches:
            raise ValueError('Saved model history could not be restored.')
        return table

    def finished_replay(self):
        if not self.game.done():
            raise ValueError('Finish the match to open its replay.')
        # Use the decisions made at the table, including the advisor in use
        # on each human turn. Only completed matches expose all four hands.
        log = self.game.mjai_log
        log[0]['names'] = ['You', 'Right AI', 'Across AI', 'Left AI']
        agents = log[0]['names'] if self.policy_changes else ['You', *([self.policy] * 3)]
        result = dict(seed=self.seed, scores=self.game.scores(), ranks=self.game.ranks(),
                      decisions=sum(map(len, self.choices.values())))
        return dict(log=log, choices=self.choices, agents=agents, result=result)

    def state(self, *, watching=False):
        if self.review is not None:
            return {**self.review, 'revision': self.revision, 'policy': self.policy}
        game = self.game
        done = game.done()
        state = dict(
            id=self.id,
            revision=self.revision,
            done=done,
            scores=game.scores(),
            ranks=game.ranks(),
            policy=self.policy,
            recent_policy=self.recent_policy.copy(),
        )
        last_hand = None
        outcomes = []
        board_events = []
        tiles_left = 70
        hand_id = 0
        draw_actor = None
        for event_id, e in enumerate(game.mjai_log):
            kind = e['type']
            if kind == 'start_kyoku':
                last_deal = e
                last_hand = f"{e['bakaze']}{e['kyoku']} · {e['honba']} honba"
                board_events = []
                hand_id = event_id
                tiles_left = 70
                draw_actor = None
            elif kind == 'tsumo':
                tiles_left -= 1
                draw_actor = e['actor']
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
                public = dict(id=event_id, actor=e['actor'], kind=kind, tile=e.get('pai'))
                if kind != 'reach':
                    draw_actor = None
                if kind == 'dahai':
                    public['tsumogiri'] = e.get('tsumogiri', False)
                if 'consumed' in e:
                    public['consumed'] = e['consumed']
                if 'target' in e:
                    public['target'] = e['target']
                board_events.append(public)
        state.update(
            outcomes=outcomes,
            recent=board_events[-8:],
            hand_id=hand_id,
            board_events=board_events,
            tiles_left=tiles_left,
            draw_actor=draw_actor,
            hand_sizes=[len(hand) for hand in game.hands],
        )
        if done or watching:
            state.update(
                wind={'E': 0, 'S': 1, 'W': 2, 'N': 3}[last_deal['bakaze']],
                number=last_deal['kyoku'],
                dealer=last_deal['oya'],
                honba=last_deal['honba'],
                sticks=0 if done else game.riichi_sticks,
                riichi=game.riichi_declared,
                indicators=[tid_to_mjai(t) for t in game.dora_indicators],
                hand=[dict(tile=tid_to_mjai(t), drawn=False) for t in sorted(game.hands[0])],
                actions=[],
            )
            return state
        raw = self.pending[0]
        d = observe(raw, trace=True, history=self.discard_history)
        state['hint'] = policy_decision(d, self.advisor.act(d))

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
                    kind=str(a.action_type).split('.')[-1].lower(),
                    tiles=[tile(t) for t in a.consume_tiles] if a.consume_tiles else [],
                    hand=ordered.index(a.tile) if a.action_type == T.Discard else None,
                )
                for a in d.legal
            ],
        )
        return state
