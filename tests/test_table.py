import json
import tempfile
import unittest
from pathlib import Path
from riichienv import ActionType
from maj.call_policy import MATCH_POLICIES, champion, hand_v1
from maj.environment import observe, play
from maj.table import Table
from tests.test_settlement import triple_ron_wall


class TableTests(unittest.TestCase):
    def test_human_pause_private_view_and_restore(self):
        self.assertEqual(Table(42).policy, 'value-context')
        table = Table(42, policy='calls-v2')
        state = table.state()
        self.assertEqual(state, table.state())
        with self.assertRaises(ValueError):
            table.finished_replay()
        self.assertEqual(state['tiles_left'], 69)
        self.assertEqual(len(state['hand']), 14)
        self.assertEqual(state['hand_sizes'], [14, 13, 13, 13])
        self.assertEqual(state['draw_actor'], 0)
        self.assertNotIn('seed', state)
        self.assertNotIn('log', state)
        self.assertNotIn('hands', state)
        with self.assertRaises(ValueError):
            table.choose(-1)
        self.assertEqual(state, table.state())
        for _ in range(8):
            table.choose(champion().act(observe(table.pending[0])))
        self.assertGreater(sum(map(len, table.state()['rivers'])), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'table.json'
            table.save(path)
            restored = Table.load(path)
            self.assertEqual(restored.state(), table.state())

    def test_tournament_model_selection_and_restore(self):
        table = Table(42, policy='wait-value')
        before = table.state()
        names = [f'rl-{arm}{rep}' for arm in 'abc' for rep in range(3)]
        weights = set()
        self.assertEqual([name for name in MATCH_POLICIES if name.startswith('rl-')], names)
        for name in names:
            table.switch_policy(name)
            weights.add(table.advisor.weights)
            self.assertTrue(all(p.weights == table.advisor.weights for p in table.agents[1:]))
            after = table.state()
            for key in ('id', 'hand', 'scores', 'actions', 'board_events'):
                self.assertEqual(before[key], after[key])
            self.assertEqual(after['policy'], name)
        self.assertEqual(len(weights), 9)
        table.choose(0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'table.json'
            table.save(path)
            restored = Table.load(path)
            self.assertEqual(restored.policy, 'rl-c2')
            self.assertEqual(restored.advisor.weights, table.advisor.weights)
            self.assertEqual(restored.game.mjai_log, table.game.mjai_log)

    def test_switch_preserves_turn_and_historical_model_scores(self):
        table = Table(0, policy='hand-v1')
        table.choose(0)
        before = table.state()
        original_choices = {step: group.copy() for step, group in table.choices.items()}
        table.switch_policy('retreat-context')
        changed = table.state()
        for key in ('id', 'hand_id', 'hand', 'actions', 'board_events', 'scores', 'recent_policy'):
            self.assertEqual(changed[key], before[key])
        self.assertEqual(changed['revision'], before['revision'] + 1)
        self.assertEqual(changed['policy'], 'retreat-context')
        self.assertEqual(changed['hint']['analysis']['temperature'],
                         MATCH_POLICIES['retreat-context']().temperature)
        table.switch_policy('retreat-context')
        self.assertEqual(table.revision, changed['revision'])
        while not table.review:
            table.choose(table.state()['hint']['chosen'])
        table.switch_policy('retreat-expert')
        self.assertEqual(table.state()['policy'], 'retreat-expert')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'match.json'
            table.save(path)
            restored = Table.load(path)
        self.assertEqual(restored.state(), table.state())
        self.assertEqual(restored.choices, table.choices)
        restored.next_hand()
        while not restored.game.done():
            if restored.review is not None:
                restored.next_hand()
            else:
                restored.choose(restored.state()['hint']['chosen'])
        replay = restored.finished_replay()
        for step, group in original_choices.items():
            self.assertEqual(replay['choices'][step][:len(group)], group)
        self.assertEqual({d['policy'] for ds in replay['choices'].values() for d in ds},
                         {'hand-v1','retreat-context','retreat-expert'})
        self.assertEqual(replay['result']['scores'], restored.game.scores())

    def test_ai_delay_shows_each_board_before_the_move(self):
        table = Table(0, policy='hand-v1')
        frames = []
        table.choose(0, ai_frames=frames)
        boards = [f['board_events'] for f in frames]
        self.assertEqual([[e['actor'] for e in b] for b in boards], [[0], [0, 1], [0, 1, 2]])
        for actor, frame in enumerate(frames, 1):
            self.assertEqual(frame['draw_actor'], actor)
            self.assertEqual(frame['hand_sizes'][actor], 14)
            self.assertEqual(len(frame['hand']), 13)
            self.assertEqual(frame['actions'], [])
            self.assertNotIn('hands', frame)
        current = table.state()
        self.assertEqual([e['actor'] for e in current['board_events']], [0, 1, 2, 3])
        self.assertEqual(len(current['hand']), 14)

    def test_complete_human_driven_match(self):
        table = Table(17, policy='calls-v2')
        policy = champion()
        while table.review or not table.game.done():
            if table.review:
                table.next_hand()
            else:
                table.choose(policy.act(observe(table.pending[0])))
        state = table.state()
        expected = play(17, [champion() for _ in range(4)])
        self.assertTrue(state['done'])
        self.assertEqual(state['scores'], expected['scores'])
        self.assertEqual(state['ranks'], expected['ranks'])
        self.assertTrue(state['outcomes'])
        replay = table.finished_replay()
        self.assertEqual(replay['result']['scores'], state['scores'])
        self.assertEqual(replay['result']['ranks'], state['ranks'])
        self.assertEqual(replay['agents'][0], 'You')
        self.assertTrue(all(e['kind'] != 'tsumo' for e in state['board_events']))
        with self.assertRaises(ValueError):
            table.choose(0)

    def test_wins_wait_through_refresh_and_resume_the_same_match(self):
        table = Table(0, policy='hand-v1')
        policy = hand_v1()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'table.json'
            for actor, target, tile, melds in [(0, 3, '5s', []), (2, 2, '4m', [['4s','5s','6s']])]:
                frames = []
                while not table.review:
                    decision = observe(table.pending[0])
                    table.choose(policy.act(decision), ai_frames=frames)
                review = table.state()
                self.assertEqual(review['actions'], [])
                self.assertEqual(review['number'], 1)
                self.assertTrue(all('winners' not in f and f['hand_id'] == review['hand_id'] for f in frames))
                win, = review['winners']
                self.assertEqual((win['actor'], win['target'], win['tile'], win['melds']),
                                 (actor, target, tile, melds))
                han, fu, yaku, points = (4, 25, 'Chiitoitsu', 9600) if actor == 0 else (3, 30, 'Tanyao', 4300)
                self.assertEqual((win['han'], win['fu']), (han, fu))
                self.assertIn(yaku, win['yaku'])
                self.assertEqual(-sum(min(n, 0) for n in win['deltas']), points)
                self.assertEqual(len(win['concealed']) + 1 + 3*len(melds), 14)
                self.assertNotIn('hands', review)
                self.assertEqual(review['scores'], table.game.scores())
                with self.assertRaises(ValueError):
                    table.choose(0)
                table.save(path)
                table = Table.load(path)
                self.assertEqual(table.state(), review)
                table.next_hand()
                self.assertGreater(table.state()['hand_id'], review['hand_id'])
                self.assertEqual(table.revision, review['revision'] + 1)
                with self.assertRaises(ValueError):
                    table.next_hand()
                legacy = json.loads(path.read_text())
                legacy['version'] = 1
                del legacy['acknowledged']
                path.write_text(json.dumps(legacy))
                self.assertEqual(Table.load(path).state(), table.state())

    def test_final_triple_ron_reveals_all_winners_before_standings(self):
        table = Table(8)
        table.pending = table.game.reset(wall=triple_ron_wall(), seed=8, honba=1, kyotaku=1,
                                         scores=[24000, 25000, 25000, 25000])
        index = next(i for i, a in enumerate(table.pending[0].legal_actions())
                     if a.action_type == ActionType.Discard and a.tile == 108)
        table.choose(index)
        state = table.state()
        self.assertTrue(state['done'])
        self.assertEqual(state['scores'], [-300, 34300, 33000, 33000])
        self.assertEqual([(w['actor'], w['target'], w['tile']) for w in state['winners']],
                         [(1, 0, 'E'), (2, 0, 'E'), (3, 0, 'E')])
        for win in state['winners']:
            self.assertEqual((win['han'], win['fu']), (4, 50))
            self.assertIn('Honitsu', win['yaku'])
            self.assertEqual(len(win['concealed']), 13)
            self.assertIn('E', win['concealed'])
        table.next_hand()
        self.assertTrue(table.state()['done'])
        self.assertNotIn('winners', table.state())
