import tempfile
import unittest
from pathlib import Path
from maj.call_policy import champion
from maj.environment import observe, play
from maj.table import Table


class TableTests(unittest.TestCase):
    def test_human_pause_private_view_and_restore(self):
        self.assertEqual(Table(42).policy, 'hand-v1')
        table = Table(42, policy='calls-v2')
        state = table.state()
        self.assertEqual(state, table.state())
        with self.assertRaises(ValueError):
            table.finished_replay()
        self.assertEqual(state['tiles_left'], 69)
        self.assertEqual(len(state['hand']), 14)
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

    def test_ai_delay_shows_each_board_before_the_move(self):
        table = Table(0, policy='hand-v1')
        frames = []
        table.choose(0, ai_frames=frames)
        boards = [f['board_events'] for f in frames]
        self.assertEqual([[e['actor'] for e in b] for b in boards], [[0], [0, 1], [0, 1, 2]])
        for frame in frames:
            self.assertEqual(len(frame['hand']), 13)
            self.assertEqual(frame['actions'], [])
            self.assertNotIn('hands', frame)
        current = table.state()
        self.assertEqual([e['actor'] for e in current['board_events']], [0, 1, 2, 3])
        self.assertEqual(len(current['hand']), 14)

    def test_complete_human_driven_match(self):
        table = Table(17, policy='calls-v2')
        policy = champion()
        while not table.game.done():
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
