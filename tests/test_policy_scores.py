import unittest
from random import Random

from maj.call_policy import hand_v1
from maj.efficiency import DiscardModel, INITIAL, discard_options
from maj.environment import engine, observe, play
from maj.replay import record
from maj.table import Table


class PolicyScoreTests(unittest.TestCase):
    def test_live_hint_uses_the_model_scores_and_shanten_filter(self):
        table = Table(0, policy='hand-v1')
        hint = table.state()['hint']
        d = observe(table.pending[0])
        policy = hand_v1()
        self.assertEqual(hint['chosen'], policy.act(d))
        for i, features, _ in discard_options(d, range(len(d.legal))):
            self.assertAlmostEqual(hint['analysis']['values'][i], sum(w*f for w,f in zip(policy.weights, features)))
        for i, note in enumerate(hint['analysis']['notes']):
            if note == 'Higher shanten':
                self.assertIsNone(hint['analysis']['values'][i])
        self.assertIn('Higher shanten', hint['analysis']['notes'])

    def test_human_replay_separates_played_move_from_ai_pick(self):
        table = Table(0)
        hint = table.state()['hint']
        different = (hint['chosen']+1) % len(hint['options'])
        table.choose(different)
        for public in table.state()['recent_policy']:
            full = table.policy_history[public['event']]
            self.assertEqual(public['options'][0], full['options'][full['chosen']])
            self.assertTrue(all(o.startswith('Alternative ') for o in public['options'][1:]))
            self.assertEqual(public['analysis']['values'][0], full['analysis']['values'][full['chosen']])
            distinct = set(zip(full['options'], full['analysis']['values']))
            self.assertCountEqual(public['analysis']['values'], [v for _, v in distinct])
        policy = hand_v1()
        while not table.game.done():
            if table.review:
                table.next_hand()
            else:
                table.choose(policy.act(observe(table.pending[0])))
        choices = table.finished_replay()['choices']
        first = choices[min(choices)][0]
        self.assertEqual(first['chosen'], different)
        self.assertEqual(first['analysis']['recommendation'], hint['chosen'])
        self.assertEqual(first['analysis']['values'], hint['analysis']['values'])
        decisions = [d for group in choices.values() for d in group]
        wins = [d for d in decisions if d['options'][d['chosen']] in ('ron','tsumo')]
        self.assertTrue(wins)
        self.assertTrue(all(all(v is None for v in d['analysis']['values']) for d in wins))
        calls = [d for d in decisions if d['analysis']['metric']=='Shanten gain']
        self.assertTrue(calls)
        for d in calls:
            self.assertEqual(d['analysis']['values'][d['chosen']], max(v for v in d['analysis']['values'] if v is not None))

    def test_recording_does_not_sample_a_second_time(self):
        def lineup():
            return [DiscardModel(INITIAL, Random(5)), *(hand_v1() for _ in range(3))]
        played, recorded = lineup(), lineup()
        expected = play(11, played)
        self.assertEqual(record(11, recorded)['result'], expected)
        self.assertEqual(played[0].gradient, recorded[0].gradient)
        self.assertEqual(played[0].rng.getstate(), recorded[0].rng.getstate())
