import unittest
from scripts.benchmark_wait_choices import outcome, source


class WaitBenchmarkTests(unittest.TestCase):
    def test_deducts_stick_and_stops_at_next_hand(self):
        events = [
            {'type': 'reach_accepted', 'actor': 0},
            {'type': 'hora', 'actor': 1, 'target': 0},
            {'type': 'hora', 'actor': 3, 'target': 0},
            {'type': 'start_kyoku', 'scores': [16000, 30000, 25000, 29000]},
            {'type': 'hora', 'actor': 0, 'target': 0},
        ]
        result = outcome(events, [32000, 28000, 21000, 19000], [1, 2, 3, 4], 0, 25000)
        self.assertEqual(result, dict(points=-9000, ron=0, tsumo=0, deal_in=1,
                                      place=1, final_points=32000))

    def test_both_strata_and_every_tenpai_discard_have_real_branches(self):
        cases = source(700000)['cases']
        self.assertEqual({g for case in cases for g in case['groups']}, {'declaration', 'wait'})
        wait = next(case for case in cases if 'wait' in case['groups'])
        for index in wait['profiles']:
            self.assertIn(wait['roles']['discard_' + index], wait['branches'])
        declaration = next(case for case in cases if 'declaration' in case['groups'])
        declared = declaration['branches'][declaration['roles']['declare']]
        dama = declaration['branches'][declaration['roles']['dama']]
        self.assertEqual(declared['riichi_cut_id'], declaration['declaration_profiles']['release']['tile_id'])
        self.assertIn(declared['riichi_cut'], dama['action'])
        self.assertTrue(declaration['visible_exchange'])
