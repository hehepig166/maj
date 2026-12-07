import unittest

from maj.call_policy import MATCH_POLICIES
from maj.full_discard import VALUE_FEATURES
from scripts.fit_deal_in_penalty import DANGER, SURCHARGE, count_outcomes, summarize


class DealInPenaltyTests(unittest.TestCase):
    def test_only_payers_ron_losses_are_surcharged(self):
        # A multi-ron includes a riichi stick for the first winner. Only the
        # discarder's actual payments count. A later tsumo and deposit cost no extra.
        events = [
            {'type': 'start_kyoku'},
            {'type': 'reach_accepted', 'actor': 0},
            {'type': 'hora', 'actor': 2, 'target': 0, 'deltas': [-8000, 0, 9000, 0]},
            {'type': 'hora', 'actor': 3, 'target': 0, 'deltas': [-2000, 0, 0, 2000]},
            {'type': 'start_kyoku'},
            {'type': 'hora', 'actor': 1, 'target': 1, 'deltas': [-2000, 4000, -1000, -1000]},
            {'type': 'start_kyoku'},
            {'type': 'ryukyoku'},
        ]
        payer = count_outcomes(events, 0)
        self.assertEqual(payer, dict(hands=3, wins=0, deal_ins=1, paid=10000))
        self.assertEqual(count_outcomes(events, 1), dict(hands=3, wins=1, deal_ins=0, paid=0))
        row = dict(**payer, points=12000, place=4)
        metric = summarize([{'cells': {'1.0': [row]}}], 1.)
        self.assertEqual(metric['objective'], 12000 - SURCHARGE*10000)

    def test_playable_model_scales_only_discard_danger(self):
        old = MATCH_POLICIES['value-calls']()
        new = MATCH_POLICIES['value-defensive']()
        self.assertTrue(new.compare_chi_shapes)
        self.assertEqual(new.temperature, old.temperature)
        for name, a, b in zip(VALUE_FEATURES, old.weights, new.weights, strict=True):
            self.assertAlmostEqual(b, a * 1.25 if name in DANGER else a)
