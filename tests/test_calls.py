import unittest
from riichienv import Action, ActionType as T, parse_hand
from maj.call_policy import CallPolicy, champion, MATCH_POLICIES
from maj.environment import PolicyTrace, engine, observe, run_match
from maj.replay import policy_decision, public_policy_decision
from maj.agents import Shanten
from maj.efficiency import INITIAL
from dataclasses import replace


class CallTests(unittest.TestCase):
    def offer(self, hand, kind):
        tiles, _ = parse_hand(hand)
        pair = [t for t in tiles if t // 4 == kind][:2]
        called = next(t for t in range(4 * kind, 4 * kind + 4) if t not in tiles)
        return replace(
            observe(engine().reset(seed=4)[0]),
            hand=tuple(tiles),
            seat=0,
            dealer=0,
            legal=(
                Action(T.Pon, called, pair), Action(T.Pass),
            ),
        )

    def test_value_pon_and_nonvalue_honor(self):
        p = CallPolicy(INITIAL, False, 0)
        self.assertEqual(p.act(self.offer('1234m456p789s155z', 31)), 0)
        self.assertEqual(p.act(self.offer('1234m456p789s133z', 29)), 1)

    def test_calls_and_tsumo_resolve(self):
        g = engine(7)
        run_match(g, 7, [champion() for _ in range(4)])
        self.assertTrue(any(e['type'] == 'pon' for e in g.mjai_log))
        self.assertTrue(any(e['type'] == 'hora' for e in g.mjai_log))
        self.assertEqual(sum(g.scores()), 100000)

    def test_chi_direction_uses_the_next_legal_discard(self):
        hand, melds = parse_hand('2346m45568p3s(p555z)')
        consumed = lambda kinds: [next(t for t in hand if t // 4 == k) for k in kinds]
        seven = 15 * 4
        actions = (Action(T.Chi, seven, consumed((13,14))), Action(T.Chi, seven, consumed((14,16))), Action(T.Pass))
        meld = tuple(melds[0].tiles)
        d = replace(observe(engine().reset(seed=4)[0], trace=True), hand=tuple(hand),
                    discards=((), (), (), (seven,)), own_melds=(meld,), hand_melds=tuple(melds),
                    meld_tiles=meld, indicators=(44,), drawn_tile=None, legal=actions)
        self.assertEqual(MATCH_POLICIES['value-context']().act(d), 0)
        self.assertEqual(MATCH_POLICIES['value-calls']().act(d), 1)
        self.assertGreater(d.trace.scores[1], d.trace.scores[0])
        trace = policy_decision(d, 1)['analysis']
        self.assertEqual(trace['share_source'], 'heuristic')
        self.assertTrue(0 < trace['probabilities'][0] < trace['probabilities'][1])
        self.assertEqual(trace['probabilities'][2], 0.)
        self.assertAlmostEqual(sum(trace['probabilities']), 1.)

    def test_rejected_pon_displays_rule_pass_even_if_the_human_calls(self):
        d = replace(self.offer('1234m456p789s133z', 29), trace=PolicyTrace())
        d.trace.recommendation = MATCH_POLICIES['value-defensive']().act(d)
        self.assertEqual(d.trace.recommendation, 1)
        decision = policy_decision(d, 0)
        analysis = decision['analysis']
        self.assertEqual(analysis['share_source'], 'rule')
        self.assertEqual(analysis['probabilities'], [0., 1.])
        self.assertIn('yaku', analysis['notes'][0])
        self.assertIn('shanten gain', analysis['notes'][0])
        public = public_policy_decision(decision)
        self.assertEqual(public['analysis']['probabilities'], [0., 1.])
        self.assertFalse(any(public['analysis']['notes']))

    def test_accepted_pon_uses_one_mass_for_equivalent_copies(self):
        d = self.offer('1234m456p789s155z', 31)
        pon, skip = d.legal
        d = replace(d, legal=(pon, pon, skip), trace=PolicyTrace())
        pick = MATCH_POLICIES['value-defensive']().act(d)
        decision = policy_decision(d, pick)
        self.assertEqual(pick, 0)
        self.assertEqual(decision['analysis']['share_source'], 'heuristic')
        self.assertEqual(decision['analysis']['probabilities'], [1., 0., 0.])
        self.assertEqual(public_policy_decision(decision)['analysis']['probabilities'], [1., 0.])

    def test_kan_pass_and_priority_ron_get_rule_shares(self):
        d = self.offer('1234m456p789s155z', 31)
        tile = d.legal[0].tile
        kan = Action(T.Daiminkan, tile, [124,125,127])
        for actions, expected in (((kan, Action(T.Pass)), 1),
                                  ((kan, Action(T.Ron, tile), Action(T.Pass)), 1)):
            choice = replace(d, legal=actions, trace=PolicyTrace())
            pick = MATCH_POLICIES['value-defensive']().act(choice)
            masses = policy_decision(choice, pick)['analysis']['probabilities']
            self.assertEqual(pick, expected)
            self.assertEqual(masses[pick], 1.)
            self.assertEqual(sum(masses), 1.)
