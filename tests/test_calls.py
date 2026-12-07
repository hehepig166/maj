import unittest
from riichienv import Action, ActionType as T, parse_hand
from maj.call_policy import CallPolicy, champion, MATCH_POLICIES
from maj.environment import engine, observe, run_match
from maj.agents import Shanten
from maj.efficiency import INITIAL
from dataclasses import replace
from types import SimpleNamespace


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
                SimpleNamespace(action_type=T.Pon, tile=called, consume_tiles=pair),
                SimpleNamespace(action_type=T.Pass),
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
