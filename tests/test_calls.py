import unittest
from riichienv import ActionType as T, parse_hand
from maj.call_policy import CallPolicy, champion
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
