from dataclasses import replace
import unittest

from maj.environment import engine, observe
from maj.visible_state import CHANNELS, SCALARS, encode
from tests.test_ranked_boundaries import dealer_wait_wall


class VisibleStateTests(unittest.TestCase):
    def test_invariant_to_concealed_opponent_tiles_and_future_draws(self):
        first = dealer_wait_wall([108])
        second = first.copy()
        second[4], second[8] = second[8], second[4]
        second[60], second[63] = second[63], second[60]
        snapshots = [observe(engine().reset(wall=w, seed=7)[0]) for w in (first, second)]
        self.assertEqual(encode(snapshots[0]), encode(snapshots[1]))
        planes, scalars = encode(snapshots[0])
        self.assertEqual((len(planes), len(scalars)), (CHANNELS, SCALARS))
        self.assertTrue(all(len(row) == 34 for row in planes))

    def test_relative_seats_discard_order_red_and_meld(self):
        base = observe(engine().reset(seed=42)[0])
        d = replace(base, seat=1, discards=((), (), (16, 4, 17), ()),
                    public_melds=((), (), (), ((52, 57, 60),)))
        planes, _ = encode(d)
        self.assertEqual([planes[i][4] for i in [14,15,16,17]], [.5,1,1/24,3/24])
        self.assertEqual([planes[i][13] for i in [30,31,32]], [.25,1,.25])
        self.assertEqual(encode(base)[0][14][4], 0.)
