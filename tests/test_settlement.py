import unittest

from riichienv import ActionType, calculate_score
from maj.environment import engine


def triple_ron_wall():
    """Three half-flush hands in different suits, each waiting on East."""
    wall = [None] * 136
    wall[52] = 108  # dealer draws the fourth East
    for seat in range(1, 4):
        offset = (seat - 1) * 36
        tiles = [offset + t for t in (0, 1, 2, 4, 8, 12, 16, 20, 24, 32, 33, 34)]
        slots = [16 * packet + 4 * seat + n for packet in range(3) for n in range(4)]
        for slot, tile in zip(slots, tiles):
            wall[slot] = tile
        wall[48 + seat] = 108 + seat
    rest = iter(t for t in range(136) if t not in wall)
    return [next(rest) if t is None else t for t in wall]


class SettlementTests(unittest.TestCase):
    def test_multiple_winners(self):
        game = engine()
        pending = game.reset(wall=triple_ron_wall(), seed=8, honba=1, kyotaku=1,
                             scores=[24000, 25000, 25000, 25000])
        discard = next(a for a in pending[0].legal_actions()
                       if a.action_type == ActionType.Discard and a.tile == 108)
        claims = game.step({0: discard})
        self.assertEqual(set(claims), {1, 2, 3})
        game.step({s: next(a for a in obs.legal_actions() if a.action_type == ActionType.Ron)
                   for s, obs in claims.items()})
        self.assertEqual({e['actor'] for e in game.mjai_log if e['type'] == 'hora'}, {1, 2, 3})
        self.assertEqual(game.scores(), [-300, 34300, 33000, 33000])
        self.assertTrue(game.done())
        self.assertEqual(sum(game.scores()), 100000)

    def test_limit_boundary(self):
        self.assertEqual(calculate_score(4, 30, False, False, 0).pay_ron, 7700)
        self.assertEqual(calculate_score(4, 30, True, False, 0).pay_ron, 11600)
        self.assertEqual(calculate_score(5, 30, False, False, 1).pay_ron, 8300)

    def test_zero_score_continues(self):
        game = engine()
        p = game.reset(wall=triple_ron_wall(), seed=8, scores=[24000, 25000, 25000, 26000])
        discard = next(a for a in p[0].legal_actions()
                       if a.action_type == ActionType.Discard and a.tile == 108)
        p = game.step({0: discard})
        game.step({s: next(a for a in o.legal_actions() if a.action_type == ActionType.Ron)
                   for s, o in p.items()})
        self.assertEqual(game.scores(), [0, 33000, 33000, 34000])
        self.assertFalse(game.done())
        self.assertEqual(game.oya, 1)
