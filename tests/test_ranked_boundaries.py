"""Published-rule examples using fixed deals and the normal action interface."""
import random
import unittest

from riichienv import ActionType as T, parse_hand
from maj.environment import engine


def dealer_wait_wall(draws):
    """Dealer starts in pinfu tenpai on 3p/6p. Tile IDs specify successive draws."""
    hand, _ = parse_hand("123456m45p55789s")
    wall = [None] * 136
    slots = [0, 1, 2, 3, 16, 17, 18, 19, 32, 33, 34, 35, 48]
    for slot, tile in zip(slots, hand, strict=True):
        wall[slot] = tile
    wall[52:52 + len(draws)] = draws
    reserved = set(hand + draws)
    assert len(reserved) == len(hand) + len(draws)
    rest = list(sorted(set(range(136)) - reserved))
    random.Random(20).shuffle(rest)
    spare = iter(rest)
    return [next(spare) if t is None else t for t in wall]


def move(obs, kind, tile=None):
    return next(a for a in obs.legal_actions()
                if a.action_type == kind and (tile is None or a.tile == tile))


def pass_claims(game, pending):
    if pending and all(any(a.action_type == T.Pass for a in o.legal_actions())
                       for o in pending.values()):
        return game.step({s: move(o, T.Pass) for s, o in pending.items()})
    return pending


def discard_draw(game, pending, seat):
    obs = pending[seat]
    return game.step({seat: move(obs, T.Discard, obs.drawn_tile)})


class RankedBoundaries(unittest.TestCase):
    def test_furiten_after_passing_ron(self):
        for riichi in (False, True):
            with self.subTest(riichi=riichi):
                game = engine()
                # Opening discard, two winning tiles before the next own draw,
                # then another 6p after the dealer draws and discards North.
                wall = dealer_wait_wall([108, 44, 56, 112, 120, 57])
                p = game.reset(wall=wall, seed=7)
                if riichi:
                    p = game.step({0: move(p[0], T.Riichi)})
                p = pass_claims(game, discard_draw(game, p, 0))
                p = discard_draw(game, p, 1)
                self.assertIn(T.Ron, [a.action_type for a in p[0].legal_actions()])
                p = pass_claims(game, p)
                p = discard_draw(game, p, 2)
                self.assertFalse(0 in p and any(a.action_type == T.Ron for a in p[0].legal_actions()))
                p = pass_claims(game, p)
                p = pass_claims(game, discard_draw(game, p, 3))
                p = pass_claims(game, discard_draw(game, p, 0))
                p = discard_draw(game, p, 1)
                offered = 0 in p and any(a.action_type == T.Ron for a in p[0].legal_actions())
                self.assertEqual(offered, not riichi)

    def test_south_four_dealer_tenpai_threshold(self):
        for end_score, finished in [(29900, False), (30000, True)]:
            with self.subTest(end_score=end_score):
                game = engine()
                dealer_start = end_score - 3000
                p = game.reset(oya=3, round_wind=1, wall=dealer_wait_wall([108]), seed=7,
                               scores=[25000, 25000, 50000-dealer_start, dealer_start])
                while not game.done() and not any(e['type'] == 'ryukyoku' for e in game.mjai_log):
                    moves = {}
                    for s, o in p.items():
                        if any(a.action_type == T.Pass for a in o.legal_actions()):
                            moves[s] = move(o, T.Pass)
                        else:
                            moves[s] = move(o, T.Discard, o.drawn_tile)
                    p = game.step(moves)
                self.assertEqual(game.scores()[3], end_score)
                self.assertEqual(game.done(), finished)
                if not finished:
                    self.assertEqual((game.round_wind, game.oya, game.honba), (1, 3, 1))

    def test_own_discard_blocks_other_wait_but_allows_tsumo(self):
        game = engine()
        # The dealer discards a winning 3p. Seat 1 then discards a winning 6p.
        p = game.reset(wall=dealer_wait_wall([44, 56, 112, 120, 57]), seed=7)
        p = pass_claims(game, discard_draw(game, p, 0))
        p = discard_draw(game, p, 1)
        self.assertFalse(0 in p and any(a.action_type == T.Ron for a in p[0].legal_actions()))
        p = pass_claims(game, p)
        for seat in (2, 3):
            p = pass_claims(game, discard_draw(game, p, seat))
        self.assertIn(T.Tsumo, [a.action_type for a in p[0].legal_actions()])

    def test_south_four_dealer_win_threshold(self):
        for end_score, finished in [(29900, False), (30000, True)]:
            with self.subTest(end_score=end_score):
                game = engine()
                # Closed pinfu, dealer ron, 1 han 30 fu for 1,500.
                dealer_start = end_score - 1500
                p = game.reset(oya=3, round_wind=1, wall=dealer_wait_wall([108, 44]), seed=7,
                               scores=[25000, 25000, 50000-dealer_start, dealer_start])
                p = pass_claims(game, discard_draw(game, p, 3))
                p = discard_draw(game, p, 0)
                game.step({s: move(o, T.Ron if s == 3 else T.Pass) for s, o in p.items()})
                self.assertEqual(game.scores()[3], end_score)
                self.assertEqual(game.done(), finished)
                if not finished:
                    self.assertEqual((game.round_wind, game.oya, game.honba), (1, 3, 1))
