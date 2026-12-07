import unittest
from dataclasses import replace
from riichienv import Action, ActionType, parse_hand
from maj.environment import engine, observe
from maj.efficiency import DiscardModel, INITIAL, Ukeire, discard_options, dora_kind, unseen_counts


class EfficiencyTests(unittest.TestCase):
    def fixture(self):
        hand, _ = parse_hand('123456m789p246s55z')
        d = observe(engine(1).reset(seed=1)[0])
        return replace(
            d,
            hand=tuple(hand),
            drawn_tile=next(t for t in hand if t // 4 == 23),
            discards=((80, 81), (82,), (83,), ()),
            indicators=(),
            legal=tuple(Action(ActionType.Discard, t) for t in hand),
        )

    def test_dead_wait(self):
        d = self.fixture()
        for policy in (Ukeire(), DiscardModel(INITIAL)):
            self.assertEqual(d.legal[policy.act(d)].tile // 4, 19)  # discard 2s to wait on 5s

    def test_pon_from_river_counted_once(self):
        d = replace(self.fixture(), discards=((108,), (), (), ()), meld_tiles=(108, 109, 110))
        self.assertEqual(unseen_counts(d)[27], 1)

    def test_indicator_cycles(self):
        self.assertEqual([dora_kind(t) for t in (32, 68, 104, 120, 132)], [0, 9, 18, 27, 31])

    def test_safety_is_per_opponent(self):
        d = self.fixture()
        tile = d.drawn_tile
        d = replace(d, riichi=(False, True, True, False), discards=((), (tile + 1,), (), ()))
        f = next(
            f for i, f, _ in discard_options(d, range(len(d.legal))) if d.legal[i].tile == tile
        )
        self.assertEqual(f[5], 1)

    def test_push_fold_selects_safe_equal_distance_tile_in_seed_42_example(self):
        from maj.efficiency import PushFold

        # South 3 from the old replay, initial seat 4 has declared riichi.
        hand, _ = parse_hand('1224p22278s33335z')
        safe_copy = next(t for t in hand if t // 4 == 9) + 1
        d = replace(
            self.fixture(),
            hand=tuple(hand),
            dealer=2,
            round_wind=1,
            hand_index=2,
            drawn_tile=next(t for t in hand if t // 4 == 24),
            discards=((), (), (), (safe_copy,)),
            riichi=(False, False, False, True),
            legal=tuple(Action(ActionType.Discard, t) for t in hand),
        )
        chosen = PushFold(0.18, 2).act(d)
        self.assertEqual(d.legal[chosen].tile // 4, 9)
