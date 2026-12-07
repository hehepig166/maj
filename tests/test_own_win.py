from dataclasses import replace
import unittest

from riichienv import ActionType as T, Conditions, HandEvaluator, parse_hand

from maj.call_policy import MATCH_POLICIES
from maj.environment import DiscardHistory, engine, observe
from maj.hand_value import wait_profile
from maj.own_win import context, trained_forecast, yaku_route
from tests.test_hand_value import position
from tests.test_ranked_boundaries import dealer_wait_wall, move


class OwnWinTests(unittest.TestCase):
    def test_named_yaku_reach_the_actual_payout_calculator(self):
        for spec, kind, name in [
            ('112233m456p78s55z', 23, 'Iipeiko'),
            ('123m123p12s789s55z', 20, 'Sanshoku Doujun'),
            ('123p12s789s55z(123m)', 20, 'Sanshoku Doujun'),
            ('123456789m1112z', 28, 'Honitsu'),
            ('1122334455667m', 6, 'Chinitsu'),
            ('19m19p19s1234567z', 0, 'Kokushi Musou 13-men'),
            ('123m11p55566677z', 33, 'Dai Sangen'),
        ]:
            with self.subTest(name=name):
                d, cut, known = position(spec)
                hand = list(d.hand)
                hand.remove(cut)
                win_tile = next(t for t in range(4 * kind, 4 * kind + 4) if t not in known)
                paid = HandEvaluator(hand, list(d.hand_melds)).calc(win_tile, [], Conditions())
                self.assertIn(name, [y.name_en for y in paid.yaku_list()])
                evaluator = HandEvaluator(hand, list(d.hand_melds))
                if cut // 4 in evaluator.get_waits():
                    self.assertEqual(wait_profile(d, cut, known, False).ron_points, 0)
                    cut = next(
                        t for t in range(136) if t not in known and t // 4 not in evaluator.get_waits()
                    )
                    d = replace(d, hand=tuple([*hand, cut]))
                    known = set(d.hand).union(d.meld_tiles)
                self.assertGreater(wait_profile(d, cut, known, False).ron_points, 0)
        d, cut, known = position('123m456p78s55z(123m)')
        self.assertEqual(wait_profile(d, cut, known, False).ron_copies, 0)

    def test_only_available_legal_wins_count(self):
        d, cut, known = position('45m123p456s11z(k7777z)')
        w = wait_profile(d, cut, known, False)
        self.assertEqual((w.ron_copies, w.tsumo_copies), (8, 8))
        d = replace(d, discards=((8,), (), (), ()))
        w = wait_profile(d, cut, known | {8}, False)
        self.assertTrue(w.furiten)
        self.assertEqual((w.ron_copies, w.tsumo_copies), (0, 7))
        pred = trained_forecast()
        self.assertEqual(pred.predict(context(d, w, False))[0], 0.0)
        dead = wait_profile(d, cut, known | set(range(8, 12)) | set(range(20, 24)), False)
        self.assertEqual(pred.predict(context(d, dead, False)), (0.0, 0.0))

    def test_passing_ron_in_riichi_only_affects_own_forecast(self):
        game = engine()
        p = game.reset(wall=dealer_wait_wall([108, 44, 56, 112, 120, 57]), seed=7)
        tracker = DiscardHistory()

        def step(actions):
            nonlocal p
            tracker.record(p, actions)
            p = game.step(actions)

        def discard(seat):
            step({seat: move(p[seat], T.Discard, p[seat].drawn_tile)})

        def passed():
            if p and all(any(a.action_type == T.Pass for a in o.legal_actions()) for o in p.values()):
                step({s: move(o, T.Pass) for s, o in p.items()})

        step({0: move(p[0], T.Riichi)})
        discard(0)
        passed()
        discard(1)
        self.assertIn(T.Ron, [a.action_type for a in p[0].legal_actions()])
        passed()
        self.assertFalse(observe(p[2], history=tracker).passed_ron_after_riichi)
        for s in (2, 3):
            discard(s)
            passed()
        d = observe(p[0], history=tracker)
        self.assertTrue(d.passed_ron_after_riichi)
        known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
        w = wait_profile(d, d.drawn_tile, known, True)
        self.assertEqual(w.ron_copies, 0)
        self.assertGreater(w.tsumo_copies, 0)
        other = game.reset(wall=dealer_wait_wall([108]), seed=7, honba=1)
        self.assertFalse(observe(other[0], history=tracker).passed_ron_after_riichi)

    def test_pattern_routes_respect_melds_and_available_tiles(self):
        def route(spec, exhausted=()):
            hand, melds = parse_hand(spec)
            sets = tuple(tuple(sorted(t // 4 for t in m.tiles)) for m in melds)
            counts = [sum(t // 4 == k for t in hand) for k in range(34)]
            unseen = [
                0 if k in exhausted else 4 - n - sum(m.count(k) for m in sets)
                for k, n in enumerate(counts)
            ]
            return yaku_route(counts, sets, unseen, not any(m.opened for m in melds))

        self.assertEqual(route('112233m47p159s36z')[1], 'iipeikou')
        self.assertNotEqual(route('123m47p159s36z(123m)')[1], 'iipeikou')
        self.assertEqual(route('123p12s789s55z(123m)')[1], 'sanshoku doujun')
        self.assertNotEqual(route('123p12s789s55z(123m)', [20])[1], 'sanshoku doujun')
        self.assertEqual(route('123m11p55566677z')[1], 'daisangen')
        self.assertEqual(route('19m19p19s1234567z')[1], 'kokushi musou')

    def test_reach_and_dama_expose_different_forecasts_without_hidden_hands(self):
        policy = MATCH_POLICIES['wait-value']()
        raw = engine().reset(wall=dealer_wait_wall([108]), seed=7)[0]
        d = observe(raw, trace=True)
        policy.act(d)
        riichi = next(i for i, a in enumerate(d.legal) if a.action_type == T.Riichi)
        self.assertIn('win on locked wait', d.trace.notes[riichi])
        self.assertTrue(any('unseen ron/tsumo copies' in n for n in d.trace.notes.values()))

    def test_future_cost_applies_only_to_late_all_furiten_declarations(self):
        from maj.environment import PolicyTrace

        policy = MATCH_POLICIES['wait-value']()
        unadjusted = MATCH_POLICIES['wait-value']()
        unadjusted.late_furiten_risk = 0.0
        d = observe(engine().reset(wall=dealer_wait_wall([108]), seed=7)[0])
        reach = next(i for i, a in enumerate(d.legal) if a.action_type == T.Riichi)
        for river, penalized in [
            ((44,), False),
            ((4, 16, 25, 30, 64, 81, 99, 123), False),
            ((44, 16, 25, 30, 64, 81, 99, 123), True),
        ]:
            new = replace(d, trace=PolicyTrace(), discards=(river, (), (), ()))
            old = replace(new, trace=PolicyTrace())
            policy.act(new)
            unadjusted.act(old)
            for i, score in old.trace.scores.items():
                expected = -10 * policy.late_furiten_risk if i == reach and penalized else 0.0
                self.assertAlmostEqual(new.trace.scores[i] - score, expected)
