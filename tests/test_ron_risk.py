from dataclasses import replace
import unittest

from riichienv import ActionType as T, calculate_shanten

from maj.call_policy import MATCH_POLICIES
from maj.environment import DiscardHistory, engine, observe
from maj.replay import policy_decision, public_policy_decision
from maj.ron_risk import RonRisk, SAFE, tile_evidence, trained_predictor
from maj.table import Table
from scripts.train_ron_predictor import ron_claimants
from tests.test_ranked_boundaries import dealer_wait_wall, move
from tests.test_settlement import triple_ron_wall


class RonRiskTests(unittest.TestCase):
    def test_hidden_wait_changes_labels_but_not_predictions(self):
        wall = triple_ron_wall()
        model = trained_predictor('ron_predictor_v2.json')
        predictions = []
        targets = []
        for swap in (False, True):
            if swap:
                wall[49], wall[53] = wall[53], wall[49]
            game = engine()
            raw = game.reset(wall=wall, seed=8)[0]
            before = game.mjai_log
            target = move(raw, T.Discard, 108)
            targets.append(ron_claimants(game, 0, target))
            self.assertEqual(before, game.mjai_log)
            self.assertEqual(ron_claimants(game, 0, target), targets[-1])
            d = observe(raw)
            predictions.append(model.predict(d, range(34)))
        self.assertEqual(targets, [{1, 2, 3}, {2, 3}])
        self.assertEqual(predictions[0], predictions[1])

    def test_furiten_and_public_safety_at_actual_turns(self):
        for riichi in (False, True):
            game = engine()
            history = DiscardHistory()
            pending = game.reset(wall=dealer_wait_wall([108, 44, 56, 112, 120, 57]), seed=7)

            def step(moves):
                nonlocal pending
                history.record(pending, moves)
                pending = game.step(moves)

            def draw_discard(seat):
                raw = pending[seat]
                step({seat: move(raw, T.Discard, raw.drawn_tile)})
                if pending and all(
                    any(a.action_type == T.Pass for a in o.legal_actions()) for o in pending.values()
                ):
                    step({s: move(o, T.Pass) for s, o in pending.items()})

            if riichi:
                step({0: move(pending[0], T.Riichi)})
            draw_discard(0)
            self.assertIn(0, ron_claimants(game, 1, move(pending[1], T.Discard, 44)))
            draw_discard(1)  # Dealer declines ron on 3p.
            self.assertNotIn(0, ron_claimants(game, 2, move(pending[2], T.Discard, 56)))
            d = observe(pending[2], history=history)
            path = tile_evidence(d, [11])[11][0]
            self.assertEqual(path == SAFE, riichi)
            for seat in (2, 3, 0):
                draw_discard(seat)
            self.assertEqual(0 in ron_claimants(game, 1, move(pending[1], T.Discard, 57)), not riichi)
            if riichi:
                d = observe(pending[1], history=history)
                self.assertEqual(tile_evidence(d, [11, 14])[11][0], SAFE)
                self.assertEqual(tile_evidence(d, [11, 14])[14][0], SAFE)
                self.assertEqual(history.masks(engine().reset(seed=1, honba=1)[0]), (0, 0, 0, 0))

    def test_safe_against_one_seat_leaves_other_seats_live(self):
        d = observe(engine().reset(seed=1)[0])
        d = replace(d, discards=((), (16,), (), ()), riichi=(False, True, False, False))
        model = RonRisk({1: 0.1}, 2)
        self.assertEqual(tile_evidence(d, [4])[4][0], SAFE)
        self.assertAlmostEqual(model.predict(d, [4])[4], 1 - 0.9**2)
        d = replace(d, discards=((), (16,), (17,), (18,)))
        self.assertEqual(model.predict(d, [4]), {4: 0.0})

    def test_risk_is_a_policy_feature_and_a_separate_display_value(self):
        policy_id = 'ron-risk'
        policy = MATCH_POLICIES[policy_id]()
        ctrl = MATCH_POLICIES['value-defensive']()
        raw = engine(16).reset(seed=16)[0]
        d, original = observe(raw, trace=True), observe(raw, trace=True)
        normal = [i for i, a in enumerate(d.legal) if a.action_type == T.Discard]
        best = min(calculate_shanten([t for t in d.hand if t != d.legal[i].tile]) for i in normal)
        pick = policy.act(d)
        ctrl.act(original)
        output = policy_decision(d, pick)
        risk = output['analysis']['ron_risk']
        chances = policy.ron_model.predict(d, {d.legal[i].tile // 4 for i in normal})
        cost, extra = policy.weights[-2:]
        for i in normal:
            self.assertEqual(risk[i], chances[d.legal[i].tile // 4])
            rep = d.trace.equivalent.get(i, i)
            self.assertAlmostEqual(
                d.trace.scores[rep] - original.trace.scores[rep],
                (cost + (extra if best >= 2 else 0)) * risk[i],
            )
        self.assertAlmostEqual(sum(output['analysis']['probabilities']), 1.0)
        self.assertNotIn('ron_risk', public_policy_decision(output)['analysis'])
        table = Table(16)
        original_moves = table.state()['actions']
        table.switch_policy(policy_id)
        state = table.state()
        self.assertEqual(state['actions'], original_moves)
        self.assertEqual(state['hint']['analysis']['ron_risk'], risk)

    def test_winning_turn_keeps_the_win_and_exposes_alternative_discard_risks(self):
        raw = engine().reset(wall=dealer_wait_wall([44]), seed=8)[0]
        d = observe(raw, trace=True)
        selected = MATCH_POLICIES['ron-risk']().act(d)
        self.assertEqual(d.legal[selected].action_type, T.Tsumo)
        risk = policy_decision(d, selected)['analysis']['ron_risk']
        for action, p in zip(d.legal, risk):
            self.assertEqual(p is not None, action.action_type == T.Discard)
