from dataclasses import replace
from importlib.util import find_spec
import unittest

import numpy as np
from riichienv import ActionType as T

from maj.environment import engine, observe
from maj.push_value import PushValue, wait_values
from maj.replay import policy_decision, public_policy_decision
from maj.ron_cost import estimates, evidence
from tests.test_hand_value import position
from tests.test_settlement import triple_ron_wall


class PushValueTests(unittest.TestCase):
    def test_dama_without_yaku_and_furiten(self):
        d, cut, known = position("123m46p123678s11z")
        quiet = wait_values(d, cut, known, False)
        reach = wait_values(d, cut, known, True)
        self.assertEqual(quiet[0].ron_copies, 0)
        self.assertEqual(reach[0].ron_copies, 4)
        self.assertGreater(reach[2], quiet[2])
        d = replace(d, discards=((53,), (), (), ()))
        wait, _, _, _ = wait_values(d, cut, known | {53}, True)
        self.assertTrue(wait.furiten)
        self.assertEqual(wait.ron_copies, 0)

    def test_safe_discard_stays_zero_with_network_residual(self):
        game = engine(73)
        d = observe(game.reset(seed=73)[0])
        tile = next(t for t in d.hand if sum(k // 4 == t // 4 for k in d.hand) == 1)
        i = next(
            i
            for i, a in enumerate(d.legal)
            if a.action_type == T.Discard and a.tile == tile
        )
        other = [t for t in range(tile // 4 * 4, tile // 4 * 4 + 4) if t != tile]
        d = replace(d, discards=((), *((t,) for t in other)))
        x = evidence(d, [i])
        net = dict(
            w=np.zeros((x.shape[1], 1)),
            b=np.zeros(1),
            out=np.zeros((1, 2)),
            bias=np.ones(2),
        )
        p, loss = estimates(x, dict(family="shared", nets=[net]))
        self.assertEqual((p[0], loss[0]), (0, 0))

    @unittest.skipUnless(find_spec("torch"), "training dependencies")
    def test_multi_ron_is_total_actual_loss_and_does_not_change_game(self):
        from scripts.collect_ron_cost import payment

        g = engine()
        raw = g.reset(
            wall=triple_ron_wall(),
            seed=8,
            honba=1,
            kyotaku=1,
            scores=[24000, 25000, 25000, 25000],
        )[0]
        before = g.mjai_log
        cut = next(
            a
            for a in raw.legal_actions()
            if a.action_type == T.Discard and a.tile == 108
        )
        self.assertEqual(payment(g, 0, cut), 24300)
        self.assertEqual(g.mjai_log, before)
        self.assertEqual(g.scores()[0], 24000)

    def test_risk_is_visible_to_advisor_and_private_during_play(self):
        agent = PushValue(
            dict(
                risk=dict(family="prior", mean=5000),
                scale=1,
                weights=[],
                surplus=[2, 4],
            )
        )
        d = observe(engine(73).reset(seed=73)[0], trace=True)
        d = replace(d, riichi=(False, True, False, False))
        out = policy_decision(d, agent.act(d))
        analysis = out["analysis"]
        self.assertAlmostEqual(sum(analysis["probabilities"]), 1)
        self.assertTrue(all(0 <= p <= 1 for p in analysis["ron_risk"]))
        self.assertTrue(any("expected loss" in note for note in analysis["notes"]))
        self.assertNotIn("ron_risk", public_policy_decision(out)["analysis"])
