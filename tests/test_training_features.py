import json
import math
import unittest

from riichienv import parse_hand

from maj.risk import PassedTiles, risk_features
from maj.waits import quality
from maj.call_policy import champion
from scripts.train_hand_reward import TrainingSeat


class TrainingFeatures(unittest.TestCase):
    def test_furiten_on_one_end_penalizes_entire_wait(self):
        tiles, _ = parse_hand('123456m45p55789s')
        hand = tuple(sorted(t // 4 for t in tiles))
        unseen = [4] * 34
        for k in hand:
            unseen[k] -= 1
        self.assertEqual(quality(hand, 0, unseen, set()), 0.0)
        self.assertAlmostEqual(quality(hand, 0, unseen, {11}), math.log(0.30))
        self.assertAlmostEqual(quality(hand, 0, unseen, {14}), math.log(0.30))

    def test_safe_history_starts_at_acceptance_and_resets(self):
        p = PassedTiles()

        def update(kind, **args):
            p.update([json.dumps(dict(type=kind, **args))])

        update('dahai', pai='9m')
        update('reach_accepted', actor=2)
        update('dahai', pai='5mr')
        self.assertEqual(p.safe, [set(), set(), {4}, set()])
        update('start_kyoku')
        self.assertFalse(p.active)
        self.assertTrue(all(not s for s in p.safe))

    def test_suji_and_wall_remove_two_sided_routes(self):
        unseen = [4] * 34
        self.assertEqual(risk_features(4, unseen, set(), set(), 5)[7], 1)
        self.assertEqual(risk_features(4, unseen, {1}, set(), 5)[7], 0.5)
        unseen[5] = 0
        self.assertEqual(risk_features(4, unseen, {1}, set(), 5)[7], 0)
        self.assertEqual(risk_features(27, unseen, set(), set(), 5)[7], 0)

    def test_hand_gradients_receive_their_own_settlement(self):
        base = champion()
        policy = TrainingSeat(base.weights, base, 13)
        policy.close_hand(25000)
        policy.gradient[2] = 1
        policy.close_hand(33000)
        policy.gradient[3] = 2
        policy.close_hand(9000)
        self.assertEqual([r for r, g in policy.hands], [1, -2])
        self.assertEqual(policy.hands[0][1][2:4], [1, 0])
        self.assertEqual(policy.hands[1][1][2:4], [0, 2])
