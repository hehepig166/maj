from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec('numpy'), 'Optional training dependency')
class PlacementRewardTests(unittest.TestCase):
    def test_public_inputs_and_terminal_anchor(self):
        import numpy as np
        from maj.placement_reward import features, rank_at, SCHEMA, PlacementPredictor
        first = dict(scores=[25000]*4, bakaze='E', kyoku=1, honba=0, kyotaku=0, oya=0)
        second = dict(first, scores=[33000,17000,25000,25000], kyoku=2, oya=1)
        redacted = dict(first, tehais=[['?']*13]*4, dora_marker='1m')
        a = features(first, first['scores'], 2)
        self.assertEqual(a,features(redacted,first['scores'],2))
        self.assertEqual([rank_at(first['scores'],i) for i in range(4)], [1,2,3,4])
        self.assertEqual(features(second,first['scores'],1)[4:8],[-.8,0.,0.,.8])
        data = dict(schema=SCHEMA, mean=np.zeros(len(a)), scale=np.ones(len(a)),
                    w1=np.ones((len(a),1))*.1, b1=[0], w2=[[1,0,0,-1]], b2=[0]*4)
        pred = PlacementPredictor(data)
        first_value = pred.probabilities(a) @ np.array([1.5,.5,-.5,-1.5])
        probs = pred.probabilities(features(second,first['scores'],2))
        next_value = probs @ np.array([1.5,.5,-.5,-1.5])
        self.assertAlmostEqual(probs.sum(),1.)
        for rank in (1,2,3,4):
            delta = pred.hand_rewards([first,second],2,rank)
            self.assertAlmostEqual(delta[0],next_value-first_value)
            self.assertAlmostEqual(delta[1],2.5-rank-next_value)
            self.assertAlmostEqual(sum(delta),2.5-rank-first_value)
            self.assertAlmostEqual(pred.hand_rewards([first],2,rank)[0],sum(delta))
