from dataclasses import replace
from importlib.util import find_spec
import unittest

from maj.environment import PolicyTrace, engine, observe
from tests.test_ranked_boundaries import dealer_wait_wall


@unittest.skipUnless(find_spec('torch'), 'Optional neural training dependencies')
class StateScorerTests(unittest.TestCase):
    def test_mask_leakage_and_initial_release_parity(self):
        import torch
        from maj.call_policy import MATCH_POLICIES
        from maj.state_scorer import ResidualScorer, StatePolicy
        from riichienv import ActionType as T

        wall = dealer_wait_wall([108])
        other = wall.copy()
        for i, j in [(4, 8), (60, 63)]:
            other[i], other[j] = other[j], other[i]
        ds = [observe(engine().reset(wall=w,seed=7)[0]) for w in [wall,other]]
        self.assertTrue(any(a.action_type==T.Riichi for a in ds[0].legal))
        release = MATCH_POLICIES['wait-value']()

        def score(actor, d):
            traced=replace(d,trace=PolicyTrace())
            index=actor.act(traced)
            return index,traced.trace.scores,traced.trace.probabilities

        torch.manual_seed(30)
        model=ResidualScorer()
        policies=[StatePolicy.create(model,cell,release.temperature) for cell in 'FV']
        for policy in policies:
            self.assertEqual(score(policy,ds[0]),score(release,ds[0]))
        with torch.no_grad():
            model.head[-1].weight.normal_(0,.01)
        for policy in policies:
            self.assertEqual(score(policy,ds[0]),score(policy,ds[1]))
        self.assertNotEqual(score(policies[0],ds[0])[1],score(policies[1],ds[0])[1])

    def test_masked_padding_and_red_action_identity(self):
        import torch
        from types import SimpleNamespace
        from maj.state_scorer import ResidualScorer,Sample,candidate_input,loss_for_game
        from maj.visible_state import CHANNELS,SCALARS
        from riichienv import ActionType as T
        d=SimpleNamespace(legal=[SimpleNamespace(action_type=T.Discard,tile=x) for x in (16,17)])
        options=[(i,(0.,)*23,(not i, False, -i)) for i in range(2)]
        features,tiles=candidate_input(d,options)
        self.assertEqual(features[:,-2].tolist(),[1.,0.])
        self.assertEqual(tiles.tolist(),[4,4])
        net=ResidualScorer()
        k=(0,0,0,0)
        base=Sample(torch.zeros(CHANNELS,34),torch.zeros(SCALARS),features,tiles,[0.,0.],1,k)
        other=Sample(base.planes,base.context,features.repeat(2,1),tiles.repeat(2),[0.]*4,0,k)
        loss,entropy,top2=loss_for_game(net,[base,other],{k:1},1)
        self.assertAlmostEqual(loss.item(),float(torch.log(torch.tensor(8.))),places=6)
        self.assertAlmostEqual(loss.item(),entropy)
        self.assertAlmostEqual(top2,1.5)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
