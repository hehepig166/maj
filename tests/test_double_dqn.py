from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec('torch'),'Optional neural training dependencies')
class DoubleDQNTests(unittest.TestCase):
    def test_distinct_select_evaluate_and_terminal(self):
        import torch
        from maj.double_dqn import bellman
        # Action 1 wins online, while the target network favors action 0.
        online=torch.tensor([[0.,4.,-torch.inf],[3.,-torch.inf,-torch.inf]])
        target=torch.tensor([[50.,2.,-torch.inf],[6.,-torch.inf,-torch.inf]])
        rewards=torch.tensor([1.,-.5,3.])
        actual=bellman(rewards,[0,2],online,target,.5)
        torch.testing.assert_close(actual,torch.tensor([2.,-.5,6.]))
        torch.testing.assert_close(bellman(rewards,[],None,None,.5),rewards)

    def test_intervening_forced_hands_and_terminal_reward(self):
        from maj.double_dqn import transitions
        starts=[dict(scores=[s,25000,25000,25000],bakaze='E',kyoku=i+1,honba=0,oya=i)
                for i,s in enumerate((25000,33000,25000,9000))]
        keys=[(0,i,0,i) for i in range(4)]
        states=[(keys[i],name,0) for i,name in ((1,b'a'),(1,b'b'),(3,b'c'))]
        rows=transitions(states,starts,33000,2,0)
        self.assertEqual(rows,[(b'a',0,0.,b'b'),(b'b',0,-3.,b'c'),(b'c',0,2.125,None)])
        self.assertEqual(transitions([],starts,33000,2,0),[])

    def test_packing_legal_mask_and_initial_greedy_parity(self):
        import torch
        from maj.double_dqn import DQNPolicy, batch_inputs, pack_state, prior
        from maj.environment import engine,observe
        from maj.state_scorer import ResidualScorer
        from maj.visible_state import CHANNELS,KINDS,SCALARS
        from scripts.train_wait_scaling import frozen
        from tests.test_ranked_boundaries import dealer_wait_wall
        features=torch.tensor([[2.,-3.],[5.,7.]])
        planes,context=torch.randn(CHANNELS,KINDS),torch.randn(SCALARS)
        tiles=torch.tensor([2,13])
        blobs=[pack_state(planes,context,features[:n],tiles[:n],[0.]*n) for n in (2,1)]
        p,c,f,t,b=batch_inputs(blobs)
        torch.testing.assert_close(p[0],planes)
        torch.testing.assert_close(c[0],context)
        torch.testing.assert_close(f[0],features)
        torch.testing.assert_close(t[0],tiles)
        self.assertTrue(b[1,1].isneginf())
        self.assertEqual(max(prior([-1000,-200,8],.5)),0.)
        decision=observe(engine().reset(wall=dealer_wait_wall([108]),seed=7)[0])
        release=frozen('wait-value')
        actor=DQNPolicy.from_network(ResidualScorer(),release.temperature)
        self.assertEqual(actor.act(decision),release.act(decision))
