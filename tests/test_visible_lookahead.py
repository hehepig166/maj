from dataclasses import replace
from importlib.util import find_spec
from itertools import permutations
import unittest

from riichienv import HandEvaluator,calculate_shanten,parse_hand
from maj.visible_lookahead import draw_waits,probabilities


class VisibleLookaheadTests(unittest.TestCase):
    def test_two_draw_without_replacement_oracle(self):
        # Physical copies of the improving tile can also be second-draw winners.
        tiles=(0,1,2,4,8)
        unseen=[0]*34
        for t in tiles: unseen[t//4]+=1
        branches=((0,((0,),(1,))), (1,((0,2),)))
        trials=list(permutations(tiles,2))
        # Best wait on first draw 0 is kind 0 (two copies remain), on 1 it is 0 or 2.
        tenpai=sum(a//4 in (0,1) for a,_ in trials)/len(trials)
        winning=sum((a//4==0 and b//4==0) or (a//4==1 and b//4 in (0,2)) for a,b in trials)/len(trials)
        self.assertEqual(probabilities(branches,unseen),(tenpai,winning))
        self.assertEqual(probabilities(branches,[0]*34),(0.,0.))

    def test_structural_enumerator_on_closed_one_shanten(self):
        hand,_=parse_hand('123m456p78s77m12p3s')
        counts=[sum(t//4==k for t in hand) for k in range(34)]
        canonical=tuple(4*k+j for k,n in enumerate(counts) for j in range(n))
        self.assertEqual(calculate_shanten(list(canonical)),1)
        actual=dict(draw_waits(canonical))
        expected={}
        for k,n in enumerate(counts):
            if n==4: continue
            grown=[*canonical,4*k+n]
            waits=set()
            for cut in grown:
                trial=grown.copy()
                trial.remove(cut)
                if calculate_shanten(trial)==0:
                    w=tuple(sorted(HandEvaluator(trial,[]).get_waits()))
                    if w: waits.add(w)
            if waits: expected[k]=tuple(sorted(waits))
        self.assertEqual(actual,expected)

    @unittest.skipUnless(find_spec('torch'),'Optional neural training dependencies')
    def test_zero_step_and_visible_inputs(self):
        import torch
        from maj.environment import engine,observe
        from maj.state_scorer import StatePolicy
        from maj.visible_lookahead import candidate_lookahead
        from scripts.train_state_policy import initialize_net
        from scripts.train_wait_scaling import frozen
        from tests.test_ranked_boundaries import dealer_wait_wall
        wall=dealer_wait_wall([108])
        other=wall.copy()
        other[4],other[8]=other[8],other[4]
        d,e=[observe(engine().reset(wall=w,seed=7)[0]) for w in (wall,other)]
        v,l=initialize_net(2,'V'),initialize_net(2,'L')
        for name,param in v.named_parameters():
            torch.testing.assert_close(param,l.state_dict()[name],rtol=0,atol=0)
        self.assertEqual(l.draw_weights.tolist(),[0.,0.])
        release=frozen('wait-value')
        actor=StatePolicy.create(l,'L',release.temperature)
        self.assertEqual(actor.act(d),release.act(d))
        self.assertEqual(actor.act(e),actor.act(d))
        hand,_=parse_hand('123m456p78s77m12p3s')
        trial=replace(d,hand=tuple([*hand,132]),drawn_tile=132)
        from riichienv import Action,ActionType
        trial=replace(trial,legal=(Action(ActionType.Discard,tile=132),))
        opts=[(0,(),())]
        calculated=candidate_lookahead(trial,opts)
        self.assertGreater(calculated[0][0],0)
        self.assertGreater(calculated[0][1],0)
        self.assertEqual(calculated,candidate_lookahead(replace(e,hand=trial.hand,drawn_tile=132,legal=trial.legal),opts))
        self.assertEqual(candidate_lookahead(replace(trial,own_melds=((4,8,12),)),opts),[(0.,0.)])
