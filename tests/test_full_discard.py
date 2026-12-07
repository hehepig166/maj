import math
from random import Random
import unittest

from riichienv import ActionType as T
from maj.call_policy import MATCH_POLICIES, hand_v1
from maj.efficiency import discard_options, softmax
from maj.environment import engine, observe
from maj.full_discard import FullDiscard
from maj.replay import policy_decision, public_policy_decision


class FullDiscardTests(unittest.TestCase):
    def test_training_distribution_and_analytic_gradient(self):
        base = hand_v1()
        weights = (*base.weights,-1.4,-.8,-1.1,-2.,1.)
        model = FullDiscard(weights,.24,base,rng=Random(19))
        d = observe(engine(0).reset(seed=0)[0],trace=True)
        cut = model.act(d)
        options = discard_options(d,range(len(d.legal)),allow_retreat=True)
        selected = next(j for j,o in enumerate(options) if o[0]==cut)
        self.assertTrue(any(f[8]>0 for _,f,_ in options))
        self.assertTrue(all(d.trace.probabilities[o[0]]>0 for o in options))
        for feature in (0,8):
            def logp(delta):
                scores = [sum(w*x for w,x in zip(weights,f)) + delta*f[feature] for _,f,_ in options]
                return math.log(softmax(scores,.24)[selected])
            numeric = (logp(1e-5)-logp(-1e-5))/2e-5
            self.assertAlmostEqual(numeric,model.gradient[feature],places=6)
        full = policy_decision(d,cut)
        self.assertTrue(all(s is not None for s in full['analysis']['values']))
        for info in (full,public_policy_decision(full)):
            self.assertEqual(info['analysis']['temperature'],.24)
            self.assertAlmostEqual(sum(info['analysis']['probabilities']),1.)

    def test_score_every_legal_discard_when_riichi_is_available(self):
        from maj.table import Table
        table = Table(0,policy='retreat-expert')
        for _ in range(400):
            if table.review:
                table.next_hand()
            if table.game.done():
                break
            d = observe(table.pending[0],trace=True)
            cut = MATCH_POLICIES['retreat-expert']().act(d)
            if any(a.action_type==T.Riichi for a in d.legal) and d.trace.probabilities:
                result = policy_decision(d,cut)['analysis']
                for i,a in enumerate(d.legal):
                    if a.action_type in (T.Riichi,T.Discard):
                        self.assertIsNotNone(result['values'][i])
                return
            table.choose(cut)
        self.fail('No decision offered riichi')

    def test_incumbent_trace_uses_historical_training_temperature(self):
        d = observe(engine(0).reset(seed=0)[0],trace=True)
        cut = hand_v1().act(d)
        result = policy_decision(d,cut)['analysis']
        self.assertEqual(result['temperature'],.45)
        representatives = list(d.trace.scores)
        expected = softmax([d.trace.scores[i] for i in representatives],.45)
        self.assertEqual(expected,[result['probabilities'][i] for i in representatives])
        self.assertTrue(all(result['probabilities'][i]==0 for i in d.trace.equivalent))
