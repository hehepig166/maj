from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from riichienv import ActionType as T
from maj.environment import PolicyTrace, engine, observe
from maj.full_discard import VALUE_FEATURES
from scripts.train_wait_scaling import CONFIG, actor, frozen, initial_state, parameters, read, train
from tests.test_ranked_boundaries import dealer_wait_wall


class SerialPool:
    map = staticmethod(lambda fn, jobs, chunksize=1: map(fn,jobs))


class WaitScalingTests(unittest.TestCase):
    def test_late_riichi_sampled_log_probability_gradient(self):
        raw = engine().reset(wall=dealer_wait_wall([108]),seed=7)[0]
        base = replace(observe(raw),discards=((44,16,25,30,64,81,99,123),(),(),()))
        p = parameters(initial_state())
        release = frozen('wait-value')
        def scored(policy):
            d = replace(base,trace=PolicyTrace())
            i = policy.act(d)
            return i,d.trace
        action,ref = scored(release)
        choice,new = scored(actor(p))
        self.assertEqual((action,ref.scores),(choice,new.scores))
        # Moderate temperature makes the unlikely furiten declaration observable.
        p['temperature']=1.3
        learner=actor(p,7)
        chosen,trace=scored(learner)
        i=next(i for i,a in enumerate(base.legal) if a.action_type==T.Riichi)
        self.assertIn('higher future deal-in risk',trace.notes[i])
        analytic=learner.gradient[len(VALUE_FEATURES)]
        logs=[]
        for sign in [-1,1]:
            q=dict(p,weights=list(p['weights']))
            q['weights'][len(VALUE_FEATURES)]+=sign*1e-5
            _,t=scored(actor(q))
            logs.append(math.log(t.probabilities[chosen]))
        self.assertAlmostEqual(analytic,(logs[1]-logs[0])/2e-5,places=8)

    def test_paired_prefix_and_resume_across_refresh(self):
        cfg=dict(read(CONFIG),arms=['B','C'],training_blocks=[490000],budget=8,batch=2,
                 snapshot_every=4,evaluation_steps=[0,4,8])
        with TemporaryDirectory() as temp:
            complete, split=Path(temp)/'complete',Path(temp)/'split'
            complete.mkdir()
            split.mkdir()
            train(cfg,complete,SerialPool())
            train(cfg,split,SerialPool(),stop=4)
            with (split/'C0'/'metrics.jsonl').open('a') as out:
                out.write('{"partial":')
            train(cfg,split,SerialPool())
            b,c=[read(complete/arm/'checkpoint-00004.json') for arm in ['B0','C0']]
            for key in ('weights','m','v','temperature','hands','decisions'):
                self.assertEqual(b[key],c[key])
            for arm in ['B0','C0']:
                a,b=[read(root/arm/'latest.json') for root in [complete,split]]
                for state in (a,b):
                    del state['elapsed']
                self.assertEqual(a,b)
                self.assertEqual((complete/arm/'opponents.jsonl').read_bytes(),(split/arm/'opponents.jsonl').read_bytes())
                self.assertEqual(len((split/arm/'metrics.jsonl').read_text().splitlines()),4)
            self.assertIn('C0@4',(complete/'C0'/'opponents.jsonl').read_text())
