"""Batch REINFORCE for the released wait-value policy, with resumable opponent pools."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean
from time import monotonic

from riichienv import ActionType as T
from maj.call_policy import MATCH_POLICIES, POLICIES
from maj.environment import engine, run_match
from maj.full_discard import FullDiscard
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_full_discard import Diagnostics

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/wait_value_scaling.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


@lru_cache
def frozen(name):
    return MATCH_POLICIES[name]()


class ScalingPolicy(FullDiscard):
    """The discard weights learn. The release continues to adjudicate calls."""
    def act(self, d):
        if any(a.action_type in (T.Chi, T.Pon) for a in d.legal):
            return frozen('wait-value').act(d)
        return super().act(d)


class TrainingPolicy(ScalingPolicy):
    def act(self, d):
        key = (d.round_wind, d.hand_index, d.honba)
        if key not in self.hand_gradients:
            self.hand_gradients[key] = [0.] * len(self.weights)
        self.gradient = self.hand_gradients[key]
        self.decisions += 1
        return super().act(d)


@lru_cache
def template(cls):
    policy = cls.load('wait_value.json')
    policy.compare_chi_shapes = True
    return policy


def actor(params, seed=None):
    cls = ScalingPolicy if seed is None else TrainingPolicy
    policy = copy(template(cls))
    policy.weights = tuple(params['weights'])
    policy.temperature = params['temperature']
    if seed is not None:
        policy.rng = Random(seed)
        policy.hand_gradients = {}
        policy.decisions = 0
        policy.monitor = Diagnostics(2.)
    return policy


def opponents(arm, cfg, archive, rng):
    initial = cfg['initial_opponents']
    if arm == 'A':
        return [initial[0]] * 3
    if arm == 'B' or not archive:
        return rng.choices(initial, k=3)
    choices = []
    for _ in range(3):
        roll = rng.random()
        if roll < .5:
            choices.append(rng.choice(initial))
        elif roll < .75:
            choices.append(archive[-1])
        else:
            choices.append(rng.choice(archive))
    return choices


def train_game(job):
    wall, seat, action_seed, params, specs = job
    learner = actor(params, action_seed)
    agents = [frozen(spec) if isinstance(spec, str) else actor(spec) for spec in specs]
    agents.insert(seat, learner)
    game = engine(wall)
    result = run_match(game, wall, agents)
    log = game.mjai_log
    stats = count_outcomes(log, seat)
    deals = [e for e in log if e['type'] == 'start_kyoku']
    totals = [e['scores'][seat] for e in deals] + [result['scores'][seat]]
    terminal = .25 * (2.5 - result['ranks'][seat])
    gradient = [0.] * len(learner.weights)
    rewards = []
    for i, deal in enumerate(deals):
        reward = max(-2., min(2., (totals[i+1] - totals[i])/8000))
        rewards.append(reward)
        key = ('ESWN'.index(deal['bakaze']), deal['kyoku']-1, deal['honba'])
        hand_gradient = learner.hand_gradients.pop(key, ())
        for j, g in enumerate(hand_gradient):
            gradient[j] += (reward + terminal) * g
    if learner.hand_gradients or stats['hands'] >= 1024:
        raise ValueError('Inconsistent hand boundaries')
    return dict(**stats, place=result['ranks'][seat], points=result['scores'][seat],
                reward=sum(rewards), terminal=terminal, grad=gradient, decisions=learner.decisions,
                diag=learner.monitor.sums)


def parameters(state):
    return dict(weights=state['weights'], temperature=state['temperature'])


def initial_state():
    policy = frozen('wait-value')
    n = len(policy.weights)
    return dict(step=0, weights=list(policy.weights), temperature=policy.temperature,
                m=[0.]*n, v=[0.]*n, archive={}, hands=0, decisions=0, elapsed=0.)


def update(state, games, cfg):
    n = sum(g['diag']['n'] for g in games)
    entropy = sum(g['diag']['entropy'] for g in games)/n
    target = sum(g['diag']['target_entropy'] for g in games)/n
    gradient = list(map(mean, zip(*(g['grad'] for g in games))))
    step = state['step'] + len(games)
    epoch = step // cfg['batch']
    m = [.9*x + .1*g for x,g in zip(state['m'], gradient)]
    v = [.999*x + .001*g*g for x,g in zip(state['v'], gradient)]
    delta = [cfg['learning_rate'] * x/(1-.9**epoch)/(math.sqrt(y/(1-.999**epoch))+1e-8)
             for x,y in zip(m,v)]
    temperature = state['temperature']
    lo,hi = cfg['temperature_bounds']
    hands = sum(g['hands'] for g in games)
    decisions = sum(g['decisions'] for g in games)
    state.update(step=step, m=m, v=v, weights=[w+d for w,d in zip(state['weights'],delta)],
                 temperature=max(lo,min(hi,temperature*math.exp(cfg['temperature_gain']*(target-entropy)))),
                 hands=state['hands']+hands, decisions=state['decisions']+decisions)
    return dict(step=epoch,hanchan=step,hands=hands,cumulative_hands=state['hands'],
                decisions=decisions,cumulative_decisions=state['decisions'],sampled_decisions=n,
                mean_hand_reward=sum(g['reward'] for g in games)/hands,
                mean_terminal_reward=mean(g['terminal'] for g in games),
                place_counts=[sum(g['place']==r for g in games) for r in range(1,5)],
                wins=sum(g['wins'] for g in games), deal_ins=sum(g['deal_ins'] for g in games),
                mean_place=mean(g['place'] for g in games),mean_points=mean(g['points'] for g in games),
                entropy=entropy,effective_choices=math.exp(entropy),temperature=temperature,
                next_temperature=state['temperature'],gradient_norm=math.hypot(*gradient),update_norm=math.hypot(*delta))


def reconcile(path, hanchan, batch):
    if not path.exists():
        if hanchan:
            raise ValueError(f'Missing {path}')
        return
    keep = []
    for line in path.read_bytes().splitlines(keepends=True):
        if len(keep)*batch >= hanchan:
            break
        if json.loads(line)['hanchan'] != (len(keep)+1)*batch:
            raise ValueError(f'Invalid batch sequence in {path}')
        keep.append(line)
    if len(keep)*batch != hanchan:
        raise ValueError(f'Incomplete {path}')
    with path.open('r+b') as f:
        f.truncate(sum(map(len,keep)))


def save_snapshot(folder, state, cfg, run):
    step = state['step']
    if step and step % cfg['snapshot_every']==0:
        name = f'{run}@{step}'
        p = parameters(state)
        state['archive'][name] = dict(**p, sha256=digest(p))
    if step==0 or step % cfg['snapshot_every']==0 or step in cfg['evaluation_steps']:
        write_json(folder/f'checkpoint-{step:05}.json',state)


def build_manifest(cfg, revision, workers):
    hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [ROOT/'uv.lock', *sorted(POLICIES.glob('*.json')),
                        *sorted((ROOT/'maj').glob('*.py')), Path(__file__).resolve()]}
    return dict(config=cfg,revision=revision,hashes=hashes,hardware=platform.uname()._asdict(),
                python=platform.python_version(),cpu_count=os.cpu_count(),workers=workers,
                opponent_stream='2*wall_seed+1',action_stream='2*wall_seed',
                inference='sampled learner and greedy opponents; greedy evaluation')


def train(cfg, out, pool, *, stop=None):
    batch = cfg['batch']
    states = {}
    for arm in cfg['arms']:
        for rep, base in enumerate(cfg['training_blocks']):
            name = f'{arm}{rep}'
            folder = out/name
            folder.mkdir(exist_ok=True)
            latest = folder/'latest.json'
            state = read(latest) if latest.exists() else initial_state()
            for path in (folder/'metrics.jsonl',folder/'opponents.jsonl'):
                reconcile(path,state['step'],batch)
            if not state['step']:
                save_snapshot(folder,state,cfg,name)
            if state['step'] and state['next_wall_block'] != base+state['step']:
                raise ValueError('Resume wall cursor differs')
            states[name] = (arm,rep,base,folder,state)
    budget = cfg['budget'] if stop is None else min(stop,cfg['budget'])
    while min(s['step'] for *_,s in states.values()) < budget:
        start = min(s['step'] for *_,s in states.values())
        jobs, batches = [], []
        for name,(arm,rep,base,folder,state) in states.items():
            if state['step']!=start:
                continue
            p = parameters(state)
            draws = []
            for i in range(start,start+batch):
                wall = (base+i)*cfg['wall_stride']
                lineup = opponents(arm,cfg,list(state['archive']),Random(2*wall+1))
                specs = [state['archive'].get(k,k) for k in lineup]
                jobs.append((wall,i%4,2*wall,p,specs))
                draws.append(lineup)
            batches.append((name,rep,base,folder,state,draws))
        t = monotonic()
        results = list(pool.map(train_game,jobs,chunksize=1))
        seconds = monotonic()-t
        for n,(name,rep,base,folder,state,draws) in enumerate(batches):
            metric = update(state,results[n*batch:(n+1)*batch],cfg)
            state['elapsed']+=seconds
            state['next_wall_block']=base+state['step']
            metric.update(run=name,replicate=rep,seconds=seconds,elapsed=state['elapsed'],
                          hanchan_per_second=batch/seconds,opponent_usage=dict(Counter(k for row in draws for k in row)))
            exposure = dict(run=name,hanchan=state['step'],first_wall_block=base+start,
                            first_learner_seat=start%4,opponents_in_seat_order=draws)
            for filename,data in [('metrics',metric),('opponents',exposure)]:
                with (folder/f'{filename}.jsonl').open('a') as f:
                    f.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
            save_snapshot(folder,state,cfg,name)
            write_json(folder/'latest.json',state)
        if start==0 or (start+batch)%512==0:
            print(f'{start+batch} hanchan per trajectory, {len(results)/seconds:.2f} games/s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--stop',type=int,help='Stop after this completed multiple of the configured batch')
    args=parser.parse_args()
    cfg=read(args.config)
    if args.stop is not None and (args.stop<=0 or args.stop%cfg['batch']):
        parser.error('--stop must be a positive multiple of batch size')
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'manifest.json'
    manifest=build_manifest(cfg,args.revision,args.workers)
    if path.exists():
        old=read(path)
        if any(old[key]!=manifest[key] for key in ('config','revision','hashes')):
            parser.error('Run configuration, revision or sources differ from the saved manifest')
    else:
        write_json(path,manifest)
    with ProcessPoolExecutor(args.workers) as pool:
        train(cfg,args.output,pool,stop=args.stop)


if __name__=='__main__':
    main()
