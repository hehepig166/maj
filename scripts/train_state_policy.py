"""Paired fixed-opponent REINFORCE for the masked and visible-state scorers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import platform
from random import Random
from statistics import mean
from time import monotonic

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from maj.environment import engine, run_match
from maj.placement_reward import load_predictor
from maj.state_scorer import LookaheadScorer, ResidualScorer, StatePolicy, loss_for_game
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_wait_scaling import frozen, read, reconcile, write_json

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/visible_state.json'


def atomic_save(state,path):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@lru_cache(maxsize=1)
def worker_network(cell='V'):
    return LookaheadScorer() if cell=='L' else ResidualScorer()


def play_training_game(job):
    cell, weights, temp, wall, seat, names, placement=job
    net=worker_network(cell)
    vector_to_parameters(torch.from_numpy(weights.copy()),net.parameters())
    net.zero_grad(set_to_none=True)
    actor=StatePolicy.create(net,'V' if cell=='G' else cell,temp,2*wall)
    seats=[frozen(name) for name in names]
    seats.insert(seat,actor)
    game=engine(wall)
    result=run_match(game,wall,seats)
    log=game.mjai_log
    starts=[e for e in log if e['type']=='start_kyoku']
    if not 0<len(starts)<1024:
        raise ValueError('Invalid hand count for wall spacing')
    scores=[e['scores'][seat] for e in starts]+[result['scores'][seat]]
    terminal=.25*(2.5-result['ranks'][seat])
    hand_returns=[max(-2.,min(2.,(b-a)/8000)) for a,b in zip(scores,scores[1:])]
    if cell == 'G':
        predictor = load_predictor(*placement)
        targets = predictor.hand_rewards(starts, seat, result['ranks'][seat])
    else:
        targets = [r + terminal for r in hand_returns]
    rewards={('ESWN'.index(e['bakaze']),e['kyoku']-1,e['honba'],e['oya']):r
             for e,r in zip(starts,targets,strict=True)}
    if len(rewards)!=len(starts):
        raise ValueError('Duplicate hand boundary')
    loss,entropy,top2=loss_for_game(net,actor.samples,rewards,temp)
    if loss is not None:
        loss.backward()
    grads=np.concatenate([np.zeros(p.numel(),dtype='float32') if p.grad is None else
                          p.grad.detach().reshape(-1).numpy() for p in net.parameters()])
    stats=count_outcomes(log,seat)
    return dict(grad=grads,hands=len(starts),sampled=len(actor.samples),entropy=entropy,top2=top2,
                target_sum=float(sum(targets)),terminal=terminal,hand_return=sum(hand_returns),place=result['ranks'][seat],
                points=result['scores'][seat],wins=stats['wins'],deal_ins=stats['deal_ins'],opponents=names)


def initialize_net(rep,cell='V'):
    torch.manual_seed(3000+rep)
    return LookaheadScorer() if cell=='L' else ResidualScorer()


def run_batch(pool, model, opt, cell, rep, step, temp, cfg):
    weights=parameters_to_vector(model.parameters()).detach().numpy()
    jobs=[]
    for i in range(step,step+cfg['batch']):
        wall=(cfg['training_blocks'][rep]+i)*cfg['wall_stride']
        names=Random(2*wall+1).choices(cfg['opponents'],k=3)
        jobs.append((cell,weights,temp,wall,i%4,names,cfg.get('placement_predictor')))
    games=list(pool.map(play_training_game,jobs,chunksize=1))
    grad=torch.from_numpy(np.stack([g['grad'] for g in games]).mean(0))
    old=parameters_to_vector(model.parameters()).detach().clone()
    opt.zero_grad(set_to_none=True)
    offset=0
    for p in model.parameters():
        p.grad=grad[offset:offset+p.numel()].reshape_as(p)
        offset+=p.numel()
    opt.step()
    n=sum(g['sampled'] for g in games)
    entropy=sum(g['entropy'] for g in games)/max(1,n)
    lo,hi=cfg['temperature_bounds']
    next_temp=min(hi,max(lo,temp*math.exp(cfg['temperature_gain']*(math.log(2)-entropy))))
    hands=sum(g['hands'] for g in games)
    metrics=dict(hanchan=step+len(games),hands=hands,sampled_decisions=n,
                 mean_training_reward=sum(g['target_sum'] for g in games)/hands,
                 mean_hand_reward=sum(g['hand_return'] for g in games)/hands,
                 mean_terminal_reward=mean(g['terminal'] for g in games),entropy=entropy,
                 effective_choices=math.exp(entropy),top2_mass=sum(g['top2'] for g in games)/max(1,n),
                 temperature=temp,next_temperature=next_temp,
                 mean_place=mean(g['place'] for g in games),mean_points=mean(g['points'] for g in games),
                 place_counts=[sum(g['place']==r for g in games) for r in range(1,5)],
                 wins=sum(g['wins'] for g in games),deal_ins=sum(g['deal_ins'] for g in games),
                 gradient_norm=grad.norm().item(),update_norm=(parameters_to_vector(model.parameters()).detach()-old).norm().item(),
                 opponents=[g['opponents'] for g in games])
    if cell=='L':
        metrics['lookahead_weights']=model.draw_weights.detach().tolist()
    return next_temp,metrics


def train(root,cfg,pool,stop,manifest):
    root.mkdir(exist_ok=True,parents=True)
    manifest_path=root/'manifest.json'
    if manifest_path.exists() and read(manifest_path)!=manifest:
        raise ValueError('Run manifest differs from saved run')
    if not manifest_path.exists():
        write_json(manifest_path,manifest)
    sessions={}
    for rep in range(len(cfg['training_blocks'])):
        for cell in cfg['cells']:
            folder=root/f'{cell}{rep}'
            folder.mkdir(exist_ok=True)
            latest=folder/'latest.pt'
            net=initialize_net(rep,cell)
            opt=torch.optim.Adam(net.parameters(),lr=cfg['learning_rate'])
            step=0
            temp=frozen('wait-value').temperature
            if latest.exists():
                cp=torch.load(latest,weights_only=True)
                net.load_state_dict(cp['model'])
                opt.load_state_dict(cp['optimizer'])
                step,temp=cp['step'],cp['temperature']
            else:
                state=dict(model=net.state_dict(),optimizer=opt.state_dict(),temperature=temp,step=0)
                atomic_save(state,folder/'checkpoint-00000.pt')
                atomic_save(state,latest)
            reconcile(folder/'metrics.jsonl',step,cfg['batch'])
            sessions[cell,rep]=[folder,net,opt,step,temp]
    target=min(cfg['budget'],stop)
    if target%cfg['batch']:
        raise ValueError('Stop must be a full batch')
    while min(s[3] for s in sessions.values())<target:
        cursor=min(s[3] for s in sessions.values())
        for (cell,rep),run in sessions.items():
            folder,net,opt,step,temp=run
            if step!=cursor:
                continue
            start=monotonic()
            next_temp,metrics=run_batch(pool,net,opt,cell,rep,step,temp,cfg)
            metrics.update(seconds=monotonic()-start,cell=cell,rep=rep)
            with (folder/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics,allow_nan=False,separators=(',',':'))+'\n')
            step=metrics['hanchan']
            state=dict(model=net.state_dict(),optimizer=opt.state_dict(),temperature=next_temp,step=step)
            if step in cfg['snapshot_steps']:
                atomic_save(state,folder/f'checkpoint-{step:05}.pt')
            atomic_save(state,folder/'latest.pt')
            run[3:]=[step,next_temp]
        if (cursor+cfg['batch'])%256==0 or cursor==0:
            print(f"Completed {cursor+cfg['batch']} hanchan per trajectory",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--placement-model',type=Path)
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--stop',type=int,default=16384)
    args=parser.parse_args()
    cfg=read(args.config)
    if 'G' in cfg['cells']:
        if not args.placement_model:
            parser.error('G requires --placement-model')
        predictor = args.placement_model.resolve()
        cfg['placement_predictor'] = [str(predictor),hashlib.sha256(predictor.read_bytes()).hexdigest()]
    initialize()
    files=[ROOT/'uv.lock', *sorted((ROOT/'maj').glob('*.py')), *sorted((ROOT/'data/policies').glob('*.json')),
           Path(__file__).resolve(),ROOT/'scripts/train_wait_scaling.py',ROOT/'scripts/fit_deal_in_penalty.py']
    manifest=dict(config=cfg,hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
                  parameters=sum(p.numel() for p in initialize_net(0,cfg['cells'][0]).parameters()),hardware=platform.machine())
    # No executor threads or compute have started before the Linux fork. Spawn on macOS.
    method='fork' if platform.system()=='Linux' else 'spawn'
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context(method)) as pool:
        train(args.output,cfg,pool,args.stop,manifest)


if __name__=='__main__':
    main()
