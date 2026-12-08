"""Evaluate frozen wave 30 snapshots on registered fixed-opponent wall blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
from statistics import mean
from time import sleep

import torch
from maj.environment import engine,run_match
from maj.state_scorer import StatePolicy
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_state_policy import initialize,initialize_net
from scripts.train_wait_scaling import frozen,read,write_json


@lru_cache(maxsize=2)
def load_snapshot(path,cell):
    cp=torch.load(path,map_location='cpu',weights_only=True)
    net=initialize_net(0,cell)
    net.load_state_dict(cp['model'])
    if cell=='D':
        from maj.double_dqn import DQNPolicy
        return DQNPolicy.from_network(net.eval(),cp['temperature'])
    return StatePolicy.create(net.eval(),'V' if cell=='G' else cell,cp['temperature'])


def wall(job):
    path,cell,lineup,block,stride=job
    seed=block*stride
    candidate=load_snapshot(path,cell) if path else frozen('wait-value')
    seats=[]
    for seat in range(4):
        if seat==0 or path or lineup!='wait-value':
            agents=[frozen(lineup)]*4
            agents[seat]=candidate
            game=engine(seed)
            result=run_match(game,seed,agents)
            log=game.mjai_log
        counts=count_outcomes(log,seat)
        if not 0<counts['hands']<stride:
            raise ValueError('Invalid match length')
        seats.append(dict(seat=seat,place=result['ranks'][seat],points=result['scores'][seat],**counts))
    return dict(block=block,seats=seats)


def score(pool,folder,model_id,path,cell,lineup,blocks,stride):
    dest=folder/f'{model_id}-{lineup}.jsonl.gz'
    tmp=dest.with_suffix('.tmp')
    jobs=((str(path) if path else None,cell,lineup,b,stride) for b in blocks)
    seats=[]
    with gzip.open(tmp,'wt') as stream:
        for block,row in zip(blocks,pool.map(wall,jobs,chunksize=2),strict=True):
            assert row['block']==block
            seats.extend(row['seats'])
            stream.write(json.dumps(row,separators=(',',':'))+'\n')
    tmp.replace(dest)
    hands=sum(s['hands'] for s in seats)
    return dict(path=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                games=len(seats),hands=hands,place=mean(s['place'] for s in seats),
                fourth=mean(s['place']==4 for s in seats),points=mean(s['points'] for s in seats),
                win_rate=sum(s['wins'] for s in seats)/hands,deal_in_rate=sum(s['deal_ins'] for s in seats)/hands)


def evaluate(root,phase,pool,watch,control_root=None):
    cfg=read(root/'manifest.json')['config']
    folder=root/phase
    folder.mkdir(exist_ok=True)
    start,count=cfg[phase]
    blocks=range(start,start+count)
    trajectories=[f'{cell}{r}' for r in range(len(cfg['training_blocks'])) for cell in cfg['cells']]
    steps=cfg['snapshot_steps'][1:] if phase=='development' else [cfg['budget']]
    cells=[('release',None,None)]
    for step in steps:
        cells += [(f'{t}@{step}',root/t/f'checkpoint-{step:05}.pt',t[0]) for t in trajectories]
    if control_root is not None:
        control_cfg = read(control_root/'manifest.json')['config']
        for field in ('training_blocks','wall_stride','budget','snapshot_steps','lineups','opponents'):
            if control_cfg[field] != cfg[field]:
                raise ValueError(f'Frozen control mismatch in {field}')
        for step in steps:
            for rep in range(len(cfg['training_blocks'])):
                path = control_root/f'V{rep}'/f'checkpoint-{step:05}.pt'
                if not path.is_file():
                    raise ValueError(f'Missing frozen control {path}')
                cells.append((f'V{rep}@{step}',path,'V'))
    if phase=='final' and any(not path.exists() for _,path,_ in cells if path):
        raise ValueError('All fixed-budget snapshots must be frozen before final scoring')
    index_path=folder/'index.json'
    index=read(index_path) if index_path.exists() else {}
    while True:
        for name,path,cell in cells:
            if path is not None and not path.exists():
                continue
            for lineup in cfg['lineups']:
                if lineup in index.get(name,{}):
                    continue
                index.setdefault(name,{})[lineup]=score(pool,folder,name,path,cell,lineup,blocks,cfg['wall_stride'])
                write_json(index_path,index)
                print(phase,name,lineup,flush=True)
        if not watch or all(len(index.get(name,{}))==len(cfg['lineups']) for name,_,_ in cells):
            break
        sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=('development','final'))
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--control-root',type=Path)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    initialize()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        evaluate(args.root,args.phase,pool,args.watch,args.control_root)
