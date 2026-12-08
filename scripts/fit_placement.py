"""Create independent public hand-boundary samples, fit once and score held-out calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from maj.environment import engine, run_match
from maj.placement_reward import features, rank_at, PlacementPredictor, SCHEMA, UTILITIES
from scripts.train_wait_scaling import frozen, write_json

SPLITS = {'train': (730000,4096), 'validation': (740000,1024)}
FIELDS = ('scores','bakaze','kyoku','honba','kyotaku','oya')


def generate(block):
    wall = 1024 * block
    others = Random(2*wall+1).choices(('hand-v1','ron-risk','wait-value'), k=3)
    others.insert(block % 4, 'wait-value')
    game = engine(wall)
    result = run_match(game,wall,[frozen(name) for name in others])
    starts = [{k: event[k] for k in FIELDS} for event in game.mjai_log if event['type']=='start_kyoku']
    if not 0 < len(starts) < 1024:
        raise ValueError('Unexpected hand count')
    return dict(block=block, starts=starts, ranks=result['ranks'])


def collect(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for split,(start,count) in SPLITS.items():
            for first in range(start,start+count,128):
                path = root/f'{split}-{first}.jsonl.gz'
                if path.exists():
                    continue
                tmp = path.with_suffix('.tmp')
                with gzip.open(tmp,'wt') as out:
                    for row in pool.map(generate,range(first,first+128),chunksize=2):
                        out.write(json.dumps(row,separators=(',',':'))+'\n')
                tmp.replace(path)
                print(split,first+128-start,'/',count,flush=True)


def load_split(root, split):
    first,count = SPLITS[split]
    rows, labels, winds, ranks, hands = [], [], [], [], []
    blocks = []
    for path in sorted(root.glob(split+'-*.jsonl.gz')):
        with gzip.open(path,'rt') as stream:
            for line in stream:
                game = json.loads(line)
                blocks.append(game['block'])
                previous = game['starts'][0]['scores']
                for start in game['starts']:
                    for seat in range(4):
                        rows.append(features(start, previous, seat))
                        labels.append(game['ranks'][seat]-1)
                        winds.append('ESWN'.index(start['bakaze']))
                        ranks.append(rank_at(start['scores'],seat)-1)
                        hands.append(start['kyoku'])
                    previous = start['scores']
    if blocks != list(range(first,first+count)):
        raise ValueError('Missing, repeated or out-of-split source blocks')
    return tuple(np.asarray(v) for v in (rows,labels,winds,ranks,hands))


def metrics(p, y):
    observed = np.eye(4)[y]
    bins = []
    for lo in range(10):
        mask = ((p >= lo/10) & (p < (lo+1)/10)) if lo<9 else p>=.9
        if mask.any():
            bins.append(dict(bin=lo,count=int(mask.sum()),predicted=float(p[mask].mean()),
                             observed=float(observed[mask].mean())))
    return dict(rows=len(y),log_loss=float(-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()),
                brier=float(np.square(p-observed).sum(axis=1).mean()), reliability=bins,
                utility_bias=float((p@UTILITIES-UTILITIES[y]).mean()),
                utility_mae=float(np.abs(p@UTILITIES-UTILITIES[y]).mean()))


def fit(root):
    x,y,wind,rank,_ = load_split(root,'train')
    vx,vy,vwind,vrank,vhand = load_split(root,'validation')
    center,scale = x.mean(axis=0),x.std(axis=0)
    scale[scale<1e-8] = 1.
    tx = torch.tensor((x-center)/scale,dtype=torch.float32)
    ty = torch.from_numpy(y).long()
    torch.manual_seed(310031)
    net = torch.nn.Sequential(torch.nn.Linear(tx.shape[1],32),torch.nn.Tanh(),torch.nn.Linear(32,4))
    opt = torch.optim.Adam(net.parameters(),lr=.003)
    history = []
    for epoch in range(12):
        total = 0.
        for i in torch.randperm(len(tx)).split(1024):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(tx[i]),ty[i])
            total += loss.item()*len(i)
            loss.backward()
            opt.step()
        history.append(total/len(tx))
    def arr(t):
        return t.detach().numpy().tolist()
    model = dict(schema=SCHEMA,mean=center.tolist(),scale=scale.tolist(),w1=arr(net[0].weight.T),
                 b1=arr(net[0].bias),w2=arr(net[2].weight.T),b2=arr(net[2].bias))
    pred = PlacementPredictor(model).probabilities(vx)
    table = np.ones((4,4,4))
    np.add.at(table,(wind,rank,y),1.)
    table /= table.sum(axis=2,keepdims=True)
    ref = table[vwind,vrank]
    slices = {'all':np.ones(len(vy),dtype=bool),'East 1':(vwind==0)&(vhand==1),
              'South 4':(vwind==1)&(vhand==4),'leading':vrank==0,'trailing':vrank==3}
    slices.update({w:vwind==i for i,w in enumerate('ESWN')})
    report = {k:dict(model=metrics(pred[sel],vy[sel]),rank_table=metrics(ref[sel],vy[sel]),
                     uniform=metrics(np.full_like(pred[sel],.25),vy[sel])) for k,sel in slices.items() if sel.any()}
    if not np.isfinite(pred).all() or report['all']['model']['log_loss']>=np.log(4):
        raise ValueError('Validation gate failed')
    write_json(root/'predictor.json',model)
    sha = hashlib.sha256((root/'predictor.json').read_bytes()).hexdigest()
    write_json(root/'calibration.json',dict(sha256=sha,splits=SPLITS,train_rows=len(y),validation_rows=len(vy),
               training_log_loss=history,slices=report))
    print('Frozen predictor',sha,report['all']['model']['log_loss'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    torch.set_num_threads(1)
    collect(args.root,args.workers)
    fit(args.root)
