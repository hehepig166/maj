"""Fit a partially pooled riichi surface and choose its override margin by full games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np
from maj.riichi_choice import BIN_NAMES, FEATURES, expand
from scripts.train_riichi_choice import source, evaluate_wall, save

SPLITS = {'base': (1100000,2048), 'mixed': (1110000,2048), 'dev': (1120000,512),
          'primary': (1130000,2048), 'secondary': (1140000,512), 'diagnostic': (1150000,256)}
RIDGES = (256,1024)
BANDS = (0.,.25,.5)


def key(ridge, band):
    return f'r{ridge}-band{band:g}'


def load(root, path, split):
    result = []
    for shard in sorted((root/path).glob('*.jsonl.gz')):
        with gzip.open(shard,'rt') as stream:
            result.extend(json.loads(line) for line in stream)
    start, count = SPLITS[split]
    assert [r['block'] for r in result] == list(range(start,start+count))
    return result


def run(pool, root, split, folder, model, predictor, worker):
    target = root/folder
    target.mkdir(parents=True,exist_ok=True)
    start, count = SPLITS[split]
    for first in range(start,start+count,64):
        path = target/f'{first}.jsonl.gz'
        if path.exists():
            continue
        jobs = [(b,model,str(predictor)) for b in range(first,min(start+count,first+64))]
        tmp = path.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as stream:
            for result in pool.map(worker,jobs):
                stream.write(json.dumps(result,separators=(',',':'))+'\n')
        tmp.replace(path)
        if (first-start+64)%512 == 0 or first+64 == start+count:
            print(folder,first-start+64,'/',count,flush=True)


def fitted(x,y,ridge):
    mu = x.mean(0)
    scale = np.ones(x.shape[1])
    scale[:len(FEATURES)] = x[:,:len(FEATURES)].std(0)
    scale[scale<1e-8] = 1
    # Binary cells keep their original scale so sparsely observed cells shrink more.
    z = (x-mu)/scale
    weights = np.linalg.solve(z.T@z+ridge*np.eye(x.shape[1]),z.T@(y-y.mean()))/scale
    return dict(version=2,features=(*FEATURES,*BIN_NAMES),weights=weights.tolist(),
                bias=float(y.mean()-weights@mu),margin=0.,ridge=ridge,offers=len(y))


def train(root):
    games = load(root,'base','base')+load(root,'mixed','mixed')
    rows = [r for g in games for r in g['rows']]
    x = np.asarray([expand(r['x']) for r in rows],dtype=float)
    y = np.asarray([r['y'] for r in rows])
    tail = sum(len(g['rows']) for g in games[-256:])
    history=[]
    for n in (len(y)//8,len(y)//4,len(y)//2,len(y)-tail):
        for ridge in RIDGES:
            params = fitted(x[:n],y[:n],ridge)
            pred = x[-tail:]@params['weights']+params['bias']
            history.append(dict(offers=n,ridge=ridge,validation_offers=tail,
                                rmse=float(np.sqrt(np.mean((pred-y[-tail:])**2))),
                                riichi=float(np.mean(pred>0))))
    save(root/'learning.json',history)
    for ridge in RIDGES:
        model=fitted(x,y,ridge)
        for band in BANDS:
            save(root/(key(ridge,band)+'.json'),dict(model,deadband=band))


def match_scores(records):
    return {metric: mean(mean(s[metric] for s in r['model']) for r in records)
            for metric in ('place','points','fourth')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=(*SPLITS,'fit'))
    parser.add_argument('--previous',type=Path,required=True)
    parser.add_argument('--predictor',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=32)
    a=parser.parse_args()
    root,phase=a.root,a.phase
    with ProcessPoolExecutor(a.workers) as pool:
        if phase=='fit':
            train(root)
        elif phase=='dev':
            grid=[]
            for ridge in RIDGES:
                for band in BANDS:
                    name=key(ridge,band)
                    folder='dev/'+name
                    run(pool,root,'dev',folder,str(root/(name+'.json')),a.predictor,evaluate_wall)
                    grid.append(dict(name=name,ridge=ridge,deadband=band,
                                     **match_scores(load(root,folder,'dev'))))
            best=min(grid,key=lambda c:(c['place'],-c['points'],-c['deadband'],-c['ridge']))
            save(root/'development.json',grid)
            save(root/'frozen.json',json.loads((root/(best['name']+'.json')).read_text()))
        elif phase in ('primary','secondary'):
            opponents='rl-b0' if phase=='primary' else 'wait-value'
            run(pool,root,phase,phase,str(root/'frozen.json'),a.predictor,
                partial(evaluate_wall,lineup=opponents))
        else:
            model={'base':None,'mixed':str(a.previous),'diagnostic':str(root/'frozen.json')}[phase]
            run(pool,root,phase,phase,model,a.predictor,partial(source,mixed=phase!='base'))


if __name__=='__main__':
    main()
