"""Evaluate available scaling checkpoints on fixed lineups, freeze selection, then confirm."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean
from time import sleep

from maj.environment import engine, run_match
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_wait_scaling import actor, digest, frozen, initial_state, parameters, read, write_json


def wall(job):
    block, stride, lineup, params, control = job
    seed = block*stride
    seats = []
    identical = control and lineup=='wait-value'
    for seat in range(4):
        if not identical or seat==0:
            agents=[frozen(lineup)]*4
            agents[seat]=frozen('wait-value') if control else actor(params)
            game=engine(seed)
            outcome=run_match(game,seed,agents)
            log=game.mjai_log
        counts=count_outcomes(log,seat)
        if counts['hands']>=stride:
            raise ValueError('Wall blocks overlap')
        seats.append(dict(seat=seat,place=outcome['ranks'][seat],points=outcome['scores'][seat],**counts))
    return dict(block=block,wall_seed=seed,seats=seats)


def load_rows(path):
    with gzip.open(path,'rt') as fp:
        return [json.loads(line) for line in fp]


def summary(rows):
    seats=[s for row in rows for s in row['seats']]
    hands=sum(s['hands'] for s in seats)
    return dict(place=mean(s['place'] for s in seats),fourth=mean(s['place']==4 for s in seats),
                points=mean(s['points'] for s in seats),wins=sum(s['wins'] for s in seats),
                deal_ins=sum(s['deal_ins'] for s in seats),hands=hands,games=len(seats))


def score(pool,folder,cfg,phase,lineup,params,control_rows=None):
    key=digest(params)
    path=folder/f'{lineup}-{key}.jsonl.gz'
    if not path.exists():
        start,n=cfg[phase]
        rows=list(pool.map(wall,((i,cfg['wall_stride'],lineup,params,control_rows is None)
                                for i in range(start,start+n))))
        for row,base in zip(rows,rows if control_rows is None else control_rows):
            assert row['block']==base['block']
            for s,b in zip(row['seats'],base['seats']):
                s['control']={k:b[k] for k in ('place','points','wins','deal_ins','hands')}
        tmp=path.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as fp:
            for row in rows:
                fp.write(json.dumps(row,separators=(',',':'))+'\n')
        tmp.replace(path)
    else:
        rows=load_rows(path)
    return dict(path=path.name,sha256=key,**summary(rows)),rows


def candidates(cfg,phase,selected):
    result=[('release',None,0)]
    steps=cfg['evaluation_steps'][1:] if phase=='development' else [cfg['budget']]
    for arm in cfg['arms']:
        for rep in range(len(cfg['training_blocks'])):
            name=f'{arm}{rep}'
            for step in steps:
                result.append((f'{name}@{step}',name,step))
    if phase=='final' and selected['run'] and selected['id'] not in [k for k,_,_ in result]:
        result.append((selected['id'],selected['run'],selected['step']))
    return result


def selection(cfg,index):
    order=candidates(cfg,'development',None)
    records=[]
    for position,(key,run,step) in enumerate(order):
        scores=[index[key][lineup] for lineup in cfg['lineups']]
        records.append((mean(s['place'] for s in scores),mean(s['fourth'] for s in scores),
                        step,position,key,run,scores[0]['sha256']))
    place,fourth,step,_,key,run,sha=min(records)
    return dict(id=key,run=run,step=step,sha256=sha,place=place,fourth=fourth,
                development_index_sha256=digest(index),development_looks=len(order)*len(cfg['lineups']))


def evaluate(root,pool,phase,watch):
    cfg=read(root/'manifest.json')['config']
    dest=root/phase
    dest.mkdir(exist_ok=True)
    if phase=='final':
        selected=read(root/'selection.json')
        if selected!=selection(cfg,read(root/'development'/'index.json')):
            raise ValueError('Development selection differs from freeze')
    else:
        selected=None
    index_path=dest/'index.json'
    index=read(index_path) if index_path.exists() else {}
    required=candidates(cfg,phase,selected)
    baseline=parameters(initial_state())
    control={}
    for lineup in cfg['lineups']:
        record,control[lineup]=score(pool,dest,cfg,phase,lineup,baseline)
        index.setdefault('release',{})[lineup]=record
    write_json(index_path,index)
    while True:
        for key,run,step in required[1:]:
            if key in index and len(index[key])==len(cfg['lineups']):
                continue
            path=root/run/f'checkpoint-{step:05}.json'
            if not path.exists():
                continue
            params=parameters(read(path))
            for lineup in cfg['lineups']:
                if lineup not in index.get(key,{}):
                    entry,_=score(pool,dest,cfg,phase,lineup,params,control[lineup])
                    index.setdefault(key,{})[lineup]=entry
                    write_json(index_path,index)
            print(phase,key,flush=True)
        if all(key in index and len(index[key])==len(cfg['lineups']) for key,_,_ in required):
            if phase=='development':
                choice=selection(cfg,index)
                path=root/'selection.json'
                if path.exists() and read(path)!=choice:
                    raise ValueError('Refusing to replace frozen selection')
                write_json(path,choice)
                print('Frozen selection:',choice,flush=True)
            return
        if not watch:
            return
        sleep(12)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=['development','final'])
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        evaluate(args.root,pool,args.phase,args.watch)
