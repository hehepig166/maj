"""Fit nested paired-return budgets with epoch recovery and independent diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import numpy as np
import torch

from maj.arena_discard import ArenaDiscard
from scripts.scale_discard_rollouts import SHARD, STARTS, atomic, digest, immutable

BUDGETS = (512,2048,8192)
REPEATS = (1,4,16)
SEEDS = (47,147)
RATES = (.00005,.0002)
EPOCHS = (1,2,4,8)


def label(walls,futures,seed):
    return f"w{walls}-f{futures}-s{seed}"


def save_json(path,value):
    atomic(path,lambda f:f.write((json.dumps(value,indent=2,allow_nan=False)+"\n").encode()))


def save_pt(path,value):
    atomic(path,lambda f:torch.save(value,f))


def dataset(root,split,walls,futures):
    start=STARTS[split]
    packed=[]
    for b in range(start,start+walls,SHARD):
        with np.load(root/split/f"{b:09}.npz") as s:
            ids=s["blocks"];meta=s["meta"]
            expected=np.arange(b,min(start+walls,b+SHARD))
            if not np.array_equal(ids[:len(expected)],expected):
                raise ValueError(f"Missing walls in {split}/{b}")
            keep=meta[:,0]<start+walls
            points=s["points"][keep]
            if points.shape[1]<futures:raise ValueError("Insufficient futures")
            returns=np.clip((points[:,:futures,1]-points[:,:futures,0])/8000,-2,2)
            packed.append((s["x"][keep],s["lengths"][keep],meta[keep,4:6],returns.astype(np.float32)))
    x,lengths,pairs,returns=[torch.from_numpy(np.concatenate(t)) for t in zip(*packed)]
    return x,torch.arange(x.shape[1])[None]<lengths[:,None],pairs,returns


def prepare(root,parent,device,split,walls,futures):
    x,mask,pairs,ret=[v.to(device) for v in dataset(root,split,walls,futures)]
    with torch.inference_mode():
        old=torch.cat([parent(x[b:b+512],mask[b:b+512]).log_softmax(-1)
                       for b in range(0,len(x),512)])
    return x,mask,pairs,ret.mean(1),old.clone()


def terms(model,batch):
    x,mask,pair,adv,old=batch
    logp=model(x,mask).log_softmax(-1)
    pair_alt=lambda p:p.gather(1,pair).softmax(-1)[:,1]
    gain=(pair_alt(logp)-pair_alt(old))*adv
    kl=(logp.exp()*(logp-old)).sum(1)
    return gain,kl


@torch.no_grad()
def score(model,data):
    totals=np.zeros(2)
    for i in range(0,len(data[0]),512):
        g,kl=terms(model,[v[i:i+512] for v in data])
        totals+=[g.sum().item(),kl.sum().item()]
    gain,kl=totals/len(data[0])
    return dict(gain=gain,kl=kl,score=gain-.1*kl)


def fit(job):
    data_root,root,parent,walls,futures,seed,device,dev_walls=job
    torch.set_num_threads(1)
    out=root/label(walls,futures,seed)
    out.mkdir(parents=True,exist_ok=True)
    immutable(out/'config.json',dict(parent=digest(parent),dataset=digest(data_root/'collection.json'),
              trainer=digest(Path(__file__)),walls=walls,futures=futures,seed=seed,dev_walls=dev_walls,
              device=device,epochs=list(EPOCHS),rates=list(RATES)))
    if (out/'fit.json').exists():
        result=json.loads((out/'fit.json').read_text())
        if digest(out/'policy.pt')!=result['sha256']:raise ValueError("Checkpoint digest mismatch")
        return
    start=time.monotonic()
    base=ArenaDiscard(parent).model.to(device)
    train=prepare(data_root,base,device,'train',walls,futures)
    dev=prepare(data_root,base,device,'dev',dev_walls,16)
    state=out/'recovery.pt'
    recovery=torch.load(state,map_location='cpu',weights_only=True) if state.exists() else None
    curves=recovery['curves'] if recovery else []
    best=recovery['best'] if recovery else -float('inf')
    selected=recovery['selected'] if recovery else None
    elapsed=recovery['elapsed'] if recovery else 0.
    for k,lr in enumerate(RATES):
        if recovery and k<recovery['rate_index']:continue
        learner=ArenaDiscard(parent).model.to(device)
        opt=torch.optim.AdamW(learner.parameters(),lr=lr)
        gen=torch.Generator().manual_seed(seed)
        first=1
        if recovery and k==recovery['rate_index']:
            learner.load_state_dict(recovery['model'])
            opt.load_state_dict(recovery['optimizer'])
            gen.set_state(recovery['rng'])
            first=recovery['epoch']+1
        for epoch in range(first,max(EPOCHS)+1):
            for ix in torch.randperm(len(train[0]),generator=gen).split(256):
                gain,kl=terms(learner,[v[ix.to(device)] for v in train])
                opt.zero_grad()
                (.1*kl-gain).mean().backward()
                torch.nn.utils.clip_grad_norm_(learner.parameters(),1)
                opt.step()
            entry=dict(lr=lr,epoch=epoch,**{k:float(v) for k,v in score(learner,dev).items()})
            curves.append(entry)
            if epoch in EPOCHS and entry['score']>best:
                best=entry['score'];selected=entry
                payload=torch.load(parent,map_location='cpu',weights_only=True)
                payload['state']={n:t.cpu() for n,t in learner.state_dict().items()}
                save_pt(out/'policy.pt',payload)
            save_pt(state,dict(curves=curves,selected=selected,best=best,rate_index=k,epoch=epoch,
                     model=learner.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),
                     elapsed=elapsed+time.monotonic()-start))
    winner=ArenaDiscard(out/'policy.pt').model.to(device)
    diagnostic=prepare(data_root,base,device,'diagnostic',dev_walls,16)
    save_json(out/'fit.json',dict(selected=selected,curves=curves,train_positions=len(train[0]),
              diagnostic=score(winner,diagnostic),seconds=elapsed+time.monotonic()-start,
              sha256=digest(out/'policy.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','output','parent'):p.add_argument(key,type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--walls',type=int,nargs='+',default=list(BUDGETS))
    p.add_argument('--futures',type=int,nargs='+',default=list(REPEATS))
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--dev-walls',type=int,default=512)
    a=p.parse_args()
    jobs=[(a.data,a.output,a.parent,n,f,s,a.device,a.dev_walls)
          for n in a.walls for f in a.futures for s in a.seeds]
    if a.device=='cuda':
        if a.workers!=1:p.error('Use one CUDA trainer per GPU process')
        for job in jobs:fit(job)
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            for job,_ in zip(jobs,pool.map(fit,jobs)):
                print(label(*job[3:6]),'complete',flush=True)
