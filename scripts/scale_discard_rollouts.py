"""Collect resumable, nested paired-future action values under Mahjong Soul rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from maj.arena_discard import eligible, inputs
from maj.environment import DiscardHistory, engine, observe
from scripts.train_paired_discards import hand_key, lineup, seats, step

STARTS = {"train": 1900000, "dev": 1920000, "diagnostic": 1930000}
WALLS = {"train": 8192, "dev": 512, "diagnostic": 512}
SHARD = 32


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def immutable(path, config):
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"Different run configuration in {path}")
        return
    atomic(path, lambda f: f.write((json.dumps(config, indent=2)+"\n").encode()))


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-",delete=False) as f:
        tmp=Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def live_wall(game, rng):
    """The engine pops ordinary draws from the back; the first 14 slots are dead."""
    wall = game.wall
    if any(t not in wall[:14] for t in game.dora_indicators):
        raise ValueError("An exposed dora indicator was outside the protected dead wall")
    live = wall[14:]
    rng.shuffle(live)
    return wall[:14]+live


def finish_hand(game,pending,tracker,actors,seat,action):
    trial=game.clone()
    history=deepcopy(tracker)
    key=hand_key(trial)
    following=step(trial,pending,history,actors,(seat,action))
    while not trial.done() and hand_key(trial)==key:
        following=step(trial,following,history,actors)
    return trial.scores()[seat]


def one_wall(parent,block,futures):
    seed=block*1024
    rng=random.Random(seed)
    pair=seats(block,bool((block//3)%2))
    seat=pair[(block//6)%2]
    actors=lineup(parent,pair)
    agent=actors[seat]
    game=engine(seed)
    pending=game.reset(seed=seed)
    tracker=DiscardHistory()
    hand=0
    target=rng.randrange(10)
    taken=False
    rows=[]
    while not game.done() and hand<8:
        key=hand_key(game)
        forced=None
        if not taken and seat in pending:
            d=observe(pending[seat],history=tracker)
            if eligible(d) and len(d.discards[seat])>=target:
                ix,x,_=inputs(d,agent.base)
                if len(x)>1:
                    v=torch.tensor(x,dtype=torch.float32)[None]
                    with torch.inference_mode():
                        logits=agent.model(v,torch.ones(v.shape[:2],dtype=torch.bool))[0].tolist()
                    top,alt=sorted(range(len(x)),key=logits.__getitem__,reverse=True)[:2]
                    widest=max((i for i,r in enumerate(x) if r[8]==0),key=lambda i:(x[i][0],logits[i]))
                    if x[top][8]>0 or x[widest][0]>x[top][0]:
                        alt=widest
                    actions=[d.legal[ix[i]] for i in (top,alt)]
                    ends=[]
                    for future in range(futures):
                        state=game.clone()
                        if future:
                            state.wall=live_wall(game, random.Random((seed<<14)+(hand<<8)+future))
                        ends.append([finish_hand(state,pending,tracker,actors,seat,a) for a in actions])
                    rows.append((hand,len(d.discards[seat])+1,seat,top,alt,x,ends))
                    taken=True
                    forced=(seat,actions[0])
        pending=step(game,pending,tracker,actors,forced)
        if game.done() or hand_key(game)!=key:
            if taken and rows[-1][-1][0][0]!=game.scores()[seat]:
                raise ValueError(f"Unshuffled continuation differs from native game at {block}/{hand}")
            hand+=1
            taken=False
            target=rng.randrange(10)
    return rows


def collect_shard(job):
    parent, folder, start, n, futures=job
    path=folder/f"{start:09}.npz"
    if path.exists():
        with np.load(path) as data:
            if data["blocks"].tolist()!=list(range(start,start+n)) or data["points"].shape[1:]!=(futures,2):
                raise ValueError(f"Incompatible shard {path}")
        return
    before=time.monotonic()
    rows=[(b,*r) for b in range(start,start+n) for r in one_wall(parent,b,futures)]
    meta=np.array([r[:6] for r in rows],dtype=np.int64)
    width=len(rows[0][6][0])
    x=np.zeros((len(rows),14,width),np.float32)
    lengths=np.array([len(r[6]) for r in rows],np.int8)
    for i,r in enumerate(rows):
        x[i,:lengths[i]]=r[6]
    points=np.array([r[7] for r in rows],np.int32)
    atomic(path,lambda f:np.savez_compressed(f,blocks=np.arange(start,start+n),meta=meta,x=x,
            lengths=lengths,points=points,worker_seconds=time.monotonic()-before))


def collect(root,parent,workers,futures,limits):
    config=dict(parent_sha256=digest(parent),collector_sha256=digest(Path(__file__)),
                paired_engine_sha256=digest(Path(__file__).with_name("train_paired_discards.py")),
                riichienv=version("riichienv"),starts=STARTS,limits=limits,futures=futures,shard=SHARD)
    immutable(root/"collection.json", config)
    jobs=[]
    for split in ("dev","diagnostic","train"):
        folder=root/split
        folder.mkdir(exist_ok=True)
        jobs.extend((parent,folder,STARTS[split]+i,min(SHARD,limits[split]-i),futures)
                    for i in range(0,limits[split],SHARD))
    with ProcessPoolExecutor(workers) as pool:
        for count,_ in enumerate(pool.map(collect_shard,jobs),1):
            if count%8==0 or count==len(jobs):
                print(f"{count}/{len(jobs)} shards ready",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("parent",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--futures",type=int,default=16,choices=range(1,129),metavar="1..128")
    parser.add_argument("--train-walls",type=int,default=8192)
    parser.add_argument("--dev-walls",type=int,default=512)
    parser.add_argument("--diagnostic-walls",type=int,default=512)
    args=parser.parse_args()
    limits={s:getattr(args,s+"_walls") for s in STARTS}
    if any(n<1 or n>WALLS[s] for s,n in limits.items()):
        parser.error("Split lengths must be positive and fit the reserved wall ranges")
    torch.set_num_threads(1)
    collect(args.root,args.parent,args.workers,args.futures,limits)
