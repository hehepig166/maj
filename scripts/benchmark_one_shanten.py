"""Common-deal continuations from the first eligible one-shanten decision on each source wall."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
import math
from pathlib import Path

from riichienv import ActionType as T, calculate_shanten
from riichienv.convert import tid_to_mjai
from maj.efficiency import discard_options
from maj.environment import DiscardHistory, engine, observe
from maj.hand_value import declaration_pending, wait_profile
from maj.replay import action_label
from scripts.benchmark_wait_choices import AGENTS, STRIDE, digest, moves_for, outcome, scored


def choose(d):
    if d.own_melds or declaration_pending(d) or any(a.action_type in (T.Ron,T.Tsumo,T.Riichi) for a in d.legal):
        return None
    cuts=[i for i,a in enumerate(d.legal) if a.action_type==T.Discard]
    if len(cuts)<2 or calculate_shanten(list(d.hand))!=1:
        return None
    options=discard_options(d,cuts)
    pick,trace=scored(AGENTS['release'],d)
    ids=[i for i,_,_ in options]
    if pick not in ids or len({d.legal[i].tile//4 for i in ids})<2:
        return None
    # Explicitly check post-discard distance, including the engine's 14-tile convention.
    hand=list(d.hand)
    hand.remove(d.legal[pick].tile)
    if calculate_shanten(hand)!=1:
        return None
    strength={i:trace.scores[i] for i in ids}
    ukeire={i:round(math.expm1(f[0])) for i,f,_ in options}
    other=max((i for i in ids if d.legal[i].tile//4!=d.legal[pick].tile//4),key=lambda i:(strength[i],-i))
    fastest=max(ids,key=lambda i:(ukeire[i],strength[i],i==pick,-i))
    candidates={i:dict(label=action_label(d,d.legal[i]),score=strength[i],ukeire=ukeire[i]) for i in ids}
    return {'R':pick,'A':other,'U':fastest},candidates


def first_tenpai(d,cut):
    hand=list(d.hand)
    hand.remove(cut)
    if calculate_shanten(hand)!=0:
        return None
    known=set(d.hand).union(d.indicators,d.meld_tiles,*d.discards)
    declared=declaration_pending(d)
    p=wait_profile(d,cut,known,declared)
    legal=[]
    for kind in p.waits:
        only=known.union(t for t in range(136) if t//4!=kind)
        if wait_profile(d,cut,only,declared).ron_copies:
            legal.append(tid_to_mjai(4*kind+1))
    return dict(turn=len(d.discards[d.seat])+1,waits=[tid_to_mjai(4*k+1) for k in p.waits],
                legal_ron=legal,ron_copies=p.ron_copies,tsumo_copies=p.tsumo_copies,
                furiten=p.furiten,declared=declared)


def branch(game,pending,history,d,index):
    trial=game.clone()
    tracker=deepcopy(history)
    offset=len(game.mjai_log)
    moves={d.seat:d.legal[index]}
    tracker.record(pending,moves)
    following=trial.step(moves)
    ready=None
    key=(d.round_wind,d.hand_index,d.honba,d.dealer)
    in_hand=True
    while not trial.done():
        moves=moves_for(following,tracker)
        if in_hand and ready is None and d.seat in following:
            obs=following[d.seat]
            if DiscardHistory.hand_key(obs)!=key:
                in_hand=False
            elif moves[d.seat].action_type==T.Discard:
                decision=observe(obs,history=tracker)
                ready=first_tenpai(decision,moves[d.seat].tile)
        tracker.record(following,moves)
        following=trial.step(moves)
    suffix=trial.mjai_log[offset:]
    return dict(ready=ready,**outcome(suffix,trial.scores(),trial.ranks(),d.seat,d.scores[d.seat])),digest(suffix)


def source(block):
    wall=block*STRIDE
    game=engine(wall)
    pending=game.reset(seed=wall)
    history=DiscardHistory()
    case=None
    while not game.done():
        if case is None and len(pending)==1:
            d=observe(next(iter(pending.values())),history=history)
            hit=choose(d)
            if hit is not None:
                roles,candidates=hit
                branches={}
                for i in dict.fromkeys(roles.values()):
                    branches[i],suffix=branch(game,pending,history,d,i)
                    if i==roles['R']: original=suffix
                case=dict(event=len(game.mjai_log)-1,seat=d.seat,turn=len(d.discards[d.seat])+1,
                          round=[d.round_wind,d.hand_index,d.honba],scores=d.scores,
                          hand=[tid_to_mjai(t) for t in d.hand],roles=roles,candidates=candidates,
                          branches=branches,source_sha256=original)
        moves=moves_for(pending,history)
        history.record(pending,moves)
        pending=game.step(moves)
    log=game.mjai_log
    if case and digest(log[case['event']+1:])!=case['source_sha256']:
        raise ValueError('Source continuation mismatch')
    hands=sum(e['type']=='start_kyoku' for e in log)
    assert 0<hands<STRIDE
    return dict(block=block,hands=hands,case=case)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--first',type=int,required=True)
    p.add_argument('--count',type=int,default=128)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.out.with_suffix('.tmp')
    with ProcessPoolExecutor(args.workers) as pool, gzip.open(tmp,'wt') as stream:
        for row in pool.map(source,range(args.first,args.first+args.count)):
            stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(args.out)
