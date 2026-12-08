"""Two uninterrupted own draws from the actor's unseen tile inventory."""
from functools import lru_cache

from riichienv import ActionType as T, HandEvaluator, calculate_shanten

from .efficiency import improvement_kinds, unseen_counts


@lru_cache(maxsize=8192)
def draw_waits(hand):
    """Cache structural draw and wait alternatives; visible counts are applied per decision."""
    if calculate_shanten(list(hand))!=1:
        return ()
    counts=[0]*34
    for tile in hand:
        counts[tile//4]+=1
    branches=[]
    for kind in improvement_kinds(hand,1):
        draw=4*kind+counts[kind]
        after=sorted((*hand,draw))
        waits=set()
        for cut in {t//4 for t in after}:
            remaining=after.copy()
            remaining.remove(4*cut)
            if calculate_shanten(remaining)==0:
                choices=tuple(sorted(HandEvaluator(remaining,[]).get_waits()))
                if choices:
                    waits.add(choices)
        if waits:
            branches.append((kind,tuple(sorted(waits))))
    return tuple(branches)


def probabilities(branches,unseen):
    total=sum(unseen)
    if total<2:
        return 0.,0.
    tenpai=winning=0
    for draw,waits in branches:
        copies=unseen[draw]
        if copies:
            tenpai+=copies
            best=max(sum(unseen[k] for k in kinds)-int(draw in kinds) for kinds in waits)
            winning+=copies*best
    return tenpai/total,winning/(total*(total-1))


def candidate_lookahead(d,options):
    if d.own_melds or len(d.hand)!=14 or calculate_shanten(list(d.hand))!=1:
        return [(0.,0.)]*len(options)
    unseen=unseen_counts(d)
    counts=[0]*34
    for tile in d.hand:
        counts[tile//4]+=1
    cache={}
    rows=[]
    for i,_,_ in options:
        action=d.legal[i]
        if action.action_type!=T.Discard:
            rows.append((0.,0.))
            continue
        kind=action.tile//4
        if kind not in cache:
            canonical=tuple(4*k+j for k,n in enumerate(counts) for j in range(n-(k==kind)))
            p1,p2=probabilities(draw_waits(canonical),unseen)
            cache[kind]=(4*p1,100*p2)
        rows.append(cache[kind])
    return rows
