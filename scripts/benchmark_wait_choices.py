"""Extract paired wait and riichi decisions from frozen, complete source matches."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

from riichienv import ActionType as T, HandEvaluator, calculate_shanten
from riichienv.convert import tid_to_mjai

from maj.call_policy import MATCH_POLICIES
from maj.environment import DiscardHistory, PolicyTrace, engine, observe
from maj.hand_value import declaration_pending, wait_profile
from maj.replay import action_label

STRATA = ('wait', 'declaration')
STRIDE = 1024
AGENTS = {name: MATCH_POLICIES[key]() for name, key in [('release', 'wait-value'), ('B0', 'rl-b0')]}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def scored(policy, d):
    trace = PolicyTrace()
    pick = policy.act(replace(d, trace=trace))
    return pick, trace


def discard_indices(d):
    # Use the representative used by the score panel, preserving red fives and draw identity.
    seen = set()
    for i in sorted(range(len(d.legal)), key=lambda j: (d.legal[j].tile != d.drawn_tile, j)):
        a = d.legal[i]
        if a.action_type == T.Discard:
            key = tid_to_mjai(a.tile)
            if key not in seen:
                seen.add(key)
                yield i


def wait_options(d, known):
    options = {}
    for i in discard_indices(d):
        cut = d.legal[i].tile
        hand = list(d.hand)
        hand.remove(cut)
        if calculate_shanten(hand) == 0:
            options[i] = wait_profile(d, cut, known, False)
    return options


def improvement_witness(d, cut, original, known):
    hand = list(d.hand)
    hand.remove(cut)
    for kind in range(34):
        if kind in original:
            continue
        draw = next((t for t in range(4*kind,4*kind+4) if t not in known), None)
        if draw is None:
            continue
        for remove in dict.fromkeys(t//4 for t in hand):
            cut_again = next(t for t in hand if t//4 == remove)
            after = list(hand)
            after.remove(cut_again)
            after.append(draw)
            if calculate_shanten(after) != 0:
                continue
            new = sorted(HandEvaluator(after,list(d.hand_melds)).get_waits())
            if set(new) != set(original) and any(t not in known and t != draw for k in new for t in range(4*k,4*k+4)):
                return dict(draw=tid_to_mjai(draw), discard=tid_to_mjai(cut_again), waits=new)
    return None


def moves_for(pending, history):
    moves = {}
    for seat, obs in pending.items():
        d = observe(obs, history=history)
        moves[seat] = d.legal[AGENTS['release'].act(d)]
    return moves


def reach_choices(game, pending, history, d, index):
    trial = game.clone()
    tracker = deepcopy(history)
    move = {d.seat: d.legal[index]}
    tracker.record(pending, move)
    following = trial.step(move)
    if set(following) != {d.seat}:
        raise ValueError('Declaration did not lead to same-seat discard')
    decision = observe(following[d.seat], history=tracker)
    cuts = {}
    for name, policy in AGENTS.items():
        pick, _ = scored(policy, decision)
        cut = decision.legal[pick]
        if cut.action_type != T.Discard:
            raise ValueError('Declaration did not produce a discard')
        cuts[name] = cut.tile
    return cuts


def describe_profile(d, i, profile, known, declared=False):
    tile=d.legal[i].tile
    value=asdict(profile)
    value.update(tile=tid_to_mjai(tile), tile_id=tile, riichi=declared,
                 waits=[dict(tile=tid_to_mjai(4*k+1),kind=k,
                             unseen=sum(t not in known for t in range(4*k,4*k+4))) for k in profile.waits],
                 mean_legal_ron_payment=profile.ron_points/max(1,profile.ron_copies),
                 mean_legal_tsumo_payment=profile.tsumo_points/max(1,profile.tsumo_copies))
    return value


def outcome(events, final_scores, ranks, seat, start_points):
    wins=[]
    end=final_scores
    for e in events:
        if e['type']=='start_kyoku':
            end=e['scores']
            break
        if e['type']=='hora':
            wins.append(e)
    return dict(points=end[seat]-start_points,
                ron=int(any(e['actor']==seat and e['target']!=seat for e in wins)),
                tsumo=int(any(e['actor']==seat and e['target']==seat for e in wins)),
                deal_in=int(any(e['actor']!=seat and e['target']==seat for e in wins)),
                place=ranks[seat], final_points=final_scores[seat])


def finish(game, pending, history, d, index, reach_cut, *, check_source):
    branch=game.clone()
    tracker=deepcopy(history)
    offset=len(game.mjai_log)
    moves={d.seat:d.legal[index]}
    tracker.record(pending,moves)
    following=branch.step(moves)
    if reach_cut is not None:
        legal=following[d.seat].legal_actions()
        cut=next(a for a in legal if a.action_type==T.Discard and a.tile==reach_cut)
        moves={d.seat:cut}
        tracker.record(following,moves)
        following=branch.step(moves)
    while not branch.done():
        moves=moves_for(following,tracker)
        tracker.record(following,moves)
        following=branch.step(moves)
    suffix=branch.mjai_log[offset:]
    result=outcome(suffix,branch.scores(),branch.ranks(),d.seat,d.scores[d.seat])
    return result, digest(suffix) if check_source else None


def identify(game,pending,history,d,needed):
    if (not needed or d.riichi[d.seat] or declaration_pending(d)
            or any(a.action_type in (T.Ron,T.Tsumo) for a in d.legal)
            or not any(a.action_type==T.Discard for a in d.legal)
            or calculate_shanten(list(d.hand))>0):
        return None
    known=set(d.hand).union(d.indicators,d.meld_tiles,*d.discards)
    options=wait_options(d,known)
    if not options:
        return None
    groups=[]
    if 'wait' in needed and len({p.waits for p in options.values()})>=2:
        groups.append('wait')
    reach=next((i for i,a in enumerate(d.legal) if a.action_type==T.Riichi),None)
    reach_cuts=reach_choices(game,pending,history,d,reach) if reach is not None and (groups or 'declaration' in needed) else {}
    witness=None
    if 'declaration' in needed and reach_cuts:
        anchor=next(i for i,p in options.items() if tid_to_mjai(d.legal[i].tile)==tid_to_mjai(reach_cuts['release']))
        witness=improvement_witness(d,reach_cuts['release'], options[anchor].waits, known)
        if witness:
            groups.append('declaration')
    if not groups:
        return None
    return groups,options,known,reach,reach_cuts,witness


def extract(game,pending,history,d,hit):
    groups,options,known,reach,reach_cuts,witness=hit
    picks={}
    scores={}
    restricted={}
    for name,policy in AGENTS.items():
        pick,trace=scored(policy,d)
        picks[name]=pick
        scores[name]=[trace.scores.get(trace.equivalent.get(i,i)) for i in range(len(d.legal))]
        # All optimal shanten moves here have tenpai; use the model's own stable tie-break.
        ids=list(options)
        reduced=replace(d,legal=tuple(d.legal[i] for i in ids))
        restricted[name]=ids[policy.act(reduced)]
    roles={name:(idx,reach_cuts[name] if idx==reach else None) for name,idx in picks.items()}
    if 'wait' in groups:
        for name,i in restricted.items():
            roles[name+'_tenpai']=(i,None)
        width=max(p.unseen for p in options.values())
        ids=[i for i,p in options.items() if p.unseen==width]
        best=max(ids,key=lambda i:(scores['release'][i],i==restricted['release'],-i))
        roles['widest']=(best,None)
    if 'declaration' in groups:
        cut=reach_cuts['release']
        dama=next(i for i,a in enumerate(d.legal) if a.action_type==T.Discard and a.tile==cut)
        roles.update(declare=(reach,cut),dama=(dama,None))
    if 'wait' in groups:
        for i in options:
            roles[f'discard_{i}']=(i,None)
    labels={}
    branches={}
    source_hash=None
    for role,(i,cut) in roles.items():
        key=f'{i}/{cut}' if cut is not None else str(i)
        labels[role]=key
        if key in branches:
            continue
        value,check=finish(game,pending,history,d,i,cut,check_source=role=='release')
        if check is not None:
            source_hash=check
        branches[key]=dict(index=i,action=action_label(d,d.legal[i]),riichi_cut_id=cut,
                           riichi_cut=tid_to_mjai(cut) if cut is not None else None,outcome=value)
    profiles={str(i):describe_profile(d,i,p,known) for i,p in options.items()}
    declarations={}
    for name,cut in reach_cuts.items():
        i=next(i for i,a in enumerate(d.legal) if a.action_type==T.Discard and a.tile==cut)
        declarations[name]=describe_profile(d,i,wait_profile(d,cut,known,True),known,True)
    return dict(event=len(game.mjai_log)-1,seat=d.seat,turn=len(d.discards[d.seat])+1,
                round=[d.round_wind,d.hand_index,d.honba],scores=d.scores,hand=list(map(tid_to_mjai,d.hand)),
                legal=[action_label(d,a) for a in d.legal],policy_scores=scores,roles=labels,branches=branches,
                profiles=profiles,declaration_profiles=declarations,visible_exchange=witness,
                groups=groups,source_suffix_sha256=source_hash)


def source(block):
    wall=STRIDE*block
    game=engine(wall)
    pending=game.reset(seed=wall)
    history=DiscardHistory()
    cases=[]
    needed=set(STRATA)
    while not game.done():
        if needed and len(pending)==1:
            obs=next(iter(pending.values()))
            d=observe(obs,history=history)
            hit=identify(game,pending,history,d,needed)
            if hit:
                row=extract(game,pending,history,d,hit)
                cases.append(row)
                needed.difference_update(row['groups'])
        moves=moves_for(pending,history)
        history.record(pending,moves)
        pending=game.step(moves)
    log=game.mjai_log
    if sum(e['type']=='start_kyoku' for e in log)>=STRIDE:
        raise ValueError('Source overlaps next wall range')
    for row in cases:
        suffix=log[row['event']+1:]
        if digest(suffix)!=row['source_suffix_sha256']:
            raise ValueError(f"Source reconstruction failed at {block}/{row['event']}")
    return dict(block=block,wall=wall,cases=cases,hands=sum(e['type']=='start_kyoku' for e in log))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--first',type=int,required=True)
    parser.add_argument('--limit',type=int,required=True)
    parser.add_argument('--target',type=int,default=128)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    for i in range(args.limit):
        block=args.first+i
        path=args.output/f'{block}.json'
        if path.exists():
            row=json.loads(path.read_text())
        else:
            row=source(block)
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            tmp.replace(path)
        counts.update(group for r in row['cases'] for group in r['groups'])
        if (i+1)%16==0:
            print(i+1,dict(counts),flush=True)
        if all(counts[g]>=args.target for g in STRATA):
            break


if __name__=='__main__':
    main()
