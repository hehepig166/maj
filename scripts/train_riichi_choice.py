"""Collect matched riichi/dama returns, fit two policy iterations and test frozen play."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
from riichienv import ActionType as T
from riichienv.convert import tid_to_mjai

from maj.call_policy import tournament_model
from maj.environment import DiscardHistory, engine, observe, run_match
from maj.placement_reward import features, load_predictor, UTILITIES
from maj.riichi_choice import FEATURES, RiichiHead, feature_row, policy
from scripts.fit_deal_in_penalty import count_outcomes

STRIDE = 1024
PREDICTOR = 'e3bd2342db1f21fb0658a8f5fb501c07ae43a9c6ff2f094dfac441690432c868'
SPLITS = {'first': (1000000,512), 'second': (1010000,512), 'dev': (1030000,128),
          'final': (1040000,256), 'diagnostic': (1050000,128), 'pilot': (1060000,4)}


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def endpoint(game, seat, start, predictor):
    scores = list(game.scores())
    if game.done():
        value = UTILITIES[game.ranks()[seat]-1]
    else:
        boundary = next(e for e in reversed(game.mjai_log) if e['type'] == 'start_kyoku')
        assert list(boundary['scores']) == scores
        value = predictor.probabilities(features(boundary, start, seat)) @ UTILITIES
    return dict(scores=scores, value=float(value), terminal=game.done())


class Offer:
    def __init__(self):
        self.choice = None

    def __call__(self, d, reach, reach_cut, dama, quiet_score, base_score, temperature):
        self.choice = (reach, reach_cut, dama)
        return base_score


@lru_cache(maxsize=1)
def players(model_path):
    base = tournament_model('B0')
    candidate = policy(json.loads(Path(model_path).read_text())) if model_path else base
    capture = tournament_model('B0')
    capture.declaration_head = Offer()
    return base, candidate, capture


def step(game, pending, history, moves):
    history.record(pending, moves)
    return game.step(moves)


def paired_hand(game, pending, history, d, action, opponents, candidate, start, predictor):
    branch, tracker = game.clone(), deepcopy(history)
    key = history.hand_key(pending[d.seat])
    next_obs = step(branch, pending, tracker, {d.seat: d.legal[action]})
    actual_cut = None
    if d.legal[action].action_type == T.Riichi:
        after = observe(next_obs[d.seat], history=tracker)
        cut = after.legal[candidate.act(after)]
        assert cut.action_type == T.Discard
        actual_cut = tid_to_mjai(cut.tile)
        next_obs = step(branch, next_obs, tracker, {d.seat:cut})
    while not branch.done() and history.hand_key(next(iter(next_obs.values()))) == key:
        moves = {}
        for seat, obs in next_obs.items():
            dec = observe(obs, history=tracker)
            actor = candidate if seat == d.seat else opponents[seat]
            moves[seat] = dec.legal[actor.act(dec)]
        next_obs = step(branch, next_obs, tracker, moves)
    return endpoint(branch, d.seat, start, predictor), actual_cut


def source(job, *, mixed=False):
    block, model_path, predictor_path = job
    predictor = load_predictor(predictor_path, PREDICTOR)
    base, candidate, capture = players(model_path)
    game = engine(block*STRIDE)
    pending = game.reset(seed=block*STRIDE)
    history = DiscardHistory()
    actors = [candidate if mixed and (i+block)%2 == 0 else base for i in range(4)]
    rows, verify, seen = [], [], {}
    key = None
    hands = 0
    while not game.done():
        first = next(iter(pending.values()))
        hand = history.hand_key(first)
        if hand != key:
            for expected in verify:
                assert expected == list(first.scores), (block, expected, first.scores)
            verify.clear()
            seen.clear()
            key, start = hand, list(first.scores)
            hands += 1
        moves = {}
        for seat, raw in pending.items():
            d = observe(raw, history=history)
            if (seen.get(seat, 0) >= (3 if mixed else 1) or len(pending) != 1 or not any(a.action_type == T.Riichi for a in d.legal)):
                moves[seat] = d.legal[actors[seat].act(d)]
                continue
            capture.declaration_head.choice = None
            pick = capture.act(d)
            played = actors[seat].act(d) if actors[seat] is not base else pick
            moves[seat] = d.legal[played]
            if capture.declaration_head.choice is None:
                continue
            seen[seat] = seen.get(seat, 0) + 1
            reach, reach_cut, dama = capture.declaration_head.choice
            assert pick in (reach, dama)
            x = feature_row(d, d.legal[reach_cut].tile, d.legal[dama].tile)
            r, actual = paired_hand(game, pending, history, d, reach, actors, candidate, start, predictor)
            q, _ = paired_hand(game, pending, history, d, dama, actors, candidate, start, predictor)
            if actors[seat] is candidate:
                verify.append((r if played == reach else q)['scores'])
            points = r['scores'][seat] - q['scores'][seat]
            placement = r['value'] - q['value']
            rows.append(dict(seat=seat, hand=hands, visit=seen[seat], wind=d.round_wind, kyoku=d.hand_index,
                             turn=len(d.discards[seat])+1, scores=d.scores, tiles=list(map(tid_to_mjai,d.hand)),
                             b0=int(pick==reach), quiet_cut=tid_to_mjai(d.legal[dama].tile),
                             reach_cut=tid_to_mjai(d.legal[reach_cut].tile), actual_cut=actual, x=x,
                             points=points, placement=placement, y=.6*points/1000+.4*8*placement))
        pending = step(game, pending, history, moves)
    for expected in verify:
        assert expected == list(game.scores())
    assert hands < STRIDE
    return dict(block=block, hands=hands, rows=rows)


def evaluate_wall(job, *, lineup="rl-b0"):
    block, model_path, _ = job
    from maj.call_policy import MATCH_POLICIES
    base, model, _ = players(model_path)
    opponent = base if lineup == "rl-b0" else MATCH_POLICIES[lineup]()
    seed = block*STRIDE
    def play(agents):
        game = engine(seed)
        choices = [[0,0] for _ in range(4)]
        def visit(d, i):
            if any(a.action_type == T.Riichi for a in d.legal) and not any(a.action_type == T.Tsumo for a in d.legal):
                choices[d.seat][0] += 1
                choices[d.seat][1] += d.legal[i].action_type == T.Riichi
        result = run_match(game, seed, agents, visit)
        log = game.mjai_log
        rows = []
        for seat in range(4):
            counts = count_outcomes(log, seat)
            assert counts['hands'] < STRIDE
            rows.append(dict(place=result['ranks'][seat], points=result['scores'][seat],
                             fourth=int(result['ranks'][seat]==4), offers=choices[seat][0],
                             declares=choices[seat][1], **counts))
        return rows
    base_seats = play([base]*4) if opponent is base else []
    challengers = []
    for seat in range(4):
        agents = [opponent]*4
        if opponent is not base:
            agents[seat] = base
            base_seats.append(play(agents)[seat])
        agents[seat] = model
        challengers.append(play(agents)[seat])
    return dict(block=block, base=base_seats, model=challengers)


def collect(root, split, model, predictor, workers):
    first, size = SPLITS[split]
    target = root/split
    target.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for begin in range(first,first+size,64):
            path = target/f'{begin}.jsonl.gz'
            if path.exists():
                continue
            jobs = [(b,model,predictor) for b in range(begin,min(begin+64,first+size))]
            tmp = path.with_suffix('.tmp')
            with gzip.open(tmp,'wt') as stream:
                for result in pool.map(evaluate_wall if split=='final' else source,jobs):
                    stream.write(json.dumps(result,separators=(',',':'))+'\n')
            tmp.replace(path)
            print(split,begin+len(jobs)-first,'/',size,flush=True)


def blocks(root, split):
    result=[]
    for path in sorted((root/split).glob('*.jsonl.gz')):
        with gzip.open(path,'rt') as source_file:
            result.extend(json.loads(line) for line in source_file)
    first,size=SPLITS[split]
    assert [b['block'] for b in result]==list(range(first,first+size))
    return result


def rows(root, split):
    return [row for b in blocks(root,split) for row in b['rows']]


def fit(train, ridge, margin):
    x = np.array([r['x'] for r in train], dtype=float)
    y = np.array([r['y'] for r in train])
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    z = (x-mu)/sd
    w = np.linalg.solve(z.T@z+ridge*np.eye(len(FEATURES)), z.T@(y-y.mean()))/sd
    return dict(version=1, features=FEATURES, bias=float(y.mean()-w@mu), weights=w.tolist(),
                margin=margin, ridge=ridge, offers=len(train))


def validate(model, data):
    head=RiichiHead.load(model)
    pred=np.array([head.advantage(r['x']) for r in data])
    pick=pred>0
    b0=np.array([r['b0'] for r in data],dtype=int)
    y=np.array([r['y'] for r in data])
    return dict(offers=len(data), riichi=float(pick.mean()), b0=float(b0.mean()),
                utility_vs_b0=float(np.mean((pick.astype(int)-b0)*y)),
                advantage_rmse=float(np.sqrt(np.mean((pred+head.margin-y)**2))))


def freeze(root):
    train=rows(root,'first')+rows(root,'second')
    dev=rows(root,'dev')
    grid=[]
    best=None
    for ridge in (32,128,8):
        model=fit(train,ridge,0)
        for margin in (0,-.25,.25):
            cell=dict(model,margin=margin)
            result=validate(cell,dev)
            grid.append(dict(ridge=ridge,margin=margin,**result))
            if best is None or result['utility_vs_b0'] > best[0]:
                best=(result['utility_vs_b0'],cell)
    save(root/'development.json',grid)
    save(root/'frozen.json',best[1])
    history=[]
    for n in (len(train)//8,len(train)//4,len(rows(root,'first')),len(train)):
        history.append(dict(train_offers=n,**validate(fit(train[:n],32,0),dev)))
    save(root/'learning.json',history)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=[*SPLITS,'fit-first','freeze'])
    parser.add_argument('--predictor',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=32)
    a=parser.parse_args()
    if a.phase=='fit-first':
        save(a.root/'first.json',fit(rows(a.root,'first'),32,0))
    elif a.phase=='freeze':
        freeze(a.root)
    else:
        previous={'second':'first.json','dev':'first.json','diagnostic':'frozen.json','final':'frozen.json'}
        path=str(a.root/previous[a.phase]) if a.phase in previous else None
        collect(a.root,a.phase,path,str(a.predictor),a.workers)


if __name__=='__main__':
    main()
