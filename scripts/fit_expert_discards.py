"""Warm-start the full-discard scorer on closed-table NeSy decisions."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import re
from random import Random

from riichienv import Action, ActionType, calculate_shanten
from maj.call_policy import hand_v1
from maj.efficiency import RED, discard_options, softmax
from maj.environment import engine, observe
from maj.full_discard import FULL_FEATURES, SHANTEN_LOSS
from scripts.train_discard import save

HONORS = ('E', 'S', 'W', 'N', 'Wh', 'G', 'R')
SEATS = re.compile(r'^Player (\d) \(Score: (-?\d+)\)([^\n]*):\n  Discards:([^\n]*)', re.M)


def example(row, template):
    text = row['input']
    if 'Melds:' in text:
        return
    seat = int(re.search(r'POV: Player (\d)', text)[1])
    players = {int(i):(int(score), flags, river.split()) for i,score,flags,river in SEATS.findall(text)}
    tiles = re.search(r'^Hand: (.*)$', text, re.M)[1].split()
    drawn = re.search(r'^Drawn Tile: (.*)$', text, re.M)
    if len(tiles) != 14 or not drawn or drawn[1] not in tiles or '(Riichi)' in players[seat][1]:
        return
    # Closed tables have no called discards to coalesce. Assign disjoint IDs
    # across all visible tiles, reserving copy zero for each red five.
    copies = Counter()
    def physical(token):
        token = token.rstrip('*')
        if token in HONORS:
            kind = 27 + HONORS.index(token)
        else:
            suit = 'mps'.index(token[1])
            if token[0] == '0':
                return RED[suit]
            kind = 9*suit + int(token[0])-1
        offset = copies[kind] + int(kind*4 in RED)
        if offset >= 4:
            raise ValueError(f'too many visible copies of {token}')
        copies[kind] += 1
        return 4*kind + offset

    hand = tuple(physical(t) for t in tiles)
    drawn_id = next(t for t,label in reversed(list(zip(hand, tiles))) if label == drawn[1])
    indicators = tuple(map(physical,re.search(r'^Dora Indicators: (.*)$',text,re.M)[1].split()))
    rivers = tuple(tuple(map(physical, players[i][2])) for i in range(4))
    wind, number = re.search(r'Game: ([东東南西北])(\d)',text).groups()
    d = replace(template, seat=seat, hand=hand, drawn_tile=drawn_id, discards=rivers,
                indicators=indicators, dealer=int(re.search(r'Oya \(Dealer\): Player (\d)', text)[1]),
                scores=tuple(players[i][0] for i in range(4)),
                riichi=tuple('(Riichi)' in players[i][1] for i in range(4)),
                round_wind='東南西北'.index(wind.replace('东','東')), hand_index=int(number)-1,
                legal=tuple(Action(ActionType.Discard,t) for t in hand))
    options = discard_options(d, range(len(hand)), allow_retreat=True)
    label = json.loads(row['output'])['discard_tile'].rstrip('*')
    chosen = next(j for j,(i,_,_) in enumerate(options) if tiles[i] == label)
    i, features, _ = options[chosen]
    after = list(hand)
    after.remove(hand[i])
    best = calculate_shanten(after) - int(features[SHANTEN_LOSS])
    return [o[1] for o in options], chosen, best


def load(path):
    template = observe(engine(0).reset(seed=0)[0])
    data = []
    with path.open() as source:
        for line in source:
            item = example(json.loads(line), template)
            if item:
                data.append(item)
    print(path.name,len(data),'positions',flush=True)
    return data


def diagnostics(data, weights):
    counts = Counter()
    for options, label, best in data:
        scores = [sum(w*x for w,x in zip(weights,f)) for f in options]
        probs = softmax(scores,1.)
        choice = max(range(len(scores)),key=scores.__getitem__)
        counts['positions'] += 1
        counts['nll_sum'] -= math.log(probs[label])
        counts['correct'] += choice == label
        counts['expert_retreats'] += options[label][SHANTEN_LOSS] > 0
        counts['predicted_retreats'] += options[choice][SHANTEN_LOSS] > 0
        counts['tenpai_positions'] += best == 0
        counts['expert_tenpai_retreats'] += best == 0 and options[label][SHANTEN_LOSS] > 0
        counts['predicted_tenpai_retreats'] += best == 0 and options[choice][SHANTEN_LOSS] > 0
    return dict(counts, nll=counts['nll_sum']/len(data), agreement=counts['correct']/len(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train',type=Path)
    parser.add_argument('validation',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('use a fresh output directory')
    train, val = load(args.train), load(args.validation)
    temperature = .45
    weights = [w / temperature for w in (*hand_v1().weights, -3.8, -.8, -1.1, -2., 1.)]
    # Closed-table discard labels contain no open-tanyao or declaration choices.
    learned = range(len(weights)-2)
    momentum = [0.] * len(weights)
    variance = momentum.copy()
    rng = Random(130013)
    step = 0
    for epoch in range(12):
        rng.shuffle(train)
        for start in range(0,len(train),128):
            batch = train[start:start+128]
            grad = [0.] * len(weights)
            for options, label, _ in batch:
                scores = [sum(w*x for w,x in zip(weights,f)) for f in options]
                probs = softmax(scores,1.)
                for j,(p,features) in enumerate(zip(probs,options)):
                    residual = (j == label)-p
                    for k in learned:
                        grad[k] += residual*features[k]
            step += 1
            for k in learned:
                g = grad[k]/len(batch) - .0003*weights[k]
                momentum[k] = .9*momentum[k] + .1*g
                variance[k] = .999*variance[k] + .001*g*g
                weights[k] += .025*momentum[k]/(1-.9**step)/(math.sqrt(variance[k]/(1-.999**step))+1e-8)
        print('expert epoch',epoch+1,flush=True)
    metrics = dict(training_positions=len(train), validation=diagnostics(val,weights))
    save(args.out/'expert.json',dict(version=1,features=FULL_FEATURES, temperature=temperature,
                                    weights=[w*temperature for w in weights]))
    save(args.out/'metrics.json',metrics)
    print(metrics,flush=True)


if __name__ == '__main__':
    main()
