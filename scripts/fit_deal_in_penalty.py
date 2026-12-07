"""Fit discard danger weights with a surcharge on the discarder’s ron payments."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from maj.call_policy import POLICIES, hand_v1, value_calls
from maj.environment import engine, run_match
from scripts.train_discard import save

SURCHARGE = 0.25
MULTIPLIERS = (1., 1.25, 1.5, 2.)
DANGER = ('unsafe_riichi_opponents', 'unsafe_when_far', 'unsafe_with_final_round_lead')


def checkpoint(multiplier):
    data = json.loads((POLICIES / 'value_context.json').read_text())
    for feature in DANGER:
        data['weights'][data['features'].index(feature)] *= multiplier
    data.update(deal_in_surcharge=SURCHARGE, danger_multiplier=multiplier)
    return data


def count_outcomes(events, seat):
    hands = wins = deal_ins = paid = 0
    dealt_in = False
    for event in events:
        if event['type'] == 'start_kyoku':
            hands += 1
            dealt_in = False
        elif event['type'] == 'hora':
            if event['actor'] == seat:
                wins += 1
            elif event['target'] == seat:
                if not dealt_in:
                    deal_ins += 1
                    dealt_in = True
                paid += max(0, -event['deltas'][seat])
    return dict(hands=hands, wins=wins, deal_ins=deal_ins, paid=paid)


def block(args):
    seed, multipliers = args
    cells = {}
    for multiplier in multipliers:
        candidate = value_calls()
        candidate.weights = tuple(checkpoint(multiplier)['weights'])
        rows = []
        for seat in range(4):
            agents = [hand_v1() for _ in range(4)]
            agents[seat] = candidate
            game = engine(seed)
            result = run_match(game, seed, agents)
            record = count_outcomes(game.mjai_log, seat)
            rows.append(dict(**record, points=result['scores'][seat], place=result['ranks'][seat]))
        cells[str(multiplier)] = rows
    return dict(seed=seed, cells=cells)


def summarize(rows, value):
    games = [g for row in rows for g in row['cells'][str(value)]]
    hands = sum(g['hands'] for g in games)
    paid = sum(g['paid'] for g in games)
    losses = sum(g['deal_ins'] for g in games)
    points = mean(g['points'] for g in games)
    return dict(hands=hands, deal_ins=losses, deal_in_rate=losses/hands,
                win_rate=sum(g['wins'] for g in games)/hands, ron_paid_per_game=paid/len(games),
                points=points, place=mean(g['place'] for g in games),
                fourth=mean(g['place'] == 4 for g in games),
                objective=points - SURCHARGE*paid/len(games))


def select(dev, score):
    challengers = MULTIPLIERS[1:]
    fewer = [m for m in challengers if dev[m]['deal_in_rate'] < dev[1.]['deal_in_rate']]
    if fewer:
        return min(fewer, key=lambda m: (-dev[m][score], m))
    return min(challengers, key=lambda m: (dev[m]['deal_in_rate'], -dev[m][score], m))


def paired(rows, value, key, numerator, *, per_hand=False, reference=1., critical=1.96462):
    # Linearized ratio residuals preserve the per-hand denominator of each policy.
    influence = []
    means = []
    for multiplier in (reference, value):
        totals = [sum(g[numerator] for g in r['cells'][str(multiplier)]) for r in rows]
        sizes = [sum(g['hands'] if per_hand else 1 for g in r['cells'][str(multiplier)]) for r in rows]
        avg = sum(totals)/sum(sizes)
        means.append(avg)
        denominator = mean(sizes)
        influence.append([(n-avg*d)/denominator for n,d in zip(totals,sizes)])
    gap = means[1] - means[0]
    half = critical * stdev(b-a for a,b in zip(*influence))/sqrt(len(rows))
    return key, dict(delta=gap, ci95=[gap-half, gap+half])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use an empty output directory')
    with ProcessPoolExecutor(args.workers) as pool:
        dev = list(pool.map(block, ((s, MULTIPLIERS) for s in range(180000,180128))))
        save(args.output/'development.json', dev)
        fit = {m:summarize(dev,m) for m in MULTIPLIERS}
        winner = select(fit, 'objective')
        save(args.output/'policy.json', checkpoint(winner))
        print('Selected', winner, flush=True)
        test = list(pool.map(block, ((s, (1.,winner)) for s in range(182000,182512))))
    save(args.output/'confirmation.json', test)
    result = dict(selected=winner, selection_without_surcharge=select(fit,'points'), development=fit,
                  candidate=summarize(test,winner), control=summarize(test,1.),
                  paired=dict([paired(test,winner,'deal_in_rate','deal_ins',per_hand=True),
                               paired(test,winner,'win_rate','wins',per_hand=True),
                               paired(test,winner,'points','points'), paired(test,winner,'place','place'),
                               paired(test,winner,'ron_paid_per_game','paid')]))
    save(args.output/'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
