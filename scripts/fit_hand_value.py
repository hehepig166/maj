"""Fit two discard features by paired direct policy search on simulated hanchan."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from maj.call_policy import hand_v1, POLICIES
from maj.environment import play
from maj.full_discard import COMMITMENT_FEATURES, FullDiscard, VALUE_FEATURES
from scripts.train_discard import save

CELLS = {'control': (0., 0.), 'shape': (.2, 0.), 'value': (0., .6), 'both': (.2, .6)}
LOCK = {'wave15': 0., 'moderate': -1.5, 'strong': -3.}


def checkpoint(cell):
    base = json.loads((POLICIES/'retreat_context.json').read_text())
    if cell in LOCK:
        base = json.loads((POLICIES/'value_context.json').read_text())
        base.update(features=list(COMMITMENT_FEATURES), weights=[*base['weights'], LOCK[cell]])
        return base
    base.update(features=list(VALUE_FEATURES), weights=[*base['weights'], *CELLS[cell]])
    return base


def block(args):
    seed, cells = args
    rows = {}
    base = hand_v1()
    for cell in cells:
        if cell == 'hand-v1':
            game = play(seed, [base]*4)
            rows[cell] = list(zip(game['ranks'], game['scores']))
            continue
        cp = checkpoint(cell)
        weights = cp['weights'][:-2] if cell == 'control' else cp['weights']
        agent = FullDiscard(weights, cp['temperature'], base)
        rows[cell] = []
        for seat in range(4):
            agents = [base] * 4
            agents[seat] = agent
            game = play(seed, agents)
            rows[cell].append([game['ranks'][seat], game['scores'][seat]])
    return dict(seed=seed, cells=rows)


def metrics(rows, name):
    seats = [seat for r in rows for seat in r['cells'][name]]
    return dict(place=mean(rank for rank, _ in seats), fourth=mean(rank == 4 for rank, _ in seats),
                points=mean(points for _, points in seats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--furiten', action='store_true', help='fit the declaration-specific cost on fresh seeds')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('choose an empty output directory')
    with ProcessPoolExecutor(args.workers) as pool:
        if args.furiten:
            cells, fit_cells = list(LOCK), list(LOCK)
            dev_seed, dev_count, test_seed, test_count = 160000, 48, 161000, 256
            references, critical = ['hand-v1', 'control', 'wave15'], 1.96931
        else:
            cells, fit_cells = list(CELLS), list(CELLS)[1:]
            dev_seed, dev_count, test_seed, test_count = 150000, 24, 151000, 96
            references, critical = ['control'], 1.98525
        dev = list(pool.map(block, ((dev_seed+i, cells) for i in range(dev_count))))
        save(args.output/'development.json', dev)
        fit = {cell: metrics(dev, cell) for cell in cells}
        winner = min(fit_cells, key=lambda c: (fit[c]['place'], fit[c]['fourth'],
                     abs(LOCK[c]) if args.furiten else sum(bool(x) for x in CELLS[c])))
        print('Selected', winner, fit, flush=True)
        save(args.output/'policy.json', checkpoint(winner))
        compare = list(dict.fromkeys([*references, winner]))
        confirm = list(pool.map(block, ((test_seed+i, compare) for i in range(test_count))))
    save(args.output/'confirmation.json', confirm)
    comparisons = {}
    for ref in references:
        gaps = [mean(a[0]-b[0] for a,b in zip(r['cells'][winner], r['cells'][ref])) for r in confirm]
        gap = mean(gaps)
        margin = critical * stdev(gaps) / sqrt(len(gaps))
        comparisons[ref] = dict(delta=gap, ci95=[gap-margin, gap+margin], **metrics(confirm, ref))
    result = dict(development=fit, selected=winner, candidate=metrics(confirm, winner), references=comparisons)
    save(args.output/'summary.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
