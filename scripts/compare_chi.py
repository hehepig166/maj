"""Evaluate the fixed chi continuation policy on paired four-seat blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import sqrt
from statistics import mean, stdev

from maj.call_policy import MATCH_POLICIES
from maj.environment import play
from scripts.fit_hand_value import metrics
from scripts.train_discard import save


def block(seed):
    cells = {}
    for name in ('value-context', 'value-calls'):
        seats = []
        for seat in range(4):
            agents = [MATCH_POLICIES['hand-v1']() for _ in range(4)]
            agents[seat] = MATCH_POLICIES[name]()
            game = play(seed, agents)
            seats.append([game['ranks'][seat], game['scores'][seat]])
        cells[name] = seats
    return dict(seed=seed, cells=cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('choose an empty output directory')
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(block, range(171000, 171256)))
    save(args.output/'confirmation.json', rows)
    gaps = [mean(a[0]-b[0] for a,b in zip(r['cells']['value-calls'], r['cells']['value-context'])) for r in rows]
    gap = mean(gaps)
    error = 1.96931 * stdev(gaps) / sqrt(len(rows))
    summary = dict(candidate=metrics(rows,'value-calls'), control=metrics(rows,'value-context'),
                   delta=gap, ci95=[gap-error,gap+error])
    save(args.output/'summary.json',summary)
    print(summary)
