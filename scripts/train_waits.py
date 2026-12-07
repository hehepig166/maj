import argparse
from functools import partial
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from time import monotonic

from maj.call_policy import champion
from maj.waits import WaitPolicy
from scripts.train_calls import metrics
from scripts.train_discard import evaluate, save


def main():
    parser = argparse.ArgumentParser(description='Fit a one-shanten lookahead policy')
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use an empty output directory')
    start = monotonic()
    cells = {str(w): partial(WaitPolicy, w) for w in (0.35, 0.8)}
    rows = evaluate(dict(seed_blocks=24), 74000, champion, cells)
    save(out / 'training.json', rows)
    fitting = {name: metrics(rows, name) for name in cells}
    winner = min(cells, key=lambda k: (fitting[k]['rank'], fitting[k]['fourth']))
    print(fitting, winner, flush=True)
    rows = evaluate(
        dict(seed_blocks=96), 75000, champion, dict(control=champion, wait=cells[winner])
    )
    save(out / 'confirmation.json', rows)
    delta = [
        mean(x['rank'] - y['rank'] for x, y in zip(r['seats']['wait'], r['seats']['control']))
        for r in rows
    ]
    avg = mean(delta)
    half = 1.98525 * stdev(delta) / sqrt(len(delta))
    report = dict(
        fitting=fitting,
        weight=float(winner),
        wait=metrics(rows, 'wait'),
        baseline=metrics(rows, 'control'),
        delta=avg,
        ci95=[avg - half, avg + half],
        promoted=avg + half < 0,
        seconds=monotonic() - start,
    )
    save(out / 'summary.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
