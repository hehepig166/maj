"""Select call thresholds and confirm against the previous champion on fresh seeds."""

import argparse
from functools import partial
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from maj.call_policy import CallPolicy, POLICIES, refined
from maj.efficiency import DiscardModel
from scripts.train_discard import evaluate, save


def metrics(rows, name):
    seats = [s for row in rows for s in row['seats'][name]]
    return dict(
        rank=mean(s['rank'] for s in seats),
        fourth=mean(s['rank'] == 4 for s in seats),
        points=mean(s['points'] for s in seats),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument(
        '--refine', action='store_true', help='fit discard costs against the frozen call policy'
    )
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error('use an empty output directory')
    weights = DiscardModel.from_checkpoint(POLICIES / 'discard_v1.json').weights
    baseline = partial(DiscardModel, weights)
    grid = list(product((False, True), (0, 1)))
    cells = {str(i): partial(CallPolicy, weights, *params) for i, params in enumerate(grid)}
    fit_start, fit_blocks, check_start = 70000, 32, 71000
    if args.refine:
        fit_start, fit_blocks, check_start = 72000, 48, 73000
        baseline = CallPolicy.load
        grid = list(product((0, 0.25), (0, 0.30, 0.70)))
        cells = {str(i): partial(refined, *params) for i, params in enumerate(grid)}
        cells['0'] = baseline
    rows = evaluate(dict(seed_blocks=fit_blocks), fit_start, baseline, cells)
    save(out / 'training.json', rows)
    scores = [metrics(rows, str(i)) for i in range(len(grid))]
    selected = min(range(len(grid)), key=lambda i: (scores[i]['rank'], scores[i]['fourth'], i))
    if args.refine:
        save(out / 'refined.json', dict(zip(('bonus_penalty', 'risk_penalty'), grid[selected])))
    else:
        tanyao, gain = grid[selected]
        save(out / 'calls.json', dict(tanyao=tanyao, value_gain=gain))
    print('Fit', list(zip(grid, scores)), 'Selected', selected, flush=True)
    rows = evaluate(
        dict(seed_blocks=128),
        check_start,
        baseline,
        dict(baseline=baseline, calls=cells[str(selected)]),
    )
    save(out / 'confirmation.json', rows)
    delta = [
        mean(c['rank'] - b['rank'] for c, b in zip(r['seats']['calls'], r['seats']['baseline']))
        for r in rows
    ]
    avg = mean(delta)
    half = 1.97882 * stdev(delta) / sqrt(len(rows))
    summary = dict(
        grid=grid,
        fitting=scores,
        selected=selected,
        candidate=metrics(rows, 'calls'),
        control=metrics(rows, 'baseline'),
        delta=avg,
        ci95=[avg - half, avg + half],
        promote=avg + half < 0,
    )
    save(out / 'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
