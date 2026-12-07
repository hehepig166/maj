"""Compare offense features against the frozen ron-risk policy on independent walls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from maj.call_policy import POLICIES
from maj.full_discard import OFFENSE_FEATURES
from scripts.fit_deal_in_penalty import summarize
from scripts.fit_ron_policy import comparison, evaluate
from scripts.train_discard import save

CELLS = {'wait': (1.5, 0.0, 0.0), 'commit': (1.5, -2.4, 0.0), 'shape': (1.5, -2.4, 0.65)}


def checkpoints():
    base = json.loads((POLICIES / 'ron_risk.json').read_text())
    return {
        'control': base,
        **{
            k: dict(base, features=OFFENSE_FEATURES, weights=[*base['weights'], *extra])
            for k, extra in CELLS.items()
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error('Use an empty output directory.')
    cells = checkpoints()
    with ProcessPoolExecutor(args.workers) as pool:
        dev = evaluate(pool, 244000, 64, cells, 'hand-v1')
        fitting = {k: summarize(dev, k) for k in cells}
        best = min(CELLS, key=lambda k: (-fitting[k]['points'], fitting[k]['place']))
        save(args.out / 'development.json', dev)
        save(args.out / 'policy.json', cells[best])
        print('Selected', best, flush=True)
        held = evaluate(pool, 246000, 256, {k: cells[k] for k in ('control', best)}, 'hand-v1')
    save(args.out / 'test.json', held)
    save(
        args.out / 'summary.json',
        dict(
            selected=best,
            development=fitting,
            test=comparison(held, best, 1.96931, reference='control'),
        ),
    )


if __name__ == '__main__':
    main()
