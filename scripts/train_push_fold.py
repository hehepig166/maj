"""Fit discrete discard-policy parameters on mean hanchan rank against Ukeire."""

import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import mean

from maj.efficiency import DiscardModel, PushFold, Ukeire
from scripts.train_discard import ROOT, compare, evaluate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('output directory must be empty')
    cfg = json.loads((ROOT / 'configs/push_fold.json').read_text())
    grid = list(product(cfg['value_weights'], cfg['fold_thresholds']))
    policies = {str(i): partial(PushFold, value, fold) for i, (value, fold) in enumerate(grid)}
    # Grid point (0, never) exactly equals Ukeire. Share its all-identical-seat games.
    policies[str(grid.index((0, None)))] = Ukeire
    rows = evaluate(dict(seed_blocks=cfg['train_blocks']), cfg['train_start'], Ukeire, policies)
    save(out / 'training.json', rows)
    scores = []
    for i in range(len(grid)):
        ranks = [g['rank'] for row in rows for g in row['seats'][str(i)]]
        scores.append(
            dict(parameters=grid[i], rank=mean(ranks), fourth=ranks.count(4) / len(ranks))
        )
    winner = min(range(len(grid)), key=lambda i: (scores[i]['rank'], scores[i]['fourth'], i))
    value, fold = grid[winner]
    save(out / 'push_fold.json', dict(version=1, value_weight=value, fold_shanten=fold))
    print('Direct policy search:', scores, 'selected', winner, flush=True)
    weights = json.loads((ROOT / 'data/policies/discard_v1.json').read_text())['weights']
    finalists = {
        'ukeire': Ukeire,
        'v1': lambda: DiscardModel(weights),
        'fitted': policies[str(winner)],
    }
    fresh = evaluate(cfg, cfg['confirmation_start'], Ukeire, finalists)
    save(out / 'confirmation.json', fresh)
    cells = {k: compare(fresh, k, 'ukeire') for k in finalists}
    delta = compare(fresh, 'fitted', 'v1')
    promoted = cells['fitted']['ci95'][1] < 0 and delta['ci95'][1] < 0
    report = dict(
        training=scores,
        selected=winner,
        confirmation=cells,
        fitted_vs_v1=delta,
        promoted='push-fold' if promoted else 'v1',
    )
    save(out / 'summary.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
