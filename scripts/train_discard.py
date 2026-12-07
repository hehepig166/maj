"""Train a discard scorer, screen it, then confirm a qualifying challenger on fresh walls."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, stdev

from maj.agents import Shanten
from maj.efficiency import DiscardModel, FEATURES, INITIAL, Ukeire
from maj.environment import play

ROOT = Path(__file__).resolve().parents[1]


def save(path, data):
    path.write_text(
        json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf8'
    )


def train(cfg):
    weights = list(INITIAL)
    momentum = [0.0] * len(weights)
    variance = [0.0] * len(weights)
    history = []
    batch = cfg['batch_size']
    for epoch in range(cfg['episodes'] // batch):
        gradient = [0.0] * len(weights)
        ranks = []
        for j in range(batch):
            n = epoch * batch + j
            seed = cfg['train_start'] + n
            seat = n % 4
            policy = DiscardModel(weights, Random(950000 + n))
            agents = [Shanten() for _ in range(4)]
            agents[seat] = policy
            rank = play(seed, agents)['ranks'][seat]
            ranks.append(rank)
            for k, g in enumerate(policy.gradient):
                gradient[k] += (2.5 - rank) * g / batch
        for k, g in enumerate(gradient):
            momentum[k] = 0.9 * momentum[k] + 0.1 * g
            variance[k] = 0.999 * variance[k] + 0.001 * g * g
            m = momentum[k] / (1 - 0.9 ** (epoch + 1))
            v = variance[k] / (1 - 0.999 ** (epoch + 1))
            weights[k] += cfg['learning_rate'] * m / (math.sqrt(v) + 1e-8)
        history.append(dict(epoch=epoch, ranks=ranks, weights=weights.copy()))
    return weights, history


def evaluate(cfg, start, opponent, factories):
    rows = []
    for seed in range(start, start + cfg['seed_blocks']):
        results = {}
        for name, factory in factories.items():
            games = []
            for seat in range(1 if factory is opponent else 4):
                seats = [opponent() for _ in range(4)]
                seats[seat] = factory()
                games.append(play(seed, seats))
            if factory is opponent:
                games *= 4  # Rotating an identical lineup produces the same match.
            results[name] = [
                dict(rank=game['ranks'][s], points=game['scores'][s])
                for s, game in enumerate(games)
            ]
        rows.append(dict(seed=seed, seats=results))
    return rows


def interval(deltas):
    if len(deltas) != 64:
        raise ValueError('This protocol uses 64 independent seed blocks')
    midpoint = mean(deltas)
    half = 1.99834 * stdev(deltas) / math.sqrt(len(deltas))
    return [midpoint - half, midpoint + half]


def compare(rows, name, ref):
    ranks, points, delta = [], [], []
    for row in rows:
        candidate = row['seats'][name]
        control = row['seats'][ref]
        ranks.extend(c['rank'] for c in candidate)
        points.extend(c['points'] for c in candidate)
        delta.append(mean(c['rank'] - r['rank'] for c, r in zip(candidate, control)))
    return dict(
        rank=mean(ranks),
        fourth=ranks.count(4) / len(ranks),
        points=mean(points),
        delta=mean(delta),
        ci95=interval(delta),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'out', type=Path, help='empty output directory for checkpoint and per-seat results'
    )
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('output directory must be empty')
    cfg = json.loads((ROOT / 'configs/discard_v1.json').read_text())
    weights, history = train(cfg)
    save(out / 'discard_v1.json', dict(features=FEATURES, weights=weights, version=1))
    save(out / 'training.json', dict(config=cfg, history=history))
    print('Completed training', flush=True)
    factories = {'shanten': Shanten, 'ukeire': Ukeire, 'learned': lambda: DiscardModel(weights)}
    rows = evaluate(cfg, cfg['development_start'], Shanten, factories)
    save(out / 'development.json', rows)
    summary = {name: compare(rows, name, 'shanten') for name in factories}
    summary['learned_vs_ukeire'] = compare(rows, 'learned', 'ukeire')
    selected = 'learned' if summary['learned_vs_ukeire']['ci95'][1] < 0 else 'ukeire'
    report = dict(development=summary, selected=selected, promoted='shanten')
    print('Development:', json.dumps(summary), flush=True)
    if summary[selected]['ci95'][1] < 0:
        finalists = {name: factories[name] for name in ('shanten', selected)}
        fresh = evaluate(cfg, cfg['confirmation_start'], Ukeire, finalists)
        save(out / 'confirmation.json', fresh)
        report['confirmation'] = {name: compare(fresh, name, 'shanten') for name in finalists}
        if report['confirmation'][selected]['ci95'][1] < 0:
            report['promoted'] = selected
    save(out / 'summary.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
