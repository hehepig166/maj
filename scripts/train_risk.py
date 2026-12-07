"""Fit structural wait risk using private simulator labels and public actor inputs."""

import argparse
from collections import defaultdict
from functools import partial
from math import log, sqrt
from pathlib import Path
from statistics import mean, stdev
from riichienv import ActionType as T, HandEvaluator
from maj.call_policy import champion
from maj.efficiency import dora_kind, unseen_counts
from maj.environment import engine, run_match
from maj.risk import PassedTiles, RiskPolicy, probability, risk_features
from scripts.train_calls import metrics
from scripts.train_discard import evaluate, save


def dataset(first, count):
    groups = defaultdict(lambda: [0, 0])
    for seed in range(first, first + count):
        g = engine(seed)
        passed = [PassedTiles() for _ in range(4)]

        def label(d, i):
            history = passed[d.seat]
            history.update(d.events)
            threats = [s for s in range(4) if s != d.seat and d.riichi[s]]
            if not threats or d.riichi[d.seat] or d.legal[i].action_type != T.Discard:
                return
            unseen = unseen_counts(d)
            indicators = {dora_kind(t) for t in d.indicators}
            kinds = {a.tile // 4 for a in d.legal if a.action_type == T.Discard}
            for s in threats:
                # Private simulator state is used only here to construct the target.
                waits = set(HandEvaluator(g.hands[s], g.melds[s]).get_waits())
                river = {t // 4 for t in d.discards[s]}
                if river.intersection(waits):
                    waits.clear()
                safe = river | history.safe[s]
                for k in kinds - safe:
                    f = risk_features(k, unseen, safe, indicators, len(d.discards[s]))
                    groups[f][0] += 1
                    groups[f][1] += int(k in waits)

        run_match(g, seed, [champion() for _ in range(4)], label)
    return groups


def fit(groups):
    n = sum(row[0] for row in groups.values())
    positives = sum(row[1] for row in groups.values())
    bias = log(positives / (n - positives))
    w = [bias] + [0.0] * (len(next(iter(groups))) - 1)
    m = [0.0] * len(w)
    v = m.copy()
    for epoch in range(1, 121):
        grad = [0.0] * len(w)
        for f, (num, hit) in groups.items():
            err = (num * probability(w, f) - hit) / n
            for j, x in enumerate(f):
                grad[j] += err * x
        for j, g in enumerate(grad):
            g += 0.0002 * w[j] if j else 0
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            w[j] -= 0.065 * (m[j] / (1 - 0.9**epoch)) / (sqrt(v[j] / (1 - 0.999**epoch)) + 1e-8)
    return w, [bias] + [0.0] * (len(w) - 1)


def diagnostics(groups, w):
    n = sum(t for t, h in groups.values())
    loss = brier = 0.0
    for f, (t, h) in groups.items():
        p = probability(w, f)
        loss -= h * log(p) + (t - h) * log(1 - p)
        brier += h * (1 - p) ** 2 + (t - h) * p * p
    return dict(
        n=n, positives=sum(h for t, h in groups.values()), logloss=loss / n, brier=brier / n
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error('use an empty output directory')
    groups = dataset(76000, 1024)
    w, prior = fit(groups)
    held = dataset(77500, 256)
    diag = {name: diagnostics(held, ws) for name, ws in [('fitted', w), ('constant', prior)]}
    save(
        out / 'risk.json', dict(weights=w, diag=diag, train_rows=sum(t for t, h in groups.values()))
    )
    print('Prediction:', diag, flush=True)
    factories = {str(k): partial(RiskPolicy, w, k) for k in (1, 3, 6)}
    rows = evaluate(dict(seed_blocks=48), 78000, champion, factories)
    save(out / 'training.json', rows)
    scores = {k: metrics(rows, k) for k in factories}
    winner = min(scores, key=lambda k: (scores[k]['rank'], scores[k]['fourth']))
    rows = evaluate(
        dict(seed_blocks=128), 79000, champion, dict(base=champion, risk=factories[winner])
    )
    save(out / 'confirmation.json', rows)
    delta = [
        mean(x['rank'] - y['rank'] for x, y in zip(r['seats']['risk'], r['seats']['base']))
        for r in rows
    ]
    avg = mean(delta)
    half = 1.97882 * stdev(delta) / sqrt(len(delta))
    report = dict(
        fitting=scores,
        cost=int(winner),
        risk=metrics(rows, 'risk'),
        base=metrics(rows, 'base'),
        delta=avg,
        ci95=[avg - half, avg + half],
        promote=avg + half < 0,
    )
    save(out / 'summary.json', report)
    print(report)


if __name__ == '__main__':
    main()
