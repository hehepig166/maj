"""Train and evaluate a per-tile ron predictor on disjoint simulated hanchan."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import log, log1p
from pathlib import Path
from random import Random

from riichienv import ActionType as T

from maj.call_policy import MATCH_POLICIES
from maj.environment import engine, run_match
from maj.ron_risk import DEPTH, SAFE, RonRisk, recalibrate, tile_evidence, trained_predictor
from scripts.train_discard import save

WALL_STRIDE = 1024
LINEUP = ('hand-v1', 'value-defensive', 'value-context', 'calls-v2')
SPLITS = {
    'train': (190000, 1024),
    'calibration': (192000, 128),
    'selection': (193000, 128),
    'test': (194000, 256),
}


MIXED_SPLITS = {
    'train': (210000, 1024),
    'calibration': (212000, 128),
    'selection': (213000, 128),
    'test': (215000, 256),
    'original': (214000, 256),
}


class SilentOpponent:
    """Simulation variant. Keep optional riichi closed and retain all win choices."""

    def __init__(self, agent):
        self.agent = agent

    def act(self, d):
        if all(a.action_type != T.Riichi for a in d.legal):
            return self.agent.act(d)
        indices = [i for i, a in enumerate(d.legal) if a.action_type != T.Riichi]
        filtered = replace(d, legal=tuple(d.legal[i] for i in indices), trace=None)
        return indices[self.agent.act(filtered)]


def ron_claimants(game, seat, action):
    """Private training oracle. Never inspect a later draw or mutate the played game."""
    pending = game.clone().step({seat: action})
    return {
        s
        for s, raw in pending.items()
        if s != seat and any(a.action_type == T.Ron for a in raw.legal_actions())
    }


def generate(args):
    block_id, training, mixed = args
    seed = block_id * WALL_STRIDE
    game = engine(seed)
    agents = [MATCH_POLICIES[LINEUP[(block_id + s) % 4]]() for s in range(4)]
    if mixed:
        for offset in range((block_id // 4) % 3):
            seat = (block_id // 12 + offset) % 4
            agents[seat] = SilentOpponent(agents[seat])
    rng = Random(810000 + seed)
    totals, hits = Counter(), Counter()
    rows = []
    n = positives = decisions = multi_ron = 0

    def sample(d, i):
        nonlocal n, positives, decisions, multi_ron
        played = d.legal[i]
        if played.action_type != T.Discard or rng.randrange(12):
            return
        decisions += 1
        candidates = {a.tile // 4: a for a in d.legal if a.action_type == T.Discard}
        evidence = tile_evidence(d, candidates)
        opponents = [s for s in range(4) if s != d.seat]
        group = (
            'riichi'
            if any(d.riichi[s] for s in opponents)
            else 'open' if any(d.open_meld_counts[s] for s in opponents) else 'quiet'
        )
        for k, a in candidates.items():
            claimants = ron_claimants(game, d.seat, a)
            n += 1
            positives += bool(claimants)
            multi_ron += len(claimants) > 1
            paths = evidence[k]
            for s, path in zip(opponents, paths):
                if path == SAFE:
                    if s in claimants:
                        raise AssertionError(
                            f'Public safe tile offered ron: seed {seed}, seat {s}, kind {k}'
                        )
                elif training:
                    totals[path] += 1
                    hits[path] += s in claimants
            if not training:
                rows.append((paths, bool(claimants), group, played.tile // 4 == k))

    run_match(game, seed, agents, sample)
    hands = sum(e['type'] == 'start_kyoku' for e in game.mjai_log)
    if hands >= WALL_STRIDE:
        raise ValueError('Seed block exhausted')
    return (
        totals,
        hits,
        rows,
        Counter(
            hands=hands, candidates=n, positives=positives, decisions=decisions, multi_ron=multi_ron
        ),
    )


def collect(pool, name, splits, mixed):
    first, count = splits[name]
    totals, hits, counts = Counter(), Counter(), Counter()
    rows = []
    for ns, ys, records, stats in pool.map(
        generate, ((s, name == 'train', mixed) for s in range(first, first + count)), chunksize=4
    ):
        totals.update(ns)
        hits.update(ys)
        rows.extend(records)
        counts.update(stats)
    print(name, dict(counts), flush=True)
    return totals, hits, rows, counts


def fit(totals, hits, depth):
    ns, ys = Counter(), Counter()
    for path, n in totals.items():
        key = path >> (3 * (DEPTH - depth))
        while key:
            ns[key] += n
            ys[key] += hits[path]
            key >>= 3
    rates = {1: (ys[1] + 0.5) / (ns[1] + 1)}
    for key in sorted(ns):
        if key != 1 and ns[key] >= 12:
            parent = rates[key >> 3]
            rates[key] = (ys[key] + 64 * parent) / (ns[key] + 64)
    return RonRisk(rates, depth)


def fit_calibration(model, rows):
    # Newton updates for two-parameter logistic calibration on table-level labels.
    groups = Counter((model.from_paths(paths), win) for paths, win, _, _ in rows)
    data = [(p, log(p / (1 - p)), y, n) for (p, y), n in groups.items() if 0 < p < 1]
    slope, intercept = 1.0, 0.0
    for _ in range(12):
        ga = gb = 0.0
        aa = bb = 1e-6
        ab = 0.0
        for p, x, y, n in data:
            q = recalibrate(p, slope, intercept)
            g = n * (y - q)
            h = n * q * (1 - q)
            ga += g * x
            gb += g
            aa += h * x * x
            ab += h * x
            bb += h
        det = aa * bb - ab * ab
        da, db = (bb * ga - ab * gb) / det, (aa * gb - ab * ga) / det
        slope += da
        intercept += db
        if max(abs(da), abs(db)) < 1e-6:
            break
    return RonRisk(model.rates, model.depth, (slope, intercept))


def metrics(pairs):
    n = len(pairs)
    positives = sum(y for p, y in pairs)
    loss = sum(-log(max(p, 1e-12)) if y else -log1p(-min(p, 1 - 1e-12)) for p, y in pairs)
    return dict(
        n=n,
        positives=positives,
        observed=positives / n,
        predicted=sum(p for p, y in pairs) / n,
        brier=sum((p - y) ** 2 for p, y in pairs) / n,
        logloss=loss / n,
    )


def evaluate(rows, model, prior, detailed=False):
    pairs = [(model.from_paths(x) if model else prior, y) for x, y, _, _ in rows]
    result = dict(all=metrics(pairs))
    if detailed:
        for group in ('quiet', 'open', 'riichi', 'played'):
            selected = [
                pair
                for pair, (_, _, g, played) in zip(pairs, rows)
                if (played if group == 'played' else g == group)
            ]
            if selected:
                result[group] = metrics(selected)
        result['bins'] = []
        for low, high in zip((0, 0.01, 0.03, 0.05, 0.10, 0.20), (0.01, 0.03, 0.05, 0.10, 0.20, 1.01)):
            selected = [(p, y) for p, y in pairs if low <= p < high]
            if selected:
                result['bins'].append(dict(low=low, high=min(1.0, high), **metrics(selected)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument(
        '--silent-mix', action='store_true', help='train with zero to two persistent silent opponents'
    )
    args = parser.parse_args()
    splits = MIXED_SPLITS if args.silent_mix else SPLITS
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use a fresh output directory')
    with ProcessPoolExecutor(args.workers) as pool:
        totals, hits, _, train = collect(pool, 'train', splits, args.silent_mix)
        prior = train['positives'] / train['candidates']
        stage, shape = fit(totals, hits, 2), fit(totals, hits, DEPTH)
        _, _, cal, cal_counts = collect(pool, 'calibration', splits, args.silent_mix)
        models = dict(
            constant=None, stage=stage, geometry=shape, calibrated=fit_calibration(shape, cal)
        )
        _, _, dev, dev_counts = collect(pool, 'selection', splits, args.silent_mix)
        selection = {k: evaluate(dev, m, prior) for k, m in models.items()}
        winner = min(
            (k for k in models if k != 'constant'), key=lambda k: selection[k]['all']['logloss']
        )
        save(args.output / 'predictor.json', models[winner].dump())
        if args.silent_mix:
            models['frozen_v1'] = trained_predictor('ron_predictor_v1.json')
        _, _, test, test_counts = collect(pool, 'test', splits, args.silent_mix)
        held = {k: evaluate(test, m, prior, True) for k, m in models.items()}
        if args.silent_mix:
            _, _, original, original_counts = collect(pool, 'original', splits, False)
            original_metrics = {k: evaluate(original, m, prior, True) for k, m in models.items()}
    summary = dict(
        blocks=splits,
        wall_seed_stride=WALL_STRIDE,
        counts=dict(train=train, calibration=cal_counts, selection=dev_counts, test=test_counts),
        selected=winner,
        selection=selection,
        test=held,
        calibration=models['calibrated'].calibration,
    )
    if args.silent_mix:
        summary.update(original=original_metrics)
        summary['counts']['original'] = original_counts
    save(args.output / 'summary.json', summary)
    print('Selected', winner, {k: r['all']['logloss'] for k, r in held.items()}, flush=True)


if __name__ == '__main__':
    main()
