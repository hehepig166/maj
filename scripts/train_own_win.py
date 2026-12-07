"""Fit and validate a three-outcome tenpai forecast on disjoint wall blocks."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path

from riichienv import ActionType as T, calculate_shanten
from maj.call_policy import MATCH_POLICIES
from maj.environment import engine, run_match
from maj.hand_value import declaration_pending, wait_profile
from maj.own_win import WinForecast, context
from scripts.train_discard import save
from scripts.train_ron_predictor import SilentOpponent, WALL_STRIDE


def observations(block):
    seed = block * WALL_STRIDE
    policies = ('ron-risk', 'value-context', 'hand-v1', 'value-defensive')
    agents = [MATCH_POLICIES[policies[(block + s) % 4]]() for s in range(4)]
    if block % 2:
        for s in ((block // 2) % 4, (block // 2 + 1) % 4):
            agents[s] = SilentOpponent(agents[s])
    game = engine(seed)
    hands = {}

    def capture(d, chosen):
        key = (d.round_wind, d.hand_index, d.honba, d.dealer)
        records = hands.setdefault(key, [[], [], [], []])[d.seat]
        action = d.legal[chosen]
        if action.action_type != T.Discard:
            return
        tiles = list(d.hand)
        tiles.remove(action.tile)
        if calculate_shanten(tiles) != 0:
            if records and records[-1] is not None:
                records.append(None)
            return
        riichi = declaration_pending(d)
        known = set(d.hand).union(d.indicators, d.meld_tiles, *d.discards)
        wait = wait_profile(d, action.tile, known, riichi)
        signature = (wait.waits, riichi, d.open_meld_counts[d.seat])
        records.append((signature, context(d, wait, riichi), wait.furiten))

    run_match(game, seed, agents, capture)
    endings = []
    for event in game.mjai_log:
        if event['type'] == 'start_kyoku':
            endings.append({})
        elif event['type'] == 'hora':
            seat = event['actor']
            endings[-1][seat] = 2 if seat == event['target'] else 1
    assert len(endings) == len(hands) < WALL_STRIDE
    counts = Counter()
    for players, wins in zip(hands.values(), endings, strict=True):
        for seat, records in enumerate(players):
            outcome = wins.get(seat, 0)
            terminal = records[-1][0] if records and records[-1] is not None else None
            for record in reversed(records):
                if record is None:
                    outcome = 0
                    continue
                signature, ctx, furiten = record
                if signature != terminal:
                    outcome = 0
                # Estimate ordinary wins on tiles currently eligible for that route.
                eligible = outcome == 0 or ctx[outcome] > 0
                counts[ctx, furiten, outcome if eligible else 0] += 1
    return counts


def fit(rows, depth):
    counts = defaultdict(Counter)
    for (ctx, _, outcome), n in rows.items():
        for i in range(depth + 1):
            counts[ctx[:i]][outcome] += n
    rates = {}
    for key in sorted(counts, key=len):
        observed = counts[key]
        total = sum(observed.values())
        if key and total < 12:
            continue
        parent = rates.get(key[:-1], (1 / 3, 1 / 3))
        rates[key] = tuple((observed[i] + 32 * p) / (total + 32) for i, p in enumerate(parent, 1))
    return WinForecast(depth, rates)


def metrics(rows, model, subset=lambda ctx, furiten: True):
    count = wins = predicted = brier = loss = 0
    for (ctx, furiten, y), n in rows.items():
        if not subset(ctx, furiten):
            continue
        r, t = model.predict(ctx) if isinstance(model, WinForecast) else model
        probs = (1 - r - t, r, t)
        loss -= n * log(max(probs[y], 1e-12))
        brier += n * sum((p - (y == k)) ** 2 for k, p in enumerate(probs))
        wins += n * (y != 0)
        predicted += n * (r + t)
        count += n
    return dict(
        n=count,
        observed=wins / count,
        predicted=predicted / count,
        logloss=loss / count,
        brier=brier / count,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        p.error('Use an empty output directory.')
    with ProcessPoolExecutor(args.workers) as pool:

        def collect(first, n):
            counts = Counter()
            for r in pool.map(observations, range(first, first + n), chunksize=4):
                counts.update(r)
            return counts

        train = collect(240000, 1024)
        stage, full = fit(train, 2), fit(train, 5)
        models = dict(constant=stage.rates[()], stage=stage, full=full)
        dev = collect(242000, 128)
        selection = {k: metrics(dev, m) for k, m in models.items()}
        selected = min(('stage', 'full'), key=lambda k: selection[k]['logloss'])
        save(args.output / 'forecast.json', models[selected].dump())
        test = collect(243000, 256)
    groups = dict(
        all=lambda c, f: True,
        furiten=lambda c, f: f,
        narrow=lambda c, f: c[1] in (1, 2),
        wide=lambda c, f: c[1] >= 3,
    )
    results = {k: {g: metrics(test, m, cond) for g, cond in groups.items()} for k, m in models.items()}
    save(
        args.output / 'summary.json',
        dict(selected=selected, training_rows=sum(train.values()), selection=selection, test=results),
    )
    print(selected, results[selected], flush=True)


if __name__ == '__main__':
    main()
