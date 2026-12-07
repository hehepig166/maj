"""Fit the weight of a frozen immediate-ron feature and test on independent lineups."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from maj.call_policy import MATCH_POLICIES, POLICIES, hand_v1
from maj.environment import engine, run_match
from maj.full_discard import FullDiscard, RON_FEATURES
from maj.ron_risk import trained_predictor
from scripts.fit_deal_in_penalty import count_outcomes, paired, summarize
from scripts.train_discard import save
from scripts.train_ron_predictor import SilentOpponent, WALL_STRIDE

COSTS = {'mild': (2.0, 0.0), 'medium': (5.0, 0.0), 'strong': (10.0, 0.0), 'context': (5.0, 2.5)}
V1 = 'ron_predictor_v1.json'


def risk_checkpoint(cell, filename):
    base = json.loads((POLICIES / 'value_defensive.json').read_text())
    cost, extra = COSTS[cell]
    base.update(features=RON_FEATURES, weights=[*base['weights'], -cost, -extra], ron_model=filename)
    return base


def block(args):
    block_id, cells, opponent, silent = args
    seed = block_id * WALL_STRIDE
    results = {}
    for name, data in cells.items():
        if name == 'base':
            candidate = MATCH_POLICIES['value-defensive']()
        else:
            candidate = FullDiscard(
                data['weights'],
                data['temperature'],
                hand_v1(),
                ron_model=trained_predictor(data['ron_model']),
            )
            candidate.compare_chi_shapes = True
        seats = []
        for seat in range(4):
            agents = [MATCH_POLICIES[opponent]() for _ in range(4)]
            if silent:
                for offset in range(1 + block_id % 2):
                    other = (seat + 1 + ((block_id // 2 + offset) % 3)) % 4
                    agents[other] = SilentOpponent(agents[other])
            agents[seat] = candidate
            game = engine(seed)
            result = run_match(game, seed, agents)
            outcomes = count_outcomes(game.mjai_log, seat)
            if outcomes['hands'] >= WALL_STRIDE:
                raise ValueError('Seed block exhausted')
            seats.append(dict(**outcomes, points=result['scores'][seat], place=result['ranks'][seat]))
        results[name] = seats
    return dict(block=block_id, seed=seed, cells=results)


def evaluate(pool, start, n, cells, opponent, *, silent=False):
    return list(pool.map(block, ((s, cells, opponent, silent) for s in range(start, start + n))))


def comparison(rows, winner, critical, reference='base'):
    deltas = dict(
        paired(rows, winner, key, measure, per_hand=per_hand, reference=reference, critical=critical)
        for key, measure, per_hand in [
            ('deal_in_rate', 'deal_ins', True),
            ('win_rate', 'wins', True),
            ('place', 'place', False),
            ('points', 'points', False),
            ('ron_paid_per_game', 'paid', False),
        ]
    )
    return dict(base=summarize(rows, reference), candidate=summarize(rows, winner), paired=deltas)


def compare_silent(pool, output, previous_policy):
    v1 = json.loads(previous_policy.read_text())
    v2 = dict(v1, ron_model='ron_predictor_v2.json')
    cells = {'base': None, 'v1': v1, 'v2': v2}
    results = {}
    for group, start in [('silent', 216000), ('original', 218000)]:
        rows = evaluate(pool, start, 256, cells, 'hand-v1', silent=group == 'silent')
        save(output / f'{group}.json', rows)
        results[group] = {
            f'{name}_vs_{ref}': comparison(rows, name, 1.96931, ref)
            for name, ref in [('v1', 'base'), ('v2', 'base'), ('v2', 'v1')]
        }
    save(output / 'policy.json', v2)
    save(output / 'summary.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument(
        '--compare-silent',
        metavar='FITTED_POLICY',
        type=Path,
        help='fix the earlier policy weights and compare both predictors on two independent lineups',
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('use an empty output directory')
    with ProcessPoolExecutor(args.workers) as pool:
        if args.compare_silent:
            compare_silent(pool, args.output, args.compare_silent)
            return
        cells = {'base': None, **{name: risk_checkpoint(name, V1) for name in COSTS}}
        dev = evaluate(pool, 200000, 96, cells, 'hand-v1')
        fit = {k: summarize(dev, k) for k in ['base', *COSTS]}
        winner = min(COSTS, key=lambda k: (-fit[k]['objective'], fit[k]['place'], sum(COSTS[k])))
        print('Selected', winner, flush=True)
        save(args.output / 'development.json', dev)
        save(args.output / 'policy.json', risk_checkpoint(winner, V1))
        finalists = {name: cells[name] for name in ('base', winner)}
        test = evaluate(pool, 202000, 512, finalists, 'hand-v1')
        save(args.output / 'confirmation.json', test)
        transfer = evaluate(pool, 204000, 128, finalists, 'value-defensive')
        save(args.output / 'transfer.json', transfer)
    result = dict(
        selected=winner,
        development=fit,
        confirmation=comparison(test, winner, 1.96462),
        transfer=comparison(transfer, winner, 1.97882),
    )
    save(args.output / 'summary.json', result)
    print(result['confirmation']['paired'], flush=True)


if __name__ == '__main__':
    main()
