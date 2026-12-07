"""Train the call policy's discards with settled hand returns and terminal placement."""

import argparse
import json
from functools import partial
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev

from maj.call_policy import CallPolicy, champion
from maj.efficiency import FEATURES
from maj.environment import play
from scripts.train_calls import metrics
from scripts.train_discard import evaluate, save


class HandReturns:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_points = None
        self.hands = []

    def close_hand(self, points):
        if self.start_points is not None:
            reward = max(-2.0, min(2.0, (points - self.start_points) / 8000))
            self.hands.append((reward, self.gradient))
        self.gradient = [0.0] * len(self.weights)
        self.start_points = points

    def act(self, d):
        for event in d.events:
            if '"start_kyoku"' in event:
                deal = json.loads(event)
                if deal['type'] == 'start_kyoku':
                    self.close_hand(deal['scores'][d.seat])
        return super().act(d)


class TrainingSeat(HandReturns, CallPolicy):
    temperature = 0.45

    def __init__(self, weights, base, seed):
        super().__init__(weights, base.tanyao, base.value_gain)
        self.rng = Random(seed)


def train(out, base):
    weights = list(base.weights)
    momentum = [0.0] * len(weights)
    variance = momentum.copy()
    checkpoints = {}
    history = []
    batch = 64
    for epoch in range(1, 129):
        gradient = [0.0] * len(weights)
        ranks = []
        for j in range(batch):
            n = (epoch - 1) * batch + j
            actor = n % 4
            policy = TrainingSeat(weights, base, 380000 + n)
            agents = [base] * 4  # The frozen deterministic baseline has no per-seat state.
            agents[actor] = policy
            result = play(80000 + n, agents)
            rank = result['ranks'][actor]
            policy.close_hand(result['scores'][actor])
            ranks.append(rank)
            for reward, hand_gradient in policy.hands:
                advantage = reward + 0.25 * (2.5 - rank)
                for k, value in enumerate(hand_gradient):
                    gradient[k] += value * advantage / batch
        for k, g in enumerate(gradient):
            momentum[k] = 0.9 * momentum[k] + 0.1 * g
            variance[k] = 0.999 * variance[k] + 0.001 * g * g
            weights[k] += (
                0.025
                * (momentum[k] / (1 - 0.9**epoch))
                / (sqrt(variance[k] / (1 - 0.999**epoch)) + 1e-8)
            )
        history.append(dict(matches=epoch * batch, rank=mean(ranks), weights=weights.copy()))
        if epoch * batch in (1024, 4096, 8192):
            checkpoints[str(epoch * batch)] = weights.copy()
            save(out / 'training.json', history)
            print('Checkpoint', epoch * batch, weights, flush=True)
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('use an empty output directory')
    base = champion()
    weights = train(out, base)
    cells = {n: partial(CallPolicy, w, base.tanyao, base.value_gain) for n, w in weights.items()}
    development = evaluate(dict(seed_blocks=96), 90000, champion, cells)
    save(out / 'development.json', development)
    fitting = {n: metrics(development, n) for n in cells}
    winner = min(cells, key=lambda n: (fitting[n]['rank'], fitting[n]['fourth'], int(n)))
    save(out / 'policy.json', dict(version=1, features=FEATURES, weights=weights[winner],
                                   temperature=TrainingSeat.temperature))
    rows = evaluate(dict(seed_blocks=256), 91000, champion, dict(base=champion, hand=cells[winner]))
    save(out / 'confirmation.json', rows)
    delta = [
        mean(c['rank'] - b['rank'] for c, b in zip(r['seats']['hand'], r['seats']['base']))
        for r in rows
    ]
    avg = mean(delta)
    half = 1.96931 * stdev(delta) / sqrt(len(delta))
    summary = dict(
        fitting=fitting,
        checkpoint=winner,
        hand=metrics(rows, 'hand'),
        base=metrics(rows, 'base'),
        delta=avg,
        ci95=[avg - half, avg + half],
        promote=avg + half < 0,
    )
    save(out / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
