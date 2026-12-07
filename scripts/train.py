import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from math import sqrt

from maj.agents import Shanten
from maj.linear import LinearAgent
from maj.environment import play


def match(seed, seat, agent):
    lineup = [Shanten() for _ in range(4)]
    lineup[seat] = agent
    return play(seed, lineup)


def train(config):
    weights = [0.0] * 5
    initial = weights.copy()
    rng = Random(config['policy_seed'])
    train_ranks = []
    for n in range(config['episodes']):
        seat = n % 4
        policy = LinearAgent(weights, rng)
        rank = match(config['train_first'] + n, seat, policy)['ranks'][seat]
        train_ranks.append(rank)
        for j, gradient in enumerate(policy.gradient):
            weights[j] += config['learning_rate'] * (2.5 - rank) * gradient
    rows, differences = [], []
    if config['eval_blocks'] != 16:
        raise ValueError('The interval uses 15 degrees of freedom')
    for seed in range(config['eval_first'], config['eval_first']+config['eval_blocks']):
        block = []
        for seat in range(4):
            control = match(seed, seat, LinearAgent(initial))
            trained = match(seed, seat, LinearAgent(weights))
            rows.append(dict(seat=seat, initial=control, trained=trained))
            block.append(trained['ranks'][seat] - control['ranks'][seat])
        differences.append(mean(block))
    delta = mean(differences)
    margin = 2.13145 * stdev(differences)/sqrt(len(differences))
    return dict(config=config, weights=weights, train_ranks=train_ranks, delta=delta,
                ci95=[delta-margin, delta+margin], rows=rows)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1] / 'configs/rank_gradient.json'
    print(json.dumps(train(json.loads(path.read_text())), indent=2))
