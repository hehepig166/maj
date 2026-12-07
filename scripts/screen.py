"""Four starting seats per wall seed, with one shared all-control game."""
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

from maj.agents import DrawDiscard, Shanten
from maj.environment import play


def run(first_seed, seed_count):
    if seed_count != 16:
        raise ValueError("This protocol uses 16 seed blocks (15 degrees of freedom)")
    rows, deltas, ranks, scores = [], [], [], []
    for seed in range(first_seed, first_seed + seed_count):
        control = play(seed, [DrawDiscard() for _ in range(4)])
        block = []
        for seat in range(4):
            lineup = [DrawDiscard() for _ in range(4)]
            lineup[seat] = Shanten()
            game = play(seed, lineup)
            rank = game['ranks'][seat]
            ranks.append(rank)
            scores.append(game['scores'][seat])
            block.append(game)
        rows.append(dict(control=control, challenger_by_seat=block))
        deltas.append(mean(g['ranks'][s] - control['ranks'][s] for s, g in enumerate(block)))
    delta = mean(deltas)
    margin = 2.13145 * stdev(deltas) / sqrt(seed_count)
    return dict(mean_rank=mean(ranks), fourth_rate=ranks.count(4)/len(ranks),
                mean_points=mean(scores), delta=delta, ci95=[delta-margin, delta+margin], rows=rows)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[1] / "configs/shanten_screen.json"
    print(json.dumps(run(**json.loads(config.read_text())), indent=2))
