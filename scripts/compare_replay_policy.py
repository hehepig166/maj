"""Compare the original replay's linear policy with its trained successor."""

import argparse
import json
from pathlib import Path

from maj.agents import Shanten
from maj.efficiency import DiscardModel, PushFold, Ukeire
from maj.environment import play
from maj.linear import LinearAgent
from scripts.train_discard import ROOT, compare, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('output directory must be empty')
    old_weights = json.loads((ROOT / 'data/scores/rank-gradient.json').read_text())['weights']
    model = ROOT / 'data/policies/discard_v1.json'
    guard = ROOT / 'data/policies/push_fold.json'
    rows = []
    for seed in range(60000, 60064):
        cells = {'linear': [], 'discard-v1': []}
        for seat in range(4):
            for name in cells:
                candidate = (
                    LinearAgent(old_weights)
                    if name == 'linear'
                    else DiscardModel.from_checkpoint(model)
                )
                agents = [candidate, Ukeire(), PushFold.from_checkpoint(guard), Shanten()]
                agents = agents[-seat:] + agents[:-seat]
                result = play(seed, agents)
                cells[name].append(dict(rank=result['ranks'][seat], points=result['scores'][seat]))
        rows.append(dict(seed=seed, seats=cells))
    save(out / 'games.json', rows)
    report = {name: compare(rows, name, 'linear') for name in ('linear', 'discard-v1')}
    save(out / 'summary.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
