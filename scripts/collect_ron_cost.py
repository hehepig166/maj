"""Label distinct legal cuts with immediate ron and actual multi-ron settlement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random

import numpy as np
from riichienv import ActionType as T

from maj.call_policy import arena_scale_64, situational_riichi
from maj.efficiency import RED
from maj.environment import engine, run_match
from maj.hand_value import declaration_pending
from maj.ron_cost import evidence
from scripts.scale_discard_rollouts import atomic

SPLITS = {"train": (2100000, 1536), "dev": (2110000, 192), "test": (2120000, 384)}


def payment(game, seat, cut):
    trial = game.clone()
    responses = trial.step({seat: cut})
    moves = {}
    for other, raw in responses.items():
        legal = raw.legal_actions()
        ron = next((a for a in legal if a.action_type == T.Ron), None)
        if ron is not None:
            moves[other] = ron
    if not moves:
        return 0
    for other, raw in responses.items():
        if other not in moves:
            moves[other] = next(
                a for a in raw.legal_actions() if a.action_type == T.Pass
            )
    trial.step(moves)
    cost = game.scores()[seat] - trial.scores()[seat]
    if cost <= 0:
        raise ValueError("Ron failed to settle")
    return cost


def collect(block):
    seed = block * 1024
    game = engine(seed)
    rng = random.Random(seed)
    agents = [
        arena_scale_64() if (s + block) % 2 else situational_riichi() for s in range(4)
    ]
    rows = []

    def label(d, pick):
        if (
            d.legal[pick].action_type != T.Discard
            or declaration_pending(d)
            or rng.randrange(6)
            or len(d.legal) < 2
        ):
            return
        reps = {}
        for i, action in enumerate(d.legal):
            if action.action_type == T.Discard:
                reps.setdefault((action.tile // 4, action.tile in RED), i)
        indices = list(reps.values())
        if len(indices) < 2:
            return
        features = evidence(d, indices)
        threat = (
            2
            if any(d.riichi)
            else int(any(n for s, n in enumerate(d.open_meld_counts) if s != d.seat))
        )
        for i, row in zip(indices, features):
            cost = payment(game, d.seat, d.legal[i])
            if cost and not row[0]:
                raise ValueError("Impossible ron on a proven safe tile")
            rows.append([*row, cost, threat, block])

    run_match(game, seed, agents, label)
    return rows


def shard(job):
    root, start = job
    path = root / f"{start}.npz"
    if path.exists():
        return
    rows = [r for block in range(start, start + 8) for r in collect(block)]
    atomic(
        path, lambda f: np.savez_compressed(f, rows=np.array(rows, dtype=np.float32))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    jobs = [
        (a.root / name, b)
        for name, (start, n) in SPLITS.items()
        for b in range(start, start + n, 8)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(shard, jobs), 1):
            if i % 16 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)
