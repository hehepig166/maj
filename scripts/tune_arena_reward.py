"""Compare terminal placement rewards with a frozen arena imitation policy as anchor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.nn import functional as F
from riichienv import GameRule, RiichiEnv

from maj.arena_discard import ArenaDiscard, eligible, inputs
from maj.environment import run_match
from scripts.train_arena_discards import UTILITY, play_block


class SamplingPolicy(ArenaDiscard):
    def __init__(self, checkpoint, seed):
        super().__init__(checkpoint)
        self.rng = random.Random(seed)
        self.trajectory = []

    def act(self, decision):
        if not eligible(decision):
            return self.base.act(decision)
        indices, rows, _ = inputs(decision, self.base)
        if len(rows) == 1:
            return indices[0]
        x = torch.tensor(rows, dtype=torch.float32)
        with torch.inference_mode():
            logits = self.model(x[None], torch.ones(1, len(rows), dtype=torch.bool))
            probabilities = logits[0].softmax(0).tolist()
        pick = self.rng.choices(range(len(rows)), weights=probabilities)[0]
        self.trajectory.append((x.numpy(), pick))
        return indices[pick]


def rollout(job):
    checkpoint, block = job
    seat = block % 4
    seed = block * 1024
    policy = SamplingPolicy(checkpoint, seed + 73)
    actors = [policy.base] * 4
    actors[seat] = policy
    game = RiichiEnv(seed=seed, game_mode="4p-red-half", rule=GameRule.default_tenhou())
    place = run_match(game, seed, actors)["ranks"][seat]
    n = len(policy.trajectory)
    if n == 0:
        return place, None
    width = policy.trajectory[0][0].shape[-1]
    x = np.zeros((n, 14, width), dtype=np.float32)
    mask = np.zeros((n, 14), dtype=bool)
    picks = np.empty(n, dtype=np.int64)
    for i, (rows, pick) in enumerate(policy.trajectory):
        x[i, : len(rows)] = rows
        mask[i, : len(rows)] = True
        picks[i] = pick
    return place, (x, mask, picks)


def tune(root, name, rewards, pool):
    current = root / (name + ".pt")
    shutil.copyfile(root / "parent.pt", current)
    policy = ArenaDiscard(current).model
    anchor = ArenaDiscard(current).model
    payload = torch.load(current, weights_only=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.0002)
    with (root / (name + "-training.jsonl")).open("w") as log:
        for update in range(32):
            blocks = range(1410000 + 32 * update, 1410000 + 32 * (update + 1))
            batch = list(pool.map(rollout, [(current, block) for block in blocks]))
            returns = np.array([rewards[rank - 1] for rank, _ in batch])
            optimizer.zero_grad()
            losses = []
            for value, (_, arrays) in zip(returns, batch):
                if arrays is None:
                    continue
                x, mask, picks = map(torch.from_numpy, arrays)
                logp = policy(x, mask).log_softmax(-1)
                with torch.no_grad():
                    old = anchor(x, mask).log_softmax(-1)
                kl = (logp.exp() * (logp - old)).sum(-1)
                chosen = logp.gather(1, picks[:, None]).squeeze(1)
                loss = (-(value - returns.mean()) * chosen + 0.05 * kl).sum() / len(
                    batch
                )
                loss.backward()
                losses.append(loss.item())
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            payload["state"] = policy.state_dict()
            torch.save(payload, current)
            row = dict(
                update=update + 1,
                blocks=list(blocks),
                ranks=[r for r, _ in batch],
                reward=float(returns.mean()),
                loss=sum(losses),
                grad_norm=float(norm),
            )
            print(json.dumps(row), file=log, flush=True)
            if (update + 1) % 8 == 0:
                print(name, update + 1, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.parent, args.root / "parent.pt")
    with ProcessPoolExecutor(args.workers) as pool:
        tune(args.root, "neutral", (1, 1 / 3, -1 / 3, -1), pool)
        tune(args.root, "first", UTILITY, pool)
        names = ["parent", "neutral", "first"]
        jobs = [(args.root, b, names) for b in range(1420000, 1420256)]
        with gzip.open(args.root / "playing.jsonl.gz", "wt") as f:
            for row in pool.map(play_block, jobs):
                print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
