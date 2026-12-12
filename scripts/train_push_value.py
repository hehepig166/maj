"""Matched hand continuations for deciding whether to push a risky discard."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np

from maj.call_policy import arena_scale_64, situational_riichi
from maj.environment import DiscardHistory, engine, observe
from maj.push_value import alternatives, considered
from maj.ron_cost import unpack
from scripts.scale_discard_rollouts import (
    atomic,
    live_wall,
    finish_hand,
    immutable,
    digest,
)
from scripts.train_paired_discards import hand_key, seats, step
from scripts.fit_discard_scaling import save_json

SPLITS = {"train": (2130000, 1536), "dev": (2140000, 192)}


def sample(block, risk):
    seed = block * 1024
    rng = random.Random(seed)
    pair = seats(block, bool((block // 3) % 2))
    actors = [arena_scale_64() if i in pair else situational_riichi() for i in range(4)]
    game = engine(seed)
    pending = game.reset(seed=seed)
    tracker = DiscardHistory()
    taken = {}
    rows = []
    while not game.done():
        key = hand_key(game)
        if len(pending) == 1:
            seat = next(iter(pending))
            d = observe(pending[seat], history=tracker)
            if seat in pair and seat not in taken and considered(d):
                choice, candidates = alternatives(d, actors[seat], risk)
                original = next(c for c in candidates if c["i"] == choice)
                other = [c for c in candidates if c["i"] != choice]
                if other:
                    safe = max(other, key=lambda c: c["prior"] - c["cost"] / 100.0)
                    attack = max(other, key=lambda c: c["prior"] + c["gain"] / 400.0)
                    ready = [
                        c
                        for c in other
                        if c["declare"] != original["declare"] and c["distance"] == 0
                    ]
                    if ready:
                        attack = max(ready, key=lambda c: c["prior"])
                    selected = [original, safe]
                    if attack != safe:
                        selected.append(attack)
                    elif len(other) > 1:
                        selected.append(
                            max(
                                (c for c in other if c != safe),
                                key=lambda c: c["prior"],
                            )
                        )
                    for c in selected:
                        if c["declare"]:
                            after = game.clone().step({seat: d.legal[c["i"]]})
                            actual = observe(after[seat], history=tracker)
                            picked = actual.legal[actors[seat].act(actual)]
                            if picked.tile != d.legal[c["cut"]].tile:
                                raise ValueError("Inconsistent declaration cut")
                    shuffled = game.clone()
                    shuffled.wall = live_wall(game, rng)
                    points = np.array(
                        [
                            [
                                finish_hand(
                                    state,
                                    pending,
                                    tracker,
                                    actors,
                                    seat,
                                    d.legal[c["i"]],
                                )
                                for c in selected
                            ]
                            for state in (game, shuffled)
                        ]
                    )
                    taken[seat] = points[0, 0]
                    for j, alt in enumerate(selected[1:], 1):
                        x = np.subtract(
                            alt["offense"] + alt["defense"],
                            original["offense"] + original["defense"],
                        )
                        rows.append(
                            [
                                block,
                                len(original["offense"]),
                                float(any(d.riichi)),
                                float(any(c["declare"] for c in selected)),
                                (points[:, j] - points[:, 0]).mean() / 1000,
                                *x,
                            ]
                        )
        pending = step(game, pending, tracker, actors)
        if game.done() or key != hand_key(game):
            if any(game.scores()[s] != pts for s, pts in taken.items()):
                raise ValueError("Native hand failed to reproduce")
            taken.clear()
    return rows


def shard(job):
    folder, b, params = job
    path = folder / f"{b}.npz"
    if not path.exists():
        risk = unpack(params)
        rows = [r for block in range(b, b + 8) for r in sample(block, risk)]
        atomic(path, lambda f: np.savez_compressed(f, rows=np.array(rows, dtype=float)))


def fit(root, params):
    samples = []
    for split, (start, n) in SPLITS.items():
        arrays = []
        for block in range(start, start + n, 8):
            with np.load(root / split / f"{block}.npz") as data:
                arrays.append(data["rows"])
        samples.append(np.concatenate(arrays))
    train, dev = samples
    report = dict(
        train=len(train),
        dev=len(dev),
        riichi_pairs=int(train[:, 2].sum()),
        declaration_pairs=int(train[:, 3].sum()),
        zero_mse=float(np.mean(dev[:, 4] ** 2)),
    )
    save_json(root / "risk.json", dict(risk=params, scale=4.0, weights=[]))
    for name, width in (
        ("offense", int(train[0, 1])),
        ("combined", train.shape[1] - 5),
    ):
        x, y = train[:, 5 : 5 + width], train[:, 4]
        weights = {}
        errors = {}
        for reg in (5, 50, 500, 5000):
            w = np.linalg.solve(x.T @ x + reg * np.eye(width), x.T @ y)
            weights[reg] = w
            errors[reg] = float(np.mean((dev[:, 5 : 5 + width] @ w - dev[:, 4]) ** 2))
        best = min(errors, key=errors.get)
        report[name] = dict(mse=errors, selected=best)
        for scale in ([4] if name == "offense" else [4, 12]):
            save_json(
                root / f"{name}-{scale}.json",
                dict(risk=params, scale=scale, weights=weights[best].tolist()),
            )
    save_json(root / "fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("risk", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    immutable(
        a.root / "config.json",
        dict(
            risk=digest(a.risk),
            code=digest(Path(__file__)),
            features=digest(Path("maj/push_value.py")),
        ),
    )
    params = json.loads(a.risk.read_text())
    jobs = [
        (a.root / split, b, params)
        for split, (start, n) in SPLITS.items()
        for b in range(start, start + n, 8)
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(shard, jobs), 1):
            if i % 16 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)
    fit(a.root, params)
