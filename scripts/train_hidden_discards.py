"""Sample shared hidden-hand futures and fit a public discard-value correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import random

import numpy as np
import torch
from riichienv import calculate_shanten

from maj.arena_discard import eligible, inputs, public_value_features
from maj.environment import DiscardHistory, engine, observe
from scripts.fit_discard_scaling import save_json, save_pt
from scripts.fit_discard_value import estimate
from scripts.scale_discard_rollouts import atomic, digest, immutable
from scripts.train_paired_discards import hand_key, lineup, seats, step

SPLITS = {"train": (2010000, 2048), "dev": (2020000, 256)}
SCALES = (4, 16, 64)


def hidden_future(game, seat, rng):
    trial = game.clone()
    hands = trial.hands
    wall = trial.wall
    changed = 0
    for opp, hand in enumerate(hands):
        if opp == seat or len(wall) <= 14:
            continue
        distance = calculate_shanten(hand)
        accepted = 0
        for _ in range(24):
            a, b = rng.randrange(len(hand)), rng.randrange(14, len(wall))
            if hand[a] // 4 == wall[b] // 4:
                continue
            hand[a], wall[b] = wall[b], hand[a]
            if calculate_shanten(hand) == distance:
                accepted += 1
                if accepted == 3:
                    break
            else:
                hand[a], wall[b] = wall[b], hand[a]
        hand.sort()
        changed += accepted
    live = wall[14:]
    rng.shuffle(live)
    trial.hands = hands
    trial.wall = wall[:14] + live
    return trial, changed


def outcome(state, pending, tracker, actors, seat, action):
    g = state.clone()
    history = deepcopy(tracker)
    key = hand_key(g)
    following = step(g, pending, history, actors, (seat, action))
    while not g.done() and hand_key(g) == key:
        following = step(g, following, history, actors)
    # Read only the just-settled hand, which can include multiple ron events.
    log = g.mjai_log
    end = len(log)
    while end and log[end - 1]["type"] in ("start_kyoku", "tsumo", "end_game"):
        end -= 1
    win = deal = False
    for event in reversed(log[:end]):
        if event["type"] == "start_kyoku":
            break
        if event["type"] == "hora":
            win |= event["actor"] == seat
            deal |= event["target"] == seat and event["actor"] != seat
    return g.scores()[seat], int(win), int(deal)


def collect_wall(path, block):
    seed = block * 1024
    rng = random.Random(seed)
    pair = seats(block, bool((block // 3) % 2))
    seat = pair[(block // 6) % 2]
    actors = lineup(path, pair)
    agent = actors[seat]
    g = engine(seed)
    pending = g.reset(seed=seed)
    tracker = DiscardHistory()
    hand = 0
    target = rng.randrange(10)
    native = None
    results = []
    while not g.done() and hand < 8:
        key = hand_key(g)
        force = None
        if native is None and set(pending) == {seat}:
            d = observe(pending[seat], history=tracker)
            if eligible(d) and len(d.discards[seat]) >= target:
                indices, rows, incumbent = inputs(d, agent.base)
                if len(rows) >= 2:
                    x = torch.tensor(rows, dtype=torch.float32)[None]
                    with torch.inference_mode():
                        h = agent.model.encoder(agent.model.project(x))[0]
                        logits = agent.model.score(h).flatten().tolist()
                    order = sorted(range(len(rows)), key=logits.__getitem__, reverse=True)
                    widest = max(order, key=lambda i: (-rows[i][8], rows[i][0]))
                    chosen = list(dict.fromkeys([order[0], widest, incumbent]))
                    plausible = [i for i in order if rows[i][8] <= 1 and i not in chosen]
                    if plausible:
                        chosen.append(rng.choice(plausible))
                    chosen = list(dict.fromkeys(chosen + order))[:4]
                    features = public_value_features(d, indices, rows)
                    z = np.concatenate([h.numpy(), features], axis=1)[chosen]
                    actions = [d.legal[indices[i]] for i in chosen]
                    force = seat, actions[0]
                    ys = []
                    swaps = []
                    for f in range(6):
                        state, n = hidden_future(g, seat, random.Random((seed << 16) + 256*hand + f)) if f else (g, 0)
                        ys.append([outcome(state, pending, tracker, actors, seat, a) for a in actions])
                        swaps.append(n)
                    ys = np.asarray(ys, dtype=np.float32)
                    native = int(ys[0, 0, 0])
                    results.append((block, z, ys, swaps))
        pending = step(g, pending, tracker, actors, force)
        if g.done() or key != hand_key(g):
            if native is not None and g.scores()[seat] != native:
                raise ValueError(f"Native continuation mismatch at {block}/{hand}")
            native = None
            target = rng.randrange(10)
            hand += 1
    return results


def shard(job):
    path, root, block, count = job
    out = root / f"{block}.npz"
    if out.exists():
        with np.load(out) as s:
            if not np.array_equal(s["blocks"], np.arange(block, block + count)):
                raise ValueError(f"Invalid shard {out}")
        return
    all_rows = [r for b in range(block, block + count) for r in collect_wall(path, b)]
    x, y, weight = [], [], []
    for _, features, outcomes, _ in all_rows:
        for i in range(1, len(features)):
            diff = outcomes[:, i] - outcomes[:, 0]
            diff[:, 0] /= 8000
            x.append(features[i] - features[0])
            y.append(diff.mean(axis=0))
            weight.append(1 / (len(features) - 1))
    atomic(out, lambda f: np.savez_compressed(
        f, blocks=np.arange(block, block + count), x=np.asarray(x, np.float32),
        y=np.asarray(y, np.float32), weight=np.asarray(weight, np.float32),
        actions=[len(r[1]) for r in all_rows], swaps=[r[3] for r in all_rows]))


def load(root):
    rows = []
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as s:
            rows.append([s[k] for k in ("x", "y", "weight")])
    return [torch.from_numpy(np.concatenate(v)).double() for v in zip(*rows)]


def fit(path, root):
    x, y, weight = load(root / "train")
    dev, ref, dw = load(root / "dev")
    sw = (weight / weight.mean()).sqrt()[:, None]
    ridges = [0.001, 0.01, 0.1, 1.]
    weights = [estimate(x * sw, y * sw, lam) for lam in ridges]
    losses = torch.stack([((dev @ w - ref).square() * dw[:, None]).sum(0) / dw.sum() for w in weights])
    best = losses.argmin(0)
    w = torch.stack([weights[b][:, i] for i, b in enumerate(best)], dim=1)
    save_pt(root / "heads.pt", w)
    null = (ref.square() * dw[:, None]).sum(0) / dw.sum()
    save_json(root / "fit.json", dict(ridges=ridges, dev_losses=losses.tolist(),
              selected=[ridges[b] for b in best], dev_zero_loss=null.tolist(),
              dev_relative_reduction=(1 - losses.min(0).values / null).tolist(),
              outcomes=["net_points_in_8000", "win", "deal_in"]))
    for scale in SCALES:
        p = torch.load(path, map_location="cpu", weights_only=True)
        width = p["state"]["score.weight"].shape[1]
        p["state"]["score.weight"] += scale * w[:width, 0].float()[None]
        p["public_value_weights"] = scale * w[width:, 0].float()
        save_pt(root / f"scale-{scale}.pt", p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    if "public_value_weights" in torch.load(a.parent, map_location="cpu", weights_only=True):
        p.error("This experiment requires a parent with a plain Transformer score head.")
    immutable(a.root / "config.json", dict(parent=digest(a.parent), source=digest(Path(__file__)),
              splits={k:list(v) for k,v in SPLITS.items()}, futures=6, scales=list(SCALES)))
    jobs = [(a.parent, a.root / split, b, min(8, start + count - b))
            for split, (start, count) in SPLITS.items() for b in range(start, start + count, 8)]
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(shard, jobs), 1):
            if i % 16 == 0:
                print(i, len(jobs), flush=True)
    fit(a.parent, a.root)


if __name__ == "__main__":
    main()
