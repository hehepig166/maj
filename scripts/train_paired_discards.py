"""Same-wall Monte Carlo policy improvement for the arena discard Transformer."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random

import numpy as np
import torch
from riichienv import calculate_shanten
from riichienv.convert import mjai_to_tid, tid_to_mjai
from maj.arena_discard import ArenaDiscard, eligible, inputs
from maj.call_policy import situational_riichi
from maj.environment import DiscardHistory, engine, observe, run_match
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.train_arena_discards import UTILITY


@lru_cache(maxsize=4)
def model(path):
    return ArenaDiscard(path)


def seats(block, swap=False):
    a, b = ((0, 1), (0, 2), (0, 3))[block % 3]
    return [i for i in range(4) if ((i in (a, b)) != swap)]


def lineup(path, pair):
    return [model(path) if s in pair else situational_riichi() for s in range(4)]


def hand_key(g):
    return g.round_wind, g.kyoku_idx, g.honba


def step(game, pending, history, actors, forced=None):
    moves = {}
    for seat, obs in pending.items():
        if forced is not None and seat == forced[0]:
            moves[seat] = forced[1]
        else:
            d = observe(obs, history=history)
            moves[seat] = d.legal[actors[seat].act(d)]
    history.record(pending, moves)
    return game.step(moves)


def continuation(game, pending, tracker, actors, seat, action):
    trial = game.clone()
    history = deepcopy(tracker)
    key = hand_key(trial)
    following = step(trial, pending, history, actors, (seat, action))
    while not trial.done() and hand_key(trial) == key:
        following = step(trial, following, history, actors)
    end_points = trial.scores()[seat]
    while not trial.done():
        following = step(trial, following, history, actors)
    return end_points, trial.ranks()[seat]


def sample(job):
    path, block, exploration = job
    seed = block * 1024
    rng = random.Random(seed)
    pair = seats(block, bool((block // 3) % 2))
    seat = pair[(block // 6) % 2]
    actors = lineup(path, pair)
    game = engine(seed)
    pending = game.reset(seed=seed)
    tracker = DiscardHistory()
    rows = []
    hand = 0
    taken = False
    target = rng.randrange(10)
    while not game.done():
        key = hand_key(game)
        forced = None
        if hand < 8 and not taken and seat in pending:
            d = observe(pending[seat], history=tracker)
            if eligible(d) and len(d.discards[seat]) >= target:
                indices, x, _ = inputs(d, actors[seat].base)
                if len(indices) >= 2:
                    with torch.inference_mode():
                        v = torch.tensor(x, dtype=torch.float32)[None]
                        logits = actors[seat].model(
                            v, torch.ones(v.shape[:2], dtype=torch.bool)
                        )[0]
                    top, alt = sorted(range(len(x)), key=lambda j: -float(logits[j]))[
                        :2
                    ]
                    if exploration == "efficiency":
                        widest = max(
                            (i for i in range(len(x)) if x[i][8] == 0),
                            key=lambda i: (x[i][0], float(logits[i])),
                        )
                        if x[top][8] > 0 or x[widest][0] > x[top][0]:
                            alt = widest
                    action = d.legal[indices[top]]
                    forced = (seat, action)
                    alt_points, alt_place = continuation(
                        game, pending, tracker, actors, seat, d.legal[indices[alt]]
                    )
                    check = (
                        continuation(game, pending, tracker, actors, seat, action)
                        if not rows and block % 64 == 0
                        else None
                    )
                    rows.append(
                        dict(
                            x=x,
                            top=top,
                            alt=alt,
                            hand=hand,
                            turn=len(d.discards[seat]) + 1,
                            seat=seat,
                            tiles=[
                                tid_to_mjai(d.legal[indices[i]].tile)
                                for i in (top, alt)
                            ],
                            alt_points=alt_points,
                            alt_place=alt_place,
                            check=check,
                        )
                    )
                    taken = True
        pending = step(game, pending, tracker, actors, forced)
        if game.done() or hand_key(game) != key:
            if taken:
                rows[-1]["top_points"] = game.scores()[seat]
            hand += 1
            taken = False
            target = rng.randrange(10)
    for r in rows:
        r["top_place"] = game.ranks()[seat]
        if r["check"] is not None and tuple(r["check"]) != (
            r["top_points"],
            r["top_place"],
        ):
            raise ValueError(f"Same-action clone diverged at block {block}")
        points = np.clip((r["alt_points"] - r["top_points"]) / 8000, -2, 2)
        r["adv"] = float(
            0.75 * points
            + 0.25 * (UTILITY[r["alt_place"] - 1] - UTILITY[r["top_place"] - 1])
        )
    return dict(block=block, rows=rows)


def read_data(path):
    with gzip.open(path, "rt") as f:
        rows = [r for line in f for r in json.loads(line)["rows"]]
    x = torch.zeros(len(rows), 14, len(rows[0]["x"][0]))
    mask = torch.zeros(len(rows), 14, dtype=torch.bool)
    for i, r in enumerate(rows):
        n = len(r["x"])
        x[i, :n] = torch.tensor(r["x"])
        mask[i, :n] = True
    return (
        x,
        mask,
        torch.tensor([[r["top"], r["alt"]] for r in rows]),
        torch.tensor([r["adv"] for r in rows]),
    )


def objective(policy, anchor, data):
    x, mask, indices, adv = data
    logp = policy(x, mask).log_softmax(-1)
    with torch.no_grad():
        old = anchor(x, mask).log_softmax(-1)

    def alt_probability(scores):
        return scores.gather(1, indices).softmax(-1)[:, 1]

    gain = ((alt_probability(logp) - alt_probability(old)) * adv).mean()
    kl = (logp.exp() * (logp - old)).sum(-1).mean()
    return gain - 0.1 * kl, gain, kl


def fit(root, parent):
    train = read_data(root / "train.jsonl.gz")
    dev = read_data(root / "dev.jsonl.gz")
    anchor = ArenaDiscard(parent).model
    payload = torch.load(parent, map_location="cpu", weights_only=True)
    history = []
    best = -float("inf")
    for lr in (0.00005, 0.0002):
        torch.manual_seed(45)
        learner = ArenaDiscard(parent).model
        optimizer = torch.optim.AdamW(learner.parameters(), lr=lr)
        for epoch in range(1, 7):
            for ix in torch.randperm(len(train[0])).split(128):
                obj, _, _ = objective(learner, anchor, [t[ix] for t in train])
                optimizer.zero_grad()
                (-obj).backward()
                torch.nn.utils.clip_grad_norm_(learner.parameters(), 1)
                optimizer.step()
            with torch.no_grad():
                score, gain, kl = [float(t) for t in objective(learner, anchor, dev)]
            entry = dict(lr=lr, epoch=epoch, score=score, gain=gain, kl=kl)
            history.append(entry)
            if epoch in (1, 3, 6) and score > best:
                best = score
                selected = entry
                torch.save(
                    dict(payload, state=learner.state_dict()),
                    root / "paired-discard.pt",
                )
    (root / "training.json").write_text(
        json.dumps(dict(selected=selected, curve=history), indent=2) + "\n"
    )


@lru_cache(maxsize=65536)
def weak_opening(hand):
    kinds = Counter(mjai_to_tid(t) // 4 for t in hand)
    physical = [4 * k + i for k, n in kinds.items() for i in range(n)]
    return calculate_shanten(physical) >= 4


def evaluate_cell(seed, path, pair):
    g = engine(seed)
    result = run_match(g, seed, lineup(path, pair))
    events = g.mjai_log
    rounds = [i for i, e in enumerate(events) if e["type"] == "start_kyoku"]
    out = []
    for seat in pair:
        weak = Counter()
        for h, start in enumerate(rounds):
            event = events[start]
            if weak_opening(tuple(sorted(event["tehais"][seat]))):
                end = rounds[h + 1] if h + 1 < len(rounds) else len(events)
                final = events[end]["scores"] if end < len(events) else result["scores"]
                weak.update(count_outcomes(events[start:end], seat))
                weak["net"] += final[seat] - event["scores"][seat]
        out.append(
            dict(
                seat=seat,
                place=result["ranks"][seat],
                points=result["scores"][seat],
                weak=dict(weak),
                **count_outcomes(events, seat),
            )
        )
    return out


def evaluate(job):
    parent, child, block = job
    return dict(
        block=block,
        **{
            name: [
                r
                for swap in (False, True)
                for r in evaluate_cell(block * 1024, path, seats(block, swap))
            ]
            for name, path in [("parent", parent), ("rl", child)]
        },
    )


def write_jobs(pool, fn, jobs, path):
    with gzip.open(path, "wt", compresslevel=1) as f:
        for row in pool.map(fn, jobs):
            print(json.dumps(row, separators=(",", ":")), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--exploration", choices=("runner-up", "efficiency"), default="runner-up"
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    a.root.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for name, start, n in [("train", 1800000, 512), ("dev", 1810000, 128)]:
            write_jobs(
                pool,
                sample,
                [(a.parent, b, a.exploration) for b in range(start, start + n)],
                a.root / (name + ".jsonl.gz"),
            )
            print(name, "complete", flush=True)
        fit(a.root, a.parent)
        print("fit complete", flush=True)
        child = a.root / "paired-discard.pt"
        write_jobs(
            pool,
            evaluate,
            [(a.parent, child, b) for b in range(1820000, 1821024)],
            a.root / "evaluation.jsonl.gz",
        )
        print("evaluation complete", flush=True)


if __name__ == "__main__":
    main()
