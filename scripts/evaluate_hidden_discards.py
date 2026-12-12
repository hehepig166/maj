"""Screen correction scales, freeze the pick, then play exactly 100 held-out hanchan."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from maj.environment import engine, run_match
from scripts.evaluate_discard_scaling import evaluate_shard, rows_from
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.fit_discard_scaling import save_json
from scripts.scale_discard_rollouts import digest, immutable
from scripts.train_hidden_discards import SCALES
from scripts.train_paired_discards import lineup, seats


def final_wall(job):
    path, root, block = job
    out = root / f"{block}.json"
    if out.exists():
        games = json.loads(out.read_text())
        if [g["seats"] for g in games] != [seats(block, s) for s in (False, True)]:
            raise ValueError(f"Invalid match cache {out}")
        return games
    games = []
    for swap in (False, True):
        pair = seats(block, swap)
        seed = block * 1024
        g = engine(seed)
        result = run_match(g, seed, lineup(path, pair))
        events = g.mjai_log
        if sorted(result["ranks"]) != [1, 2, 3, 4]:
            raise ValueError("Invalid ranks")
        games.append(dict(block=block, seed=seed, seats=pair,
                          rows=[dict(seat=s, place=result["ranks"][s], points=result["scores"][s],
                                     **count_outcomes(events, s)) for s in range(4)]))
    save_json(out, games)
    return games


def summarize(walls):
    groups = {"challenger": [], "situational-riichi": []}
    diffs = []
    for games in walls:
        delta = []
        for g in games:
            rows = g["rows"]
            ours = [r for r in rows if r["seat"] in g["seats"]]
            theirs = [r for r in rows if r["seat"] not in g["seats"]]
            groups["challenger"].extend(ours)
            groups["situational-riichi"].extend(theirs)
            delta.append(mean(r["place"] for r in ours) - mean(r["place"] for r in theirs))
        diffs.append(mean(delta))
    table = {}
    for k, rows in groups.items():
        table[k] = dict(mean_place=mean(r["place"] for r in rows),
                        mean_points=mean(r["points"] for r in rows),
                        ranks=[sum(r["place"] == i for r in rows) for i in range(1, 5)],
                        **{key:sum(r[key] for r in rows) for key in ("wins","deal_ins","hands")})
    interval = np.quantile(np.random.default_rng(49).choice(
        diffs, (50000, len(diffs))).mean(axis=1), [.025,.975]).tolist()
    return dict(games=sum(map(len, walls)), independent_walls=len(walls), policies=table,
                mean_place_difference=mean(diffs), ci95=interval, superior=interval[1] < 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    policies = {str(s):args.root / f"scale-{s}.pt" for s in SCALES}
    policies["parent"] = args.parent
    start, count = 2030000, 384
    jobs = []
    for name, path in policies.items():
        folder = args.root / "screen" / name
        immutable(folder / "config.json", dict(checkpoint=digest(path), start=start, walls=count))
        jobs.extend((path, folder, b, 8) for b in range(start, start + count, 8))
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(evaluate_shard, jobs), 1):
            if i % 16 == 0:
                print("screen", i, len(jobs), flush=True)
    scores = {}
    for name in policies:
        rows = [r for b in range(start, start + count, 8)
                for r in rows_from(args.root / "screen" / name / f"{b:09}.json.gz")]
        if [r["block"] for r in rows] != list(range(start, start+count)):
            raise ValueError("Incomplete screen")
        scores[name] = mean(s["place"] for r in rows for s in r["seats"])
    pick = min(SCALES, key=lambda s: (scores[str(s)], s))
    path = policies[str(pick)]
    immutable(args.root / "selection.json", dict(screen=scores, scale=pick, sha256=digest(path)))
    folder = args.root / "final"
    immutable(folder / "config.json", dict(sha256=digest(path), start=2040000, walls=50,
              rules="4p-red-half / default_mjsoul", design="complementary 2v2"))
    jobs = [(path, folder, b) for b in range(2040000, 2040050)]
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        result = summarize(list(pool.map(final_wall, jobs)))
    save_json(args.root / "final-summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
