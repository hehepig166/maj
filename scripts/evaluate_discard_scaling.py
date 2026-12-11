"""Screen the frozen budget grid and confirm three budgets on untouched paired walls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean

import torch

from scripts.discard_scaling_config import load_grid
from scripts.fit_discard_scaling import label
from scripts.scale_discard_rollouts import atomic, digest, immutable
from scripts.train_paired_discards import evaluate_cell, seats

STAGES = {"screen": (1940000, 384), "confirm": (1950000, 2048)}
BATCH = 16


def path_for(name, parent, fits):
    return parent if name == "parent" else fits / name / "policy.pt"


def rows_from(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evaluate_shard(job):
    path, folder, block, n = job
    dst = folder / f"{block:09}.json.gz"
    if dst.exists():
        if [r["block"] for r in rows_from(dst)] != list(range(block, block + n)):
            raise ValueError(f"Bad evaluation shard {dst}")
        return
    rows = []
    for b in range(block, block + n):
        stats = [
            s
            for swap in (False, True)
            for s in evaluate_cell(b * 1024, path, seats(b, swap))
        ]
        if sorted(s["seat"] for s in stats) != list(range(4)):
            raise ValueError("Invalid seat rotations")
        rows.append(dict(block=b, seats=stats))
    payload = json.dumps(rows, separators=(",", ":")).encode()
    atomic(dst, lambda f: f.write(gzip.compress(payload, compresslevel=1, mtime=0)))


def all_rows(root, stage, name):
    manifest = root / "protocol.json"
    cfg = load_grid(manifest if manifest.exists() else None)
    start, n = cfg[stage + "_start"], cfg[stage + "_walls"]
    rows = [
        r
        for b in range(start, start + n, BATCH)
        for r in rows_from(root / stage / name / f"{b:09}.json.gz")
    ]
    if [r["block"] for r in rows] != list(range(start, start + n)):
        raise ValueError("Incomplete or overlapping wall set")
    return rows


def selection(root):
    results = []
    manifest = root / "protocol.json"
    cfg = load_grid(manifest if manifest.exists() else None)
    for n in cfg["walls"]:
        for f in cfg["futures"]:
            places = []
            for seed in cfg["seeds"]:
                rows = all_rows(root, "screen", label(n, f, seed))
                places.append(mean(s["place"] for r in rows for s in r["seats"]))
            results.append(dict(walls=n, futures=f, place=mean(places), by_seed=places))
    chosen = min(
        results, key=lambda r: (r["place"], r["walls"] * r["futures"], r["walls"])
    )
    return dict(chosen=chosen, grid=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    for key in ("output", "fits", "parent"):
        p.add_argument(key, type=Path)
    p.add_argument("--screen-walls", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--config", type=Path)
    a = p.parse_args()
    cfg = load_grid(a.config)
    immutable(a.output / "protocol.json", cfg)
    torch.set_num_threads(1)
    if a.stage == "screen":
        budgets = [
            (n, f) for n in (a.screen_walls or cfg["walls"]) for f in cfg["futures"]
        ]
    else:
        result = selection(a.output)
        immutable(a.output / "selection.json", result)
        best = result["chosen"]
        budgets = sorted(
            {
                (min(cfg["walls"]), min(cfg["futures"])),
                (max(cfg["walls"]), max(cfg["futures"])),
                (best["walls"], best["futures"]),
            }
        )
    names = ["parent"] + [label(n, f, s) for n, f in budgets for s in cfg["seeds"]]
    jobs = []
    start, n = cfg[a.stage + "_start"], cfg[a.stage + "_walls"]
    for name in names:
        path = path_for(name, a.parent, a.fits)
        target = a.output / a.stage / name
        if name != "parent":
            if json.loads((a.fits / name / "fit.json").read_text())["sha256"] != digest(
                path
            ):
                raise ValueError(f"Model fit was not finalized: {name}")
        immutable(
            target / "config.json",
            dict(
                name=name,
                checkpoint=digest(path),
                start=start,
                walls=n,
                benchmark_sha256=digest(
                    Path(__file__).with_name("train_paired_discards.py")
                ),
            ),
        )
        jobs.extend(
            (path, target, b, min(BATCH, start + n - b))
            for b in range(start, start + n, BATCH)
        )
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(evaluate_shard, jobs), 1):
            if i % 64 == 0 or i == len(jobs):
                print(a.stage, i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
