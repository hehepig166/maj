"""Report actual compute, nested-target reliability and paired playing-strength changes."""

import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np

from scripts.discard_scaling_config import load_grid
from scripts.evaluate_discard_scaling import all_rows, selection
from scripts.fit_discard_scaling import label, save_json


def exposure(data, grid):
    out = {}
    budgets = {n: 0 for n in grid["walls"]}
    samples = []
    nf = max(grid["futures"])
    contract = json.loads((data / "collection.json").read_text())
    for split in ("train", "dev", "diagnostic"):
        walls = positions = pairs = size = 0
        seconds = 0.0
        for path in sorted((data / split).glob("*.npz")):
            with np.load(path) as z:
                pt = z["points"]
                assert pt.shape[1] >= nf and pt.shape[2] == 2
                walls += len(z["blocks"])
                positions += len(pt)
                pairs += len(pt) * pt.shape[1]
                seconds += float(z["worker_seconds"])
                if split == "train":
                    ids = z["meta"][:, 0] - contract["starts"]["train"]
                    for n in budgets:
                        budgets[n] += int((ids < n).sum())
                size += path.stat().st_size
                if split == "diagnostic":
                    samples.append(np.clip((pt[:, :, 1] - pt[:, :, 0]) / 8000, -2, 2))
        out[split] = dict(
            walls=walls,
            positions=positions,
            paired_futures=pairs,
            hand_continuations=2 * pairs,
            worker_hours=seconds / 3600,
            shard_bytes=size,
        )
    r = np.concatenate(samples)
    quality = {}
    half = nf // 2
    target = r[:, half:nf].mean(1)
    for n in sorted({v for v in [1, 4, half] if 0 < v <= half}):
        v = r[:, :n].mean(1)
        nz = (v != 0) & (target != 0)
        quality[n] = dict(
            rmse=float(np.sqrt(np.mean((v - target) ** 2))),
            correlation=(
                float(np.corrcoef(v, target)[0, 1])
                if v.std() and target.std()
                else None
            ),
            both_nonzero=int(nz.sum()),
            sign_agreement=(
                float(np.mean((v[nz] > 0) == (target[nz] > 0))) if nz.any() else None
            ),
            nonzero_fraction=float(np.mean(v != 0)),
        )
    return dict(
        splits=out, positions_per_training_budget=budgets, repeat_diagnostic=quality
    )


def wall_stats(rows):
    def one(seats):
        d = Counter(games=len(seats))
        for s in seats:
            for k in ("place", "points", "wins", "paid", "hands", "deal_ins"):
                d[k] += s[k]
            d["first"] += int(s["place"] == 1)
            d["fourth"] += int(s["place"] == 4)
            for k in ("net", "hands"):
                d["weak_" + k] += s["weak"].get(k, 0)
        return d

    return [one(r["seats"]) for r in rows]


METRICS = {
    "place": ("place", "games"),
    "points": ("points", "games"),
    "first": ("first", "games"),
    "fourth": ("fourth", "games"),
    "win": ("wins", "hands"),
    "deal_in": ("deal_ins", "hands"),
    "loss_per_hand": ("paid", "hands"),
    "weak_points": ("weak_net", "weak_hands"),
}


def contrast(left, right):
    # Each item represents one model seed on the same ordered wall set.
    result = {}
    for key, (num, den) in METRICS.items():
        a = np.array([[[r[num], r[den]] for r in pol] for pol in left]).sum(0)
        b = np.array([[[r[num], r[den]] for r in pol] for pol in right]).sum(0)

        def ratio(v):
            return np.divide(
                v[..., 0],
                v[..., 1],
                out=np.full(v[..., 1].shape, np.nan),
                where=v[..., 1] != 0,
            )

        l, r = ratio(a.sum(0)), ratio(b.sum(0))
        rng = np.random.default_rng(194)
        diffs = []
        for _ in range(80):
            ix = rng.integers(len(a), size=(125, len(a)))
            diffs.extend(ratio(a[ix].sum(1)) - ratio(b[ix].sum(1)))
        finite = np.asarray(diffs)[np.isfinite(diffs)]
        result[key] = dict(
            left=float(l) if np.isfinite(l) else None,
            right=float(r) if np.isfinite(r) else None,
            delta=float(l - r) if np.isfinite(l - r) else None,
            ci95=(
                np.quantile(finite, [0.025, 0.975]).tolist()
                if len(finite)
                else [None, None]
            ),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fits", "playing", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    manifest = a.playing / "protocol.json"
    cfg = load_grid(manifest if manifest.exists() else None)
    screen = selection(a.playing)
    if screen != json.loads((a.playing / "selection.json").read_text()):
        raise ValueError("Budget selection mismatch")
    grid = []
    for row in screen["grid"]:
        n, f = row["walls"], row["futures"]
        models = [
            json.loads((a.fits / label(n, f, s) / "fit.json").read_text())
            for s in cfg["seeds"]
        ]
        grid.append(
            dict(
                **row,
                positions=models[0]["train_positions"],
                paired_labels=f * models[0]["train_positions"],
                diagnostic=[m["diagnostic"] for m in models],
                selected_epochs=[m["selected"] for m in models],
                fit_seconds=[m["seconds"] for m in models],
            )
        )
    b = screen["chosen"]
    best = (b["walls"], b["futures"])
    small = (min(cfg["walls"]), min(cfg["futures"]))
    large = (max(cfg["walls"]), max(cfg["futures"]))
    baseline = wall_stats(all_rows(a.playing, "confirm", "parent"))
    candidates = {
        k: [
            wall_stats(all_rows(a.playing, "confirm", label(*k, s)))
            for s in cfg["seeds"]
        ]
        for k in {small, large, best}
    }
    paired = {}
    by_seed = {}
    for k, arr in candidates.items():
        t = f"w{k[0]}-f{k[1]}"
        paired[t + " vs parent"] = contrast(arr, [baseline])
        by_seed[t] = [contrast([v], [baseline]) for v in arr]
    paired["large vs small"] = contrast(candidates[large], candidates[small])
    if best != small:
        paired["selected vs small"] = contrast(candidates[best], candidates[small])
    save_json(
        a.output,
        dict(
            compute=exposure(a.data, cfg),
            grid=grid,
            selected=b,
            confirmation=paired,
            seed_confirmation=by_seed,
            confirmation_walls=cfg["confirm_walls"],
        ),
    )


if __name__ == "__main__":
    main()
