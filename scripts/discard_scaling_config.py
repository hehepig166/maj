"""Shared budget and wall allocations for paired-discard scaling experiments."""

import json
from pathlib import Path

DEFAULT = dict(
    walls=[512, 2048, 8192],
    futures=[1, 4, 16],
    seeds=[47, 147],
    train_start=1900000,
    dev_start=1920000,
    diagnostic_start=1930000,
    dev_walls=512,
    diagnostic_walls=512,
    screen_start=1940000,
    screen_walls=384,
    confirm_start=1950000,
    confirm_walls=2048,
)


def load_grid(path=None):
    grid = DEFAULT.copy()
    if path:
        supplied = json.loads(Path(path).read_text())
        if set(supplied) - set(DEFAULT):
            raise ValueError("Unknown scaling configuration keys")
        grid.update(supplied)
    for k in ("walls", "futures", "seeds"):
        v = grid[k]
        if (
            not isinstance(v, list)
            or not v
            or any(type(n) is not int or n < 1 for n in v)
            or len(set(v)) != len(v)
        ):
            raise ValueError(f"{k} requires distinct positive integers")
        grid[k] = sorted(v)
    if max(grid["futures"]) > 128:
        raise ValueError("At most 128 future permutations per position")
    ranges = []
    for split in ("train", "dev", "diagnostic", "screen", "confirm"):
        start = grid[split + "_start"]
        n = max(grid["walls"]) if split == "train" else grid[split + "_walls"]
        if (
            type(start) is not int
            or type(n) is not int
            or min(start, n) < 1
            or start + n >= 2**53
        ):
            raise ValueError(f"Invalid wall allocation for {split}")
        ranges.append((start, start + n))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError(
            "Training, development, diagnostic, screen and confirmation wall ranges must be disjoint"
        )
    return grid
