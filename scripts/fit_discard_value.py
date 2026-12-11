"""Learn paired discard values on a frozen Transformer's contextual tile embeddings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from maj.arena_discard import ArenaDiscard
from scripts.scale_discard_rollouts import digest, immutable
from scripts.fit_discard_scaling import dataset, save_json, save_pt
from scripts.evaluate_discard_scaling import evaluate_shard

RIDGES = (0.001, 0.01, 0.1, 1.0)
SCALES = (2.0, 8.0, 32.0)


@torch.inference_mode()
def encode(model, root, split, walls, repeats, keep_tokens):
    x, mask, pair, returns = dataset(root, split, walls, repeats)
    diffs = []
    tokens = []
    old = []
    for i in range(0, len(x), 256):
        m = mask[i : i + 256]
        v = x[i : i + 256]
        ids = pair[i : i + 256]
        h = model.encoder(model.project(v), src_key_padding_mask=~m)
        order = torch.arange(len(h))
        diffs.append(h[order, ids[:, 1]] - h[order, ids[:, 0]])
        if keep_tokens:
            tokens.append(h)
            old.append(model.score(h).squeeze(-1).masked_fill(~m, -1e8).log_softmax(-1))
    return dict(
        diff=torch.cat(diffs).double(),
        returns=returns.double(),
        pair=pair,
        mask=mask,
        tokens=torch.cat(tokens) if tokens else None,
        old=torch.cat(old) if old else None,
    )


def play_score(encoded, w, scale):
    h, old, mask, pair = (encoded[k] for k in ("tokens", "old", "mask", "pair"))
    logp = (old + scale * (h @ w.float())).masked_fill(~mask, -1e8).log_softmax(-1)
    change = (
        logp.gather(1, pair).softmax(1)[:, 1] - old.gather(1, pair).softmax(1)[:, 1]
    )
    gain = (change * encoded["returns"].mean(1)).mean().item()
    kl = (logp.exp() * (logp - old)).sum(1).mean().item()
    return dict(scale=scale, gain=gain, kl=kl, score=gain - 0.01 * kl)


def estimate(d, y, reg):
    gram = d.T @ d / len(d)
    return torch.linalg.solve(
        gram + reg * torch.eye(d.shape[1], dtype=d.dtype), d.T @ y / len(d)
    )


def fit(root, out, parent):
    torch.set_num_threads(1)
    model = ArenaDiscard(parent).model
    if model.encoder is None:
        raise ValueError("Expected a contextual Transformer checkpoint")
    cfg = json.loads((root / "collection.json").read_text())
    if cfg["parent_sha256"] != digest(parent):
        raise ValueError("Incorrect parent checkpoint")
    immutable(
        out / "config.json",
        dict(
            data=digest(root / "collection.json"),
            parent=digest(parent),
            script=digest(Path(__file__)),
        ),
    )
    tr = encode(model, root, "train", 8192, 16, False)
    dev = encode(model, root, "dev", 512, 16, True)
    test = encode(model, root, "diagnostic", 512, 16, True)
    block_ids = []
    for path in sorted((root / "train").glob("*.npz")):
        with np.load(path) as shard:
            block_ids.append(shard["meta"][:, 0])
    ids = np.concatenate(block_ids)
    if len(ids) != len(tr["returns"]):
        raise ValueError("Unexpected wall range in training set")
    outrows = []
    for walls in (512, 2048, 8192):
        n = int((ids < cfg["starts"]["train"] + walls).sum())
        for futures in (1, 4, 16):
            y = tr["returns"][:n, :futures].mean(1)
            weights = [estimate(tr["diff"][:n], y, lam) for lam in RIDGES]
            dev_y = dev["returns"].mean(1)
            losses = [((dev["diff"] @ w - dev_y) ** 2).mean().item() for w in weights]
            best = int(np.argmin(losses))
            w = weights[best]
            scores = [play_score(dev, w, scale) for scale in SCALES]
            pick = max(scores, key=lambda r: r["score"])
            ref = test["returns"].mean(1)
            pred = test["diff"] @ w
            mse = (pred - ref).square().mean().item()
            zero = ref.square().mean().item()
            payload = torch.load(parent, map_location="cpu", weights_only=True)
            payload["state"]["score.weight"] += pick["scale"] * w.float()[None]
            folder = out / f"w{walls}-f{futures}"
            folder.mkdir(parents=True, exist_ok=True)
            save_pt(folder / "policy.pt", payload)
            outrows.append(
                dict(
                    walls=walls,
                    futures=futures,
                    positions=n,
                    ridge=RIDGES[best],
                    mse_by_ridge=losses,
                    dev_scales=scores,
                    scale=pick["scale"],
                    diagnostic_mse=mse,
                    relative_to_zero=1 - mse / zero,
                    correlation=torch.corrcoef(torch.stack([pred, ref]))[0, 1].item(),
                    test_policy=play_score(test, w, pick["scale"]),
                )
            )
    save_json(out / "grid.json", outrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output", "parent"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    fit(a.data, a.output, a.parent)
    jobs = []
    for name, path in [("parent", a.parent)] + [
        (f"w{n}-f16", a.output / f"w{n}-f16/policy.pt") for n in (512, 2048, 8192)
    ]:
        folder = a.output / "matches" / name
        immutable(
            folder / "config.json", dict(model=digest(path), start=1960000, walls=1024)
        )
        jobs.extend((path, folder, b, 16) for b in range(1960000, 1961024, 16))
    with ProcessPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(evaluate_shard, jobs), 1):
            if i % 64 == 0:
                print(i, len(jobs), flush=True)
