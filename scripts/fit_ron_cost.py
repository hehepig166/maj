"""Compare independent and shared predictions for immediate ron and conditional cost."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from maj.ron_cost import estimates, unpack
from scripts.collect_ron_cost import SPLITS
from scripts.fit_discard_scaling import save_json


def load(root, split):
    start, count = SPLITS[split]
    groups = []
    for b in range(start, start + count, 8):
        with np.load(root / split / f"{b}.npz") as data:
            a = data["rows"]
        if not np.array_equal(np.unique(a[:, -1]), np.arange(b, b + 8)):
            raise ValueError("Missing or overlapping games")
        groups.append(a)
    rows = np.concatenate(groups)
    return rows[:, :-3], rows[:, -3], rows[:, -2]


def metrics(p, loss, cost):
    p = p.astype(float)
    hit = cost > 0
    ll = np.where(
        hit, -np.log(np.maximum(p, 1e-10)), -np.log1p(-np.minimum(p, 1 - 1e-10))
    )
    return dict(
        n=len(cost),
        hits=int(hit.sum()),
        observed=float(hit.mean()),
        predicted=float(p.mean()),
        logloss=float(ll.mean()),
        brier=float(np.mean((hit - p) ** 2)),
        mean_paid=float(cost.mean()),
        expected=float(loss.mean()),
        payment_rmse=float(np.mean((loss[hit] / p[hit] - cost[hit]) ** 2) ** 0.5),
        loss_mse=float(np.mean((loss.astype(float) - cost) ** 2)),
    )


def evaluate(data, checkpoint):
    x, cost, groups = data
    p, loss = estimates(x, unpack(checkpoint))
    result = {"all": metrics(p, loss, cost)}
    for i, name in enumerate(("quiet", "open", "riichi")):
        keep = groups == i
        result[name] = metrics(p[keep], loss[keep], cost[keep])
    return result


def fit(train, dev, family):
    x, cost, _ = train
    torch.manual_seed(50)
    sizes = [(48, 2)] if family == "shared" else [(24, 1), (24, 1)]
    models = nn.ModuleList(
        [
            nn.Sequential(
                nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, heads)
            )
            for width, heads in sizes
        ]
    )
    opt = torch.optim.AdamW(models.parameters(), lr=0.004)
    x, cost = torch.from_numpy(x.copy()), torch.from_numpy(cost.copy())
    history = []
    best = None
    for epoch in range(1, 13):
        for idx in torch.randperm(len(x)).split(4096):
            v, y = x[idx], cost[idx]
            hit = y > 0
            risk, severity = torch.cat([net(v) for net in models], 1).unbind(1)
            logits = torch.logit(v[:, 0], eps=1e-8) + risk
            risk_loss = F.binary_cross_entropy_with_logits(logits, hit.float())
            payment_loss = ((F.softplus(severity) - y / 8000).square() * hit).mean()
            opt.zero_grad()
            (risk_loss + payment_loss).backward()
            opt.step()
        nets = [
            dict(
                w=m[0].weight.T.tolist(),
                b=m[0].bias.tolist(),
                out=m[2].weight.T.tolist(),
                bias=m[2].bias.tolist(),
            )
            for m in models
        ]
        checkpoint = dict(family=family, epoch=epoch, nets=nets)
        score = evaluate(dev, checkpoint)["all"]
        history.append(dict(epoch=epoch, **score))
        if best is None or score["loss_mse"] < best[0]:
            best = score["loss_mse"], checkpoint
    return best[1], history


def main(root):
    torch.set_num_threads(1)
    train, dev = load(root, "train"), load(root, "dev")
    cost = train[1]
    models = {"prior": dict(family="prior", mean=float(cost[cost > 0].mean()))}
    report = dict(
        training_rows=len(cost), training_hits=int((cost > 0).sum()), curves={}
    )
    for name in ("separate", "shared"):
        models[name], report["curves"][name] = fit(train, dev, name)
        save_json(root / f"{name}.json", models[name])
    report["dev"] = {k: evaluate(dev, m) for k, m in models.items()}
    choice = min(models, key=lambda k: report["dev"][k]["all"]["loss_mse"])
    report["selected"] = choice
    save_json(root / "selected.json", models[choice])
    test = load(root, "test")
    report["test"] = {k: evaluate(test, m) for k, m in models.items()}
    save_json(root / "report.json", report)
    print(choice, report["test"][choice]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
