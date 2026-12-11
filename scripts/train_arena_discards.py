"""Fit and evaluate legal discard choices using modest, cached arena replay samples."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from riichienv import MjaiReplay, ActionType, GameRule, RiichiEnv
from maj.arena_discard import ArenaDiscard, ChoiceModel, eligible, inputs
from maj.call_policy import situational_riichi
from maj.efficiency import RED
from maj.environment import observe, run_match
from maj.replay_discard import public_discards, restore_copies
from scripts.fit_deal_in_penalty import count_outcomes

UTILITY = (1.0, 0.15, -0.35, -0.8)
ARCHS = ("linear", "mlp1", "mlp3", "transformer")


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def split(gid):
    bucket = int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 70 else "dev" if bucket < 85 else "test"


def extract(job):
    folder, record, own, focal_bot = job
    gid = record["game_id"]
    cohort = record["name"] if record["bot_id"] == focal_bot else "expert"
    section = "own" if gid in own else split(gid)
    seat = record["seat"]
    base = situational_riichi()
    data = gzip.decompress((folder / (gid + ".jsonl.gz")).read_bytes())
    rows = []
    audit = defaultdict(Counter)
    counters = Counter()
    events = list(map(json.loads, data.splitlines()))
    public = public_discards(events)
    for event in events:
        if event["type"] == "start_kyoku":
            counters["hands"] += 1
            paid = False
        if event["type"] == "hora":
            if event["actor"] == seat:
                counters["wins"] += 1
            elif event["target"] == seat and not paid:
                counters["deal_ins"] += 1
                paid = True
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as tmp:
        tmp.write(data)
        tmp.flush()
        replay = MjaiReplay.from_jsonl(tmp.name, "tenhou")
        for hand, discards in zip(replay.take_kyokus(), public, strict=True):
            for obs, action in hand.steps(seat=seat, skip_single_action=True):
                d = observe(obs)
                if action.action_type != ActionType.Discard or not eligible(d):
                    continue
                actor, tile, markers, declaring, forbidden = discards[
                    sum(map(len, d.discards))
                ]
                if actor != seat or (tile // 4, tile in RED) != (
                    action.tile // 4,
                    action.tile in RED,
                ):
                    raise ValueError(f"Replay discard alignment failed in {gid}")
                if declaring:
                    continue
                d = restore_copies(d, obs.melds, markers, forbidden)
                if len(d.legal) < 2:
                    continue
                indices, x, base_pick = inputs(d, base)
                if len(x) < 2:
                    continue
                tiles = [d.legal[i].tile for i in indices]
                label = next(
                    j
                    for j, t in enumerate(tiles)
                    if (t // 4, t in RED) == (action.tile // 4, action.tile in RED)
                )
                counters["choices"] += 1
                counters["replicated"] += int(label == base_pick)
                if len(d.discards[seat]) < 6:
                    count = Counter(t // 4 for t in d.hand)
                    known = set(d.indicators).union(d.meld_tiles, *d.discards)
                    single = {t // 4 for t in tiles if t >= 108 and count[t // 4] == 1}
                    value = {31, 32, 33, 27 + d.round_wind, 27 + (seat - d.dealer) % 4}
                    groups = {
                        "all_singletons": single,
                        "value": single & value,
                        "guest": single - value,
                        "exposed": {
                            k for k in single if any(t // 4 == k for t in known)
                        },
                    }
                    for name, kinds in groups.items():
                        if not kinds:
                            continue
                        a = audit[name]
                        a["opportunities"] += 1
                        a["actor_cuts"] += int(action.tile // 4 in kinds)
                        a["clannad_cuts"] += int(tiles[base_pick] // 4 in kinds)
                        for tag, j in [("actor", label), ("clannad", base_pick)]:
                            a[tag + "_extra_shanten"] += int(x[j][8] > 0)
                            if x[j][8] == 0:
                                best = max(math.expm1(r[0]) for r in x if r[8] == 0)
                                a[tag + "_lost_copies"] += round(
                                    best - math.expm1(x[j][0])
                                )
                                a[tag + "_at_best_shanten"] += 1
                if section != "own" and cohort == "expert":
                    rows.append((x, label, record["rank"], base_pick))
    return (
        section,
        rows,
        dict(
            gid=gid,
            bot=record["bot_id"],
            group=cohort,
            section=section,
            rank=record["rank"],
            delta=record["rating_delta"],
            audit=audit,
            counts=counters,
        ),
    )


def tensors(rows):
    n = len(rows)
    w = len(rows[0][0][0])
    x = np.zeros((n, 14, w), np.float32)
    mask = np.zeros((n, 14), bool)
    y = []
    rank = []
    base = []
    for i, (values, pick, r, b) in enumerate(rows):
        x[i, : len(values)] = values
        mask[i, : len(values)] = True
        y.append(pick)
        rank.append(r)
        base.append(b)
    return tuple(torch.as_tensor(v) for v in (x, mask, y, rank, base))


def prepare(root, cache, workers):
    manifest = json.loads((cache / "manifest.json").read_text())
    records = manifest["records"]
    focal_bot = manifest.get("focal_bot_id", 770)
    own = {r["game_id"] for r in records if r["bot_id"] == focal_bot}
    groups = defaultdict(list)
    audit = []
    with ProcessPoolExecutor(workers) as pool:
        for section, rows, report in pool.map(
            extract, [(cache, r, own, focal_bot) for r in records]
        ):
            groups[section].extend(rows)
            audit.append(report)
    save(root / "audit.json", audit)
    if any(not groups[s] for s in ("train", "dev", "test")):
        raise ValueError(
            "The expert sample must contain decisions in all three game splits"
        )
    torch.save(
        {s: tensors(groups[s]) for s in ("train", "dev", "test")}, root / "dataset.pt"
    )


def scores(model, data):
    x, mask, y, rank, base = data
    with torch.inference_mode():
        logits = torch.cat([model(a, b) for a, b in zip(x.split(512), mask.split(512))])
        return dict(
            n=len(y),
            loss=F.cross_entropy(logits, y).item(),
            accuracy=(logits.argmax(1) == y).float().mean().item(),
            baseline_accuracy=(base == y).float().mean().item(),
        )


def train(root):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = {
        k: tuple(t.to(device) for t in v)
        for k, v in torch.load(root / "dataset.pt", weights_only=True).items()
    }
    x, mask, y, r, _ = ds["train"]
    cells = []
    selected = {}
    for objective in ("uniform", "first"):
        weights = (
            torch.tensor(UTILITY, device=device)[r - 1].exp()
            if objective == "first"
            else torch.ones_like(r, dtype=torch.float)
        )
        weights /= weights.mean()
        for arch in ARCHS:
            winner = None
            for lr in (0.001, 0.004):
                torch.manual_seed(73)
                model = ChoiceModel(x.shape[-1], arch).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr)
                curve = []
                best = float("inf")
                for epoch in range(1, 19):
                    model.train()
                    for ix in torch.randperm(len(y), device=device).split(256):
                        loss = (
                            F.cross_entropy(
                                model(x[ix], mask[ix]), y[ix], reduction="none"
                            )
                            * weights[ix]
                        ).mean()
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    model.eval()
                    v = scores(model, ds["dev"])
                    curve.append(v["loss"])
                    if v["loss"] < best:
                        best = v["loss"]
                        epoch_best = epoch
                        state = {
                            k: t.detach().cpu().clone()
                            for k, t in model.state_dict().items()
                        }
                cell = dict(
                    arch=arch,
                    objective=objective,
                    lr=lr,
                    epoch=epoch_best,
                    dev_loss=best,
                    curve=curve,
                )
                cells.append(cell)
                if winner is None or best < winner[0]:
                    winner = (
                        best,
                        cell,
                        dict(arch=arch, width=x.shape[-1], state=state),
                    )
            best, cell, p = winner
            name = f"{objective}-{arch}"
            torch.save(p, root / (name + ".pt"))
            if objective not in selected or best < selected[objective][0]:
                selected[objective] = (best, name)
            print(name, round(best, 4), flush=True)
    save(root / "selection.json", selected)
    tests = {}
    for cell in cells:
        name = cell["objective"] + "-" + cell["arch"]
        if name not in tests:
            model = ArenaDiscard(root / (name + ".pt")).model.to(device)
            tests[name] = scores(model, ds["test"])
    save(root / "fits.json", dict(cells=cells, test=tests, device=device))


def play_block(job):
    root, block, names = job
    seed = block * 1024
    base = situational_riichi()

    def game(seat, agent):
        actors = [base] * 4
        actors[seat] = agent
        env = RiichiEnv(
            seed=seed, game_mode="4p-red-half", rule=GameRule.default_tenhou()
        )
        result = run_match(env, seed, actors)
        return [
            dict(
                place=result["ranks"][s],
                points=result["scores"][s],
                **count_outcomes(env.mjai_log, s),
            )
            for s in range(4)
        ]

    out = {"control": game(0, base)}
    for name in names:
        agent = ArenaDiscard(root / (name + ".pt"))
        out[name] = [game(s, agent)[s] for s in range(4)]
    return dict(block=block, cells=out)


def evaluate(root, workers):
    selection = json.loads((root / "selection.json").read_text())
    names = [v[1] for v in selection.values()]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(play_block, [(root, b, names) for b in range(1400000, 1400128)])
        )
    with gzip.open(root / "playing.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {}
    for name in names:
        result = {}
        for key in ("place", "first", "fourth", "points", "deal_in", "win", "tilted"):

            def metric(seats):
                if key in ("deal_in", "win"):
                    field = "deal_ins" if key == "deal_in" else "wins"
                    return sum(s[field] for s in seats) / sum(s["hands"] for s in seats)
                if key in ("first", "fourth"):
                    return mean(
                        s["place"] == (1 if key == "first" else 4) for s in seats
                    )
                if key == "tilted":
                    return mean(UTILITY[s["place"] - 1] for s in seats)
                return mean(s[key] for s in seats)

            m = [metric(r["cells"][name]) for r in rows]
            c = [metric(r["cells"]["control"]) for r in rows]
            delta = [a - b for a, b in zip(m, c)]
            d = mean(delta)
            e = 1.96 * stdev(delta) / math.sqrt(len(delta))
            result[key] = dict(
                model=mean(m), control=mean(c), difference=d, ci=[d - e, d + e]
            )
        summary[name] = result
    save(root / "playing.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "train", "evaluate"])
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.root.mkdir(parents=True, exist_ok=True)
    if a.phase == "prepare":
        prepare(a.root, a.cache, a.workers)
    elif a.phase == "train":
        train(a.root)
    else:
        evaluate(a.root, a.workers)
