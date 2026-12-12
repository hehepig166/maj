"""Select a push policy on development walls, then compare on untouched walls."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path

from maj.call_policy import arena_scale_64, situational_riichi
from maj.environment import engine, run_match
from riichienv import calculate_shanten
from maj.push_value import PushValue, alternatives, considered
from scripts.fit_deal_in_penalty import count_outcomes
from scripts.scale_discard_rollouts import atomic, digest, immutable
from scripts.train_paired_discards import seats

CELLS = ("parent", "risk", "offense-4", "combined-4", "combined-12")
STAGES = {"screen": (2150000, 256), "confirmation": (2160000, 1024)}


@lru_cache(maxsize=5)
def player(path):
    return PushValue(json.loads(path.read_text()))


def game_rows(root, name, b, swap, diagnostic):
    pair = seats(b, swap)
    model = player(root / ("risk.json" if name == "parent" else name + ".json"))
    agent = arena_scale_64() if name == "parent" else model
    actors = [agent if s in pair else situational_riichi() for s in range(4)]
    game = engine(b * 1024)
    audit = Counter()

    def capture(d, i):
        if not diagnostic or d.seat not in pair or not considered(d):
            return
        old, rows = alternatives(d, model.parent, model.risk)
        pick = next(r for r in rows if r["i"] == i)
        measure(d, old, rows, pick)

    def measure(d, old, rows, pick):
        audit["eligible"] += 1
        audit["changed"] += int(pick["i"] != old)
        if pick["distance"] != 0:
            return
        audit["tenpai"] += 1
        audit["declared"] += int(pick["declare"])
        audit["wait_copies"] += pick["live"]
        audit["expected_loss"] += pick["cost"]
        audit["payment"] += pick["payment"]
        entering = (
            d.drawn_tile is not None
            and calculate_shanten([t for t in d.hand if t != d.drawn_tile]) > 0
        )
        if entering:
            audit["entering"] += 1
            audit["entry_copies"] += pick["live"]
            audit["entry_payment"] += pick["payment"]
        if pick["payment"] < 4000 and pick["live"] <= 3:
            audit["cheap_narrow"] += 1
            if pick["p"] >= 0.05 and min(r["p"] for r in rows) <= 0.02:
                audit["avoidable_push"] += 1
                audit["entry_push"] += int(entering)

    model.monitor = measure if diagnostic and name != "parent" else None
    result = run_match(
        game,
        b * 1024,
        actors,
        on_choice=capture if diagnostic and name == "parent" else None,
    )
    model.monitor = None
    events = game.mjai_log
    stats = []
    for s in pair:
        earned = sum(
            e["deltas"][s] for e in events if e["type"] == "hora" and e["actor"] == s
        )
        stats.append(
            dict(
                seat=s,
                place=result["ranks"][s],
                points=result["scores"][s],
                earned=earned,
                **count_outcomes(events, s),
            )
        )
    return dict(seats=stats, audit=dict(audit))


def shard(job):
    root, stage, name, b, diagnostic = job
    out = root / stage / name / f"{b}.json.gz"
    if out.exists():
        return
    rows = [
        dict(
            block=k,
            games=[
                game_rows(root, name, k, swap, diagnostic) for swap in (False, True)
            ],
        )
        for k in range(b, b + 8)
    ]
    atomic(out, lambda f: f.write(gzip.compress(json.dumps(rows).encode(), mtime=0)))


def read_rows(root, stage, name, stages=STAGES):
    start, n = stages[stage]
    rows = []
    for b in range(start, start + n, 8):
        path = root / stage / name / f"{b}.json.gz"
        rows.extend(json.loads(gzip.decompress(path.read_bytes())))
    if [r["block"] for r in rows] != list(range(start, start + n)):
        raise ValueError("Incomplete match blocks")
    for row in rows:
        if sorted(s["seat"] for g in row["games"] for s in g["seats"]) != [0, 1, 2, 3]:
            raise ValueError("Unbalanced matchup")
    return rows


def run(root, workers, surplus=False, targeted=False):
    stages = (
        {"screen": (2171000, 384), "confirmation": (2180000, 2048)}
        if surplus
        else STAGES
    )
    cells = (
        ("parent", "v2-r4", "v2-r10", "v6-r4", "v6-r10", "hybrid") if surplus else CELLS
    )
    if targeted:
        stages = {"screen": (2190000, 384), "confirmation": (2200000, 2048)}
        cells = ("parent", "v6-r10", "target", "credit", "balanced")
    names = cells
    for stage, (start, n) in stages.items():
        jobs = []
        for name in names:
            path = (
                root / (name + ".json")
                if name != "parent"
                else Path("data/policies/arena_scale_64.npz")
            )
            immutable(
                root / stage / name / "config.json",
                dict(model=digest(path), start=start, walls=n),
            )
            jobs.extend(
                (root, stage, name, b, surplus or stage == "confirmation")
                for b in range(start, start + n, 8)
            )
        with ProcessPoolExecutor(workers) as pool:
            for i, _ in enumerate(pool.map(shard, jobs), 1):
                if i % 32 == 0 or i == len(jobs):
                    print(stage, i, len(jobs), flush=True)
        if stage == "screen":
            scores = {}
            for name in names:
                rows = read_rows(root, stage, name, stages)
                ss = [s for r in rows for g in r["games"] for s in g["seats"]]
                scores[name] = dict(
                    place=sum(s["place"] for s in ss) / len(ss),
                    cost=sum(s["paid"] for s in ss) / sum(s["hands"] for s in ss),
                )
                if surplus:
                    hands = sum(s["hands"] for s in ss)
                    if targeted:
                        scores[name]["win"] = sum(s["wins"] for s in ss) / hands
                    scores[name].update(
                        pushes=sum(
                            g["audit"].get("avoidable_push", 0)
                            for r in rows
                            for g in r["games"]
                        )
                        / hands,
                        points=sum(s["points"] for s in ss) / len(ss),
                    )
            if targeted:
                allowed = [
                    k
                    for k in cells[2:]
                    if scores[k]["pushes"] < scores["parent"]["pushes"]
                    and scores[k]["win"] > scores["v6-r10"]["win"]
                ]
                winner = min(allowed or cells[2:], key=lambda k: scores[k]["place"])
                immutable(
                    root / "selection.json",
                    dict(grid=scores, winner=winner, qualified=allowed),
                )
                print(scores, winner, flush=True)
                names = ["parent", winner]
                continue
            if surplus:
                allowed = [
                    k
                    for k in cells[1:]
                    if scores[k]["cost"] <= scores["parent"]["cost"]
                    and scores[k]["pushes"] < scores["parent"]["pushes"]
                ]
                if allowed:
                    winner = min(
                        allowed,
                        key=lambda k: (scores[k]["place"], -scores[k]["points"]),
                    )
                else:
                    winner = min(cells[1:], key=lambda k: scores[k]["pushes"])
                immutable(
                    root / "selection.json",
                    dict(grid=scores, winner=winner, qualified=allowed),
                )
                print(scores, winner, flush=True)
                names = ["parent", winner]
                continue

            def key(name):
                return scores[name]["place"], scores[name]["cost"]

            winner = min(CELLS[1:], key=key)
            combined = min(CELLS[-2:], key=key)
            immutable(
                root / "selection.json",
                dict(grid=scores, winner=winner, combined=combined),
            )
            print(scores, winner, flush=True)
            names = list(dict.fromkeys(("parent", winner, combined)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--surplus-from",
        type=Path,
        help="Paired combined policy supplying the risk and value weights",
    )
    p.add_argument(
        "--targeted",
        action="store_true",
        help="Screen narrower interventions after the surplus study",
    )
    a = p.parse_args()
    if a.targeted and not a.surplus_from:
        p.error("--targeted requires --surplus-from")
    if a.surplus_from:
        base = json.loads(a.surplus_from.read_text())
        immutable(a.root / "risk.json", dict(base, weights=[], scale=4))
        if a.targeted:
            for name, params in (
                ("target", [0, 0]),
                ("credit", [2, 0]),
                ("balanced", [2, 4]),
            ):
                immutable(
                    a.root / (name + ".json"),
                    dict(base, weights=[], scale=1, targeted=params),
                )
            immutable(
                a.root / "v6-r10.json", dict(base, weights=[], scale=1, surplus=[6, 10])
            )
        for v in (() if a.targeted else (2, 6)):
            for r in (4, 10):
                immutable(
                    a.root / f"v{v}-r{r}.json",
                    dict(base, weights=[], scale=1, surplus=[v, r]),
                )
        if not a.targeted:
            immutable(a.root / "hybrid.json", dict(base, scale=1, surplus=[6, 10]))
    run(a.root, a.workers, bool(a.surplus_from), a.targeted)
