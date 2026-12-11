"""Fetch a bounded, reusable public RiichiLab four-player ranked replay sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode
from uuid import UUID

LOGS = "https://logs.riichi.dev"
API = "https://api.riichi.dev/api/v1"


def fetch(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "30", url]
    )


def history(bot, limit):
    records = {}
    cursor = None
    while len(records) < limit:
        query = {"limit": min(50, limit - len(records))}
        if cursor:
            query["cursor"] = cursor
        page = json.loads(fetch(f"{API}/bots/{bot}/games?" + urlencode(query)))["data"]
        for game in page["games"]:
            if game["game_type"] == "ranked" and game["player_count"] == 4:
                records[game["game_id"]] = game
        next_cursor = page.get("next_cursor")
        if not page["has_more"] or not next_cursor or cursor == next_cursor:
            break
        cursor = next_cursor
    return list(records.values())[:limit]


def manifest(args):
    index = json.loads(fetch(LOGS + "/stats/batch-rating/v1/4p/latest.json"))
    day = next(d for d in index["dates"] if d["date"] == index["latest_date"])
    raw = fetch(LOGS + "/" + day["path"])
    decoded = gzip.decompress(raw)
    digest = day["path"].split(".")[-3]
    if digest not in {
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(decoded).hexdigest(),
    }:
        raise ValueError("Leaderboard digest mismatch")
    board = json.loads(decoded)
    entries = sorted(board["entries"], key=lambda r: r["rank"])
    names = {r["bot_id"]: r["bot_name"] for r in entries}
    limits = {
        r["bot_id"]: args.expert_games
        for r in entries[: args.top]
        if r["bot_id"] != args.bot_id
    }
    limits[args.bot_id] = args.bot_games
    rows = []
    for bot, n in limits.items():
        rows.extend(
            dict(g, bot_id=bot, name=names.get(bot, str(bot))) for g in history(bot, n)
        )
    return dict(board_date=board["date"], focal_bot_id=args.bot_id, records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache",
        type=Path,
        help="Existing snapshots are reused. Choose a fresh directory to refresh.",
    )
    parser.add_argument("--bot-id", type=int, default=770)
    parser.add_argument("--bot-games", type=int, default=128)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--expert-games", type=int, default=64)
    args = parser.parse_args()
    if min(args.bot_games, args.top, args.expert_games) < 0:
        parser.error("Sample sizes must be nonnegative")
    args.cache.mkdir(parents=True, exist_ok=True)
    path = args.cache / "manifest.json"
    if not path.exists():
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(manifest(args), ensure_ascii=False, indent=2))
        tmp.replace(path)
    records = json.loads(path.read_text())["records"]
    games = {g["game_id"]: g for g in records}

    def download(g):
        gid = str(UUID(g["game_id"]))
        date = g["played_at"][:10].replace("-", "/")
        dest = args.cache / (gid + ".jsonl.gz")
        data = (
            dest.read_bytes()
            if dest.exists()
            else fetch(f"{LOGS}/mjai-logs/{date}/{gid}.jsonl.gz")
        )
        events = gzip.decompress(data).splitlines()
        if (
            not events
            or json.loads(events[0])["type"] != "start_game"
            or json.loads(events[-1])["type"] != "end_game"
        ):
            raise ValueError(f"Incomplete replay {gid}")
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(download, games.values()))
    print(
        f"{len(games)} complete replays, {len(records)} seat histories in {args.cache}"
    )


if __name__ == "__main__":
    main()
