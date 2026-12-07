import json
from pathlib import Path
from maj.agents import DrawDiscard
from maj.environment import play

if __name__ == "__main__":
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/harness.json").read_text())
    rows = [play(seed, [DrawDiscard() for _ in range(4)]) for seed in config["seeds"]]
    print(json.dumps(rows, indent=2))
    assert rows[0] == rows[-1]
    assert all(sum(r["scores"]) == 100_000 and sorted(r["ranks"]) == [1, 2, 3, 4] for r in rows)
