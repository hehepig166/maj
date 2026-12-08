"""Run the v0.2.0 table with one durable save per match."""
import gzip
import json
import sys
from pathlib import Path

from maj.replay import write_html
from maj.table import Table
from scripts import play


class RecordingTable(Table):
    def save(self, path):
        match = path.parent / "matches" / f"{self.id}.json"
        super().save(match)
        # A relative link also works when the data directory is restored elsewhere.
        link = path.with_suffix(".link")
        link.unlink(missing_ok=True)
        link.symlink_to(match.relative_to(path.parent))
        link.replace(path)
        if self.game.done():
            replay = path.parent / "finished" / f"{self.id}.json.gz"
            if not replay.exists():
                replay.parent.mkdir(parents=True, exist_ok=True)
                temp = replay.with_suffix(".tmp")
                with gzip.open(temp, "wt", encoding="utf-8") as out:
                    json.dump(dict(self.finished_replay(), table_id=self.id,
                                   version="v0.2.0", initial_policy=self.initial_policy,
                                   policy_changes=self.policy_changes), out, separators=(",", ":"))
                temp.replace(replay)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "export":
        source, output = map(Path, sys.argv[2:])
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            write_html(json.load(stream), output)
    else:
        play.Table = RecordingTable
        play.main()
