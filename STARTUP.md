# Run maj

From the repository root, use uv and Python 3.12 to install the locked dependencies, run the tests and play the seeded smoke matches. The same commands run on a CPU training host.

```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest -v
uv run --locked python -m scripts.harness
```

The harness prints one JSON array. It plays seeds 17, 18 and 17 and checks that the repeated match produces the same result, that scores sum to 100,000 and that all four ranks are assigned.

## Evaluate and train

```sh
uv run --locked python -m scripts.screen
uv run --locked python -m scripts.train
```

The screen evaluates the shanten agent against three draw-discard opponents with seat rotation. Training fits five discard-policy weights against shanten opponents and evaluates the final weights on held-out seeds. Both scripts print JSON to standard output. Run settings are in [configs/](configs/).

## Export a match replay

```sh
uv run --locked python -m scripts.replay --seed 42 --agents linear shanten draw-discard shanten --output data/replays/match-42.html
```

Open the resulting HTML file in your browser, or include `--open` to launch it locally. On a training host, copy the single file to your desktop. The replay includes the table renderer, complete MJAI events, the decision trace and final standings.

The four agent arguments are in initial East, South, West, North order. The default lineup uses four shanten agents. A linear seat loads the weights in `data/scores/rank-gradient.json`; pass `--weights PATH` to use another training output. Each invocation runs a new seeded match. Earlier score-only JSON files lack the moves needed for playback.

Use the arrows on the table to step by event, Space for autoplay, and the seat buttons to rotate the viewpoint. The side panel jumps between decisions, including passes, and shows all responding seats when multiple agents act at the same event. The replay contains all four hands for analysis. Each policy receives its ordinary seat-visible input during play.

Custom policies can export through the same API:

```python
from pathlib import Path
from maj.replay import record, write_html

# agents is a sequence of four Agent instances in initial seat order.
write_html(record(42, agents), Path("data/replays/custom.html"))
```
