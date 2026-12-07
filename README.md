# Four-player riichi AI

Train an offline agent for Mahjong Soul ranked East–South matches. The first release plays complete hanchan on CPU. It includes a deterministic draw-discard control, a closed-hand shanten baseline and a small policy-gradient experiment. Start with [the current handoff](RESUME.md).

## Run locally or on xtx

From the repository root, with uv and Python 3.12 available:

```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest -v
uv run --locked python -m scripts.harness
uv run --locked python -m scripts.screen
uv run --locked python -m scripts.train
```

The last three commands write JSON to standard output. The training command fits five discard weights and evaluates the final weights on held-out walls. The committed outputs are in [data/scores](data/scores/). All commands work from a fresh clone without a server, replay download or GPU.

## Implement an agent

Implement `act(decision) -> int` and select an index from the current legal-action tuple. Index meanings are local to a decision. Build a fresh policy instance for each seat of a match if the policy has memory. Each decision contains the player's hand, public state and seat-filtered MJAI events. The engine collects all simultaneous responses before resolving calls. `play` returns the final scores and one-based placements in initial seat order.

```python
from maj.environment import play
from maj.agents import Shanten

print(play(42, [Shanten() for _ in range(4)]))
```

| Path | Contents |
|---|---|
| [Requirements](REQUIREMENTS.md) and [plan](plan/PLAN.md) | User contract and milestone decisions |
| [Research](research/README.md) and [metrics](docs/metrics.md) | Rules, engineering evidence and evaluation |
| [Experiments](experiments/README.md) | Preregistered predictions, results and interpretation |
| [maj](maj/) and [tests](tests/) | Match runner, policies and fixtures |
| [Scripts](scripts/README.md), [configs](configs/) and [data](data/README.md) | Reproduction commands, fixed run settings and evidence |
| [Progress](PROGRESS.md) and [loop log](LOOP_LOG.md) | Decisions and operational history |
