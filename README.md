# maj

A Python environment for offline four-player riichi mahjong under Mahjong Soul ranked East–South rules. It runs seeded matches on CPU using RiichiEnv and supports rule-based and trainable agents. [Setup and commands](STARTUP.md)

To host a table for each player and archive completed matches, follow the [server deployment guide](release/STARTUP.md#host-recorded-games-from-a-git-clone). For a local table, follow the [release quick start](release/STARTUP.md).

To test a new model offline and play it on the four-player RiichiLab ladder, follow the [arena integration guide](STARTUP.md#play-on-riichilab).

## Take a seat

```sh
uv run --locked python -m scripts.play --open
```

Play a ranked-rules hanchan against three local AIs. Refresh or restart the server to resume your saved match. Select **ron-risk** and open **AI policy scores** to see the estimated chance of dealing in with each legal discard. Choose **wait-value** to also inspect ron and tsumo chances on your tenpai waits.

Select **situational-riichi** to play against the experimental B0 challenger. On eligible tenpai decisions, expand **AI policy scores** to see the quiet wait, its silent payment and the learned value of declaring now.

## Watch a match

```sh
uv run --locked python -m scripts.replay --seed 42 --agents discard-v1 shanten draw-discard shanten --open
```

Seat 1 uses the trained discard model in this example. Step through a complete match, rotate the table, jump between hands and inspect each policy's selected move and legal alternatives. The HTML file opens offline in a modern browser. [Replay options](STARTUP.md#export-a-match-replay)

## Play a match

```python
from maj.agents import Shanten
from maj.environment import play

result = play(seed=42, agents=[Shanten() for _ in range(4)])
print(result["scores"], result["ranks"])
```

Scores and one-based ranks are returned in initial seat order. To implement a policy, define `act(decision) -> int` and return an index into `decision.legal`. Each decision includes the player's hand and seat-visible events. The index applies only to that decision. Give each seat its own instance if the agent maintains state.

| Directory | Contents |
|---|---|
| [maj/](maj/) | Match runner, agent interface, draw-discard and shanten baselines, linear policy |
| [scripts/](scripts/) | Replay checks, baseline evaluation and CPU training |
| [configs/](configs/) | Seeds and parameters used by the scripts |
| [data/](data/) | Recorded scores, ranks and training outputs in JSON |
| [tests/](tests/) | Unit tests and fixed-deal rule checks |

[Public RiichiLab replay downloads and offline policy training](STARTUP.md#download-public-games-and-train-an-offline-discard-policy) support comparisons of linear, MLP and Transformer discard policies.
