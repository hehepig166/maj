# maj

A Python environment for offline four-player riichi mahjong under Mahjong Soul ranked East–South rules. It runs seeded matches on CPU using RiichiEnv and supports rule-based and trainable agents. [Setup and commands](STARTUP.md)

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
