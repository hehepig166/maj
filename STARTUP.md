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
