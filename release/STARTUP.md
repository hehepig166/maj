# Deploy maj

Extract the ZIP and open a terminal in the extracted `maj-v0.2.0` folder, alongside `uv.lock`. Installation needs a CPU, uv, and internet access to fetch Python 3.12 and any dependencies missing from the local cache. The model weights are already in the archive. [Install uv](https://docs.astral.sh/uv/getting-started/installation/).

## Start the table

Run these commands on macOS, Linux or Windows.

```sh
uv sync --locked --python 3.12
uv run --locked python -m scripts.play --policy wait-value
```

Open the [local table](http://127.0.0.1:8765/). **Opponent model** shows the active policy for the three opponents and your advisor. The table saves to `data/local/table.json`. Stop with Ctrl+C and run the same command to resume. To move a game to a new release, stop the server and copy that save into the same location in the new folder.

To play one of the nine trained checkpoints, choose an A0–C2 entry in the opponent selector’s **RL tournament** group, or start a fresh table with `--policy rl-b0`. B0 is the fixed-opponent-pool challenger. The command above opens the released wait-value policy on a fresh save.

For a remote CPU host, run the same commands on the host. On your laptop, open an SSH tunnel using your host name, then open the [forwarded table](http://127.0.0.1:18765/).

```sh
ssh -N -L 18765:127.0.0.1:8765 xtx
```

## Check the installation

```sh
uv run --locked python -m unittest discover -q
```

The [project guide](../STARTUP.md) covers replay export, evaluation and training.
