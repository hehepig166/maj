# Deploy maj

Extract the ZIP and open a terminal in the extracted `maj-v0.4.0` folder, alongside `uv.lock`. Installation needs a CPU, uv, and internet access to fetch Python 3.12 and any dependencies missing from the local cache. The model weights are already in the archive. [Install uv](https://docs.astral.sh/uv/getting-started/installation/).

Choose **arena-scale-64** from **Opponent model** to try the new challenger. It scores ordinary discards before anyone declares riichi. It uses situational-riichi for calls, declarations and responses to riichi. The locked installation includes NumPy for CPU inference.

## Host recorded games from a Git clone

On a Linux server with Docker Engine and Compose v2, Git, Python 3, `sha256sum` and `unzip`, point a DNS name at the host and make TCP 80/443 available to Caddy. Use the published repository's main branch to get the server launcher and versioned ZIP.

```sh
git clone https://github.com/hehepig166/maj.git
cd maj
bash release/server/setup.sh mahjong.example.com alice bob
```

Replace the domain and player IDs. Enter each player's password when prompted. The launcher verifies the SHA-256 sidecar and builds the table image from the v0.4.0 ZIP in this checkout. Each account has an independent human-versus-three-AIs table, initially using situational-riichi. Share the HTTPS address and tell players that the host keeps their decisions and completed replays.

The server's local configuration and player data live in `data/local/server/`. Subsequent restarts use the saved configuration. Running setup again configures the full list of accounts and prompts for their passwords. Back up the records directory, including symlinks, outside this checkout before replacing the deployment.

```sh
cd data/local/server
docker compose ps
docker compose logs --tail=50 gateway table-alice
ls records/alice/matches
ls records/alice/finished
```

Each match gets a resumable JSON file on its first save. On completion, `finished/<ID>.json.gz` holds the full MJAI log, decisions, scores and ranks. Starting another match preserves the earlier files. To render a completed game as a portable HTML replay, substitute its ID in both paths. The result appears in `records/alice/` on the server.

```sh
docker compose exec -T table-alice python record_table.py export /records/finished/ID.json.gz /records/ID.html
```

## Add Mahjong to an existing Nginx site

The browser-based service gives each browser a private resumable table under `/mahjong/`. Every new hanchan starts with situational-riichi. Players can change opponents or choose **Start a new match** to abandon a match and start again. Confirming keeps the partial match in `matches/`. Completed replays use the same archive format as the account-based service above. A browser cookie identifies the table. Keep the records directory outside the web root and preserve cookies to resume the same game.

Extract the v0.4.0 ZIP and run `uv sync --locked --python 3.12` inside the extracted directory. Run the following from the extracted directory under a service account with a private writable records directory. Set `SITE_ORIGIN` to the exact public origin, including the scheme. The server binds only to loopback.

```sh
PYTHONPATH="$PWD" .venv/bin/python release/server/public_table.py \
  --origin "$SITE_ORIGIN" --records /var/lib/maj-table --port 18765
```

Add the following locations inside the existing site's Nginx server block. The upstream receives the original URI. Link the home page to `/mahjong/`.

```nginx
location = /mahjong { return 301 /mahjong/; }
location ^~ /mahjong/ {
    client_max_body_size 1k;
    proxy_pass http://127.0.0.1:18765;
}
```

## Start the table

Run these commands on macOS, Linux or Windows.

```sh
uv sync --locked --python 3.12
uv run --locked python -m scripts.play --policy arena-scale-64
```

Open the [local table](http://127.0.0.1:8765/). **Opponent model** shows the active policy for the three opponents and your advisor. The table saves to `data/local/table.json`. Stop with Ctrl+C and run the same command to resume. To move a game to a new release, stop the server and copy that save into the same location in the new folder.

To play one of the nine trained checkpoints, choose an A0–C2 entry in the opponent selector’s **RL tournament** group, or start a fresh table with `--policy rl-b0`. B0 is the fixed-opponent-pool challenger. The command above opens arena-scale-64 on a fresh save.

For a remote CPU host, run the same commands on the host. On your laptop, open an SSH tunnel using your host name, then open the [forwarded table](http://127.0.0.1:18765/).

```sh
ssh -N -L 18765:127.0.0.1:8765 xtx
```

## Check the installation

```sh
uv run --locked python -m unittest discover -q
```

The [project guide](../STARTUP.md) covers replay export, evaluation and training.
