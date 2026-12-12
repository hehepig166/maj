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
uv run --locked python -m scripts.replay --seed 42 --agents discard-v1 shanten draw-discard shanten --output data/replays/discard-v1-42.html
```

Open the resulting HTML file in your browser, or include `--open` to launch it locally. On a training host, copy the single file to your desktop. The replay includes the table renderer, complete MJAI events, the decision trace and final standings.

The four agent arguments are in initial East, South, West, North order. The default replay lineup uses four value-context agents. Choose ukeire for a tile-efficiency opponent, push-fold for the fitted defensive challenger, or shanten for the original baseline. A linear seat loads the weights in `data/scores/rank-gradient.json`; pass `--weights PATH` to use another training output. Each invocation runs a new seeded match. Earlier score-only JSON files lack the moves needed for playback.

Use the arrows on the table to step by event, Space for autoplay, and the seat buttons to rotate the viewpoint. The side panel jumps between decisions, including passes, and shows all responding seats when multiple agents act at the same event. The replay contains all four hands for analysis. Each policy receives its ordinary seat-visible input during play.

Custom policies can export through the same API:

```python
from pathlib import Path
from maj.replay import record, write_html

# agents is a sequence of four Agent instances in initial seat order.
write_html(record(42, agents), Path("data/replays/custom.html"))
```

## Train the discard policies

```sh
uv run --locked python -m scripts.train_discard data/rollouts/discard-v1
uv run --locked python -m scripts.train_push_fold data/rollouts/push-fold
uv run --locked python -m scripts.compare_replay_policy data/rollouts/replay-policy-comparison
```

Supply a separate empty output directory for each run. The first script fits eight discard weights from final placement rewards with REINFORCE. The second fits hand-value and folding parameters by direct search over six policies. Both use the matching configurations in `configs/`. The third compares the bundled trained model with the original five-weight policy under one fixed mixed lineup. The replay command loads the frozen checkpoints from `data/policies/`.

These policies accept wins and declare legal riichi. Their learned choices concern discards in closed hands. Unseen improving-tile counts use the agent's hand, rivers, melds and dora indicators. Opponent-specific safety uses the rivers of riichi opponents.

## Play one hanchan against three AIs

```sh
uv run --locked python -m scripts.play --open
```

Live play uses the replay’s 3D board from your seat. Called tiles leave the river and join the caller’s exposed melds. You start in the East seat. Click or tap a legal tile once to discard it. With a keyboard, focus the tile and press Enter or Space. When you can call, the buttons appear centered between your discard river and your hand. Each distinct chi, pon or kan shows the tiles it uses. Tap a combination to call, or tap Pass. Exposed sets sit at the right end of each rack. Use the **AI move delay** slider to set the pause before each opponent move from 0 to 10 seconds. It starts at 2 seconds and remembers your setting in this browser. You can adjust it mid-turn or skip straight to your decision. The table pauses at each of your decisions. The browser receives your hand and public table information. Refreshing resumes the same turn. The local server saves each accepted choice to `data/local/table.json`; restart from the same directory to resume. Use `--port` and a different `--save` path for a separate table. After a win, each winner’s hand turns face up. For ron on a discard, the gold outline marks the winning tile in the discarder’s river, including when several players win on it. For tsumo, the outline marks the self-drawn tile in the winner’s rack. Use **Score details** in the call area to see han, fu, yaku and payments. Press **Next hand** there when ready. A refresh returns to the same result. After the final win, press **View final standings**. At match end, open Review this match to inspect every decision in the replay viewer, or start another hanchan.

The **Opponent model** selector at the top of the control panel shows the model shared by all three opponents and your hints. Choose another model on your turn to compare its recommendation on the same hand. The switch takes effect immediately. Refresh resumes the selected model, and replay labels each decision with the model active when it was made.

New tables use value-context. Select hand-v1 for the earlier policy trained on settled hand points and final placement. Use --policy calls-v2 for its predecessor. Resumed games keep their latest selected model. They open for value honors or all simples and adjust discards against announced riichi. Generate a replay with `--agents calls-v2 calls-v2 calls-v2 calls-v2`. Reproduce selection with `python -m scripts.train_calls OUTPUT` followed by `python -m scripts.train_calls OUTPUT2 --refine` from the locked environment.

## Inspect AI policy scores

Expand **AI policy scores** on the live table to see what the current policy would play from your hand. After an opponent acts, the panel shows its choice and the scores of its alternatives. To see the tiles behind those alternatives during a practice game, select **Reveal opponents’ alternative tiles**.

In a replay, open the same panel and step through decisions. **Played** marks the actual move. When reviewing your own seat, **AI pick** marks the policy’s recommendation. For hand-v1 discards, the highest weighted score wins among the candidates that pass its filters and achieve the best shanten. Chi and pon use shanten gain and tie-breakers. Rule decisions such as accepting a win display the reason. Every distinct legal move appears in one list. Trained discard policies supply the probabilities used by their sampler, the checkpoint temperature and the effective number of choices. Equivalent physical copies share the mass of one model action. Hand-v1 uses its training temperature of 0.45. Heuristic-only scores use a display softmax at temperature 1, reversing lower-is-better metrics such as shanten. During a numerical comparison, unscored alternatives show 0%. The percentages express relative policy preference for that decision. During a meld offer, opening **AI policy scores** also shows the percentages on the table buttons. Eligible chi and pon options show their heuristic scores. A rule-only response assigns 100% to the AI’s choice and 0% to the alternatives, even when the human played a different move. Hover over a scored percentage for its raw value.

The panel starts collapsed in both views. Newly exported HTML files include the scores and work offline. To add scores to an older standalone replay, export it again with the same seed, policies and weights.

## Reproduce the next discard experiments

Run each command in the locked environment and give it a new output directory.

```sh
python -m scripts.train_waits data/rollouts/waits
python -m scripts.train_risk data/rollouts/risk
python -m scripts.train_hand_reward data/rollouts/hand-reward
```

To run the live-table browser regression, run `uv run --locked python -m tests.browser` from the repository root and open [the browser test](http://127.0.0.1:8000/tests/browser/table.html). It checks single-click discards, chi, pon, all three kan types, hidden hands, responsive controls and win review on the shared 3D board.


## Play a tournament checkpoint

Open **Opponent model** at the live table. The **RL tournament · 16,384 hanchan** group contains A0–A2 (single training opponent), B0–B2 (fixed pool) and C0–C2 (growing pool). The digit identifies the training seed. Selecting a checkpoint updates all three opponents and the move advisor in the current match. Reloading restores the selection. To play the released policy, choose `wait-value`.

To start a separate practice save with A0 or generate a scored replay, run:

```sh
uv run --locked python -m scripts.play --port 8767 --save data/local/rl-a0.json --policy rl-a0
uv run --locked python -m scripts.replay --seed 624640000 --agents wait-value rl-a0 rl-b0 rl-c0 --output data/replays/tournament.html
```

## Play the learned retreat policy

`retreat-context` is an experimental opponent. It scores every legal discard and can give up tenpai or delay declaring riichi. Training samples its distribution. The live opponent plays its highest-scoring move. Its checkpoint stores the learned weights and temperature. A higher temperature spreads weight over more tiles. The target applies to the training population, so individual decisions can be nearly certain or have several close alternatives.

```sh
uv run --locked python -m scripts.play --port 8766 --save data/local/retreat-context.json --policy retreat-context --open
uv run --locked python -m scripts.replay --seed 144040 --agents hand-v1 hand-v1 hand-v1 retreat-context --start-event 1361 --output data/replays/retreat-example.html
```

Use `retreat-rl` or `retreat-expert` for the earlier checkpoints. Reproduce the experiments with fresh output directories. Expert initialization takes the NeSy training and validation JSONL files as its first two inputs.

```sh
python -m scripts.train_full_discard data/rollouts/retreat-rl
python -m scripts.fit_expert_discards TRAIN.jsonl VALIDATION.jsonl data/rollouts/expert-fit
python -m scripts.train_full_discard data/rollouts/retreat-expert --expert-init data/rollouts/expert-fit/expert.json
python -m scripts.train_full_discard data/rollouts/retreat-context --context
```

### Hand value in live play

Select **value-context** under **Opponent model** to use the same model for the advisor and all three AI seats. The discard panel shows average base ron and total tsumo payments for each tenpai continuation with publicly unseen waits. Red fives, visible indicators, legal yaku, melds, seat wind, round wind and own-discard furiten enter the calculation. The estimate excludes ura dora, ippatsu, honba and table sticks. A wait's availability and discard danger are scored separately. Earlier in a hand the policy values nearby suited draws and retains the trained direct dora-discard penalty.

To reproduce the two seeded direct searches, run `python -m scripts.fit_hand_value data/rollouts/value-fit` and `python -m scripts.fit_hand_value data/rollouts/furiten-fit --furiten`. Use a fresh output directory for each run.

The optional **value-calls** model uses value-context discards and compares the legal follow-up discards for otherwise tied chi shapes. Run `python -m scripts.compare_chi data/rollouts/chi-comparison` to reproduce the paired evaluation.

Choose **value-defensive** in **Opponent model** for the more cautious version of value-calls. Its fitting objective charges an extra 25% on points paid when dealing into ron. The live policy increases its discard danger weights against declared riichi. Run `python -m scripts.fit_deal_in_penalty data/rollouts/deal-in-penalty` to reproduce selection and compare deal-ins, wins and placement on held-out walls.

### Per-tile deal-in probabilities

Select **ron-risk** in **Opponent model** and expand **AI policy scores**. Each legal discard has a **Deal-in risk** estimate for at least one immediate legal ron. The percentage next to the bar is the policy's preference for playing that action. Red and ordinary copies share the same chance of dealing in. Their discard scores can differ because retaining a red five changes the value of your hand. The offline replay uses the same display. In live play, revealing opponents' alternative tiles also reveals their discard analysis.

The auxiliary predictor uses your hand, visible tiles, public meld counts, rivers and accepted riichi declarations. It estimates risk separately for each opponent, sets known-safe tiles to zero against that seat and combines the three estimates. The decision model combines this probability with its existing features for shanten, improving draws, hand value and defense. The target is immediate ron eligibility. No predicted payment is included in this probability.

Train and evaluate on CPU with the locked environment. Use empty output directories. The scripts compare all distinct legal candidate tile kinds at sampled turns against legal ron responses on copies of the simulator. They reserve separate groups of entire matches for fitting, calibration, model selection and evaluation. Starting wall seeds are 1,024 apart because a hanchan can consume multiple consecutive wall seeds. The silent mix also includes opponents who decline an optional riichi.

```sh
python -m scripts.train_ron_predictor data/rollouts/ron-original
python -m scripts.fit_ron_policy data/rollouts/ron-policy
python -m scripts.train_ron_predictor data/rollouts/ron-mixed --silent-mix
python -m scripts.fit_ron_policy data/rollouts/ron-transfer --compare-silent data/rollouts/ron-policy/policy.json
```

The policy tests load the corresponding frozen predictor files from `data/policies/`. The two prediction runs write a reproducible `predictor.json` and a `summary.json` each. The mixed run evaluates the previous predictor on identical positions. The transfer run holds the discard weights fixed and swaps the predictor across two lineups. The reported probabilities describe these simulated opponents. Human-game calibration is still unmeasured.

### Own win chance, wait value and yaku

Select **wait-value** in **Opponent model** to compare a discard's deal-in risk with your own winning chances. In **AI policy scores**, a tenpai discard shows the number of publicly unseen copies that allow ordinary ron and tsumo and the estimated win probability for each route. The riichi option names its planned discard and shows the forecast after declaring. Unseen copies may be in the wall, the dead wall or an opponent's hand.

The forecast uses simulated outcomes from comparable tenpai decisions. It follows the current wait until the hand ends or a discard changes the waits, declaration or number of open melds. A candidate's extra offensive score uses ron and tsumo probabilities multiplied by their respective mean eligible payments. Furiten blocks ron across the entire wait. A closed hand can still win by self-draw. Passing an offered ron after riichi blocks subsequent ron for that seat until the next hand.

Before tenpai the policy also recognizes nearby routes to iipeikou, sanshoku doujun, honitsu, chinitsu, daisangen and kokushi musou. The early shape bonus is bounded. The engine evaluates the actual completed hand, including competing decompositions and open-hand restrictions. Chi and pon still use the existing value-honor and open-tanyao call logic. The win and deal-in percentages are separate from the action preference shown by the bar.

```sh
uv run --locked python -m scripts.train_own_win data/rollouts/own-win
uv run --locked python -m scripts.fit_wait_policy data/rollouts/wait-value
```

Use fresh output directories. The second run uses the bundled forecast checkpoint. The final commitment correction and its independent validation are recorded in the campaign.

### Scale the wait-value learner

The configuration in [wait_value_scaling.json](configs/wait_value_scaling.json) defines three opponent schedules, paired seeds, the 16,384-hanchan budget per trajectory and disjoint evaluation walls. The CPU trainer starts from the shipped wait-value policy. It writes one metrics record and the opponent assignments after each batch of 32, plus frozen policy snapshots and optimizer state.

Run from a Git checkout and use one trainer per output directory. Rerunning the same command resumes its completed batches. A separate process can evaluate available checkpoints while training runs.

```sh
uv run --locked python -m scripts.train_wait_scaling data/rollouts/wait-scaling --revision "$(git rev-parse HEAD)" --workers 8
uv run --locked python -m scripts.evaluate_wait_scaling data/rollouts/wait-scaling development --watch --workers 8
uv run --locked python -m scripts.evaluate_wait_scaling data/rollouts/wait-scaling final --workers 8
```

The development evaluator writes `selection.json` when all registered development scores are present. Final evaluation verifies that selection against the complete development index. Each compressed evaluation file contains per-seat outcomes and paired control results for the same wall.

## Train the masked and visible-state research policies

The optional neural experiment uses PyTorch and NumPy. The initial CPU run used Python 3.12, riichienv 0.4.11, PyTorch 2.15.0+cpu and NumPy 2.5.5. The normal live-table environment uses the dependencies in `uv.lock`. Install the neural dependencies in a separate environment. On a Linux CPU training host with the workspace mounted, the following commands reproduce the training entry points.

```sh
uv venv --python 3.12 .venv-neural
uv pip install --python .venv-neural/bin/python riichienv==0.4.11 numpy==2.5.5
uv pip install --python .venv-neural/bin/python --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple torch==2.15.0+cpu
.venv-neural/bin/python -m unittest tests.test_visible_state tests.test_state_scorer
.venv-neural/bin/python -m scripts.train_state_policy data/rollouts/state --workers 32
.venv-neural/bin/python -m scripts.evaluate_state_policy data/rollouts/state development --workers 12
.venv-neural/bin/python -m scripts.evaluate_state_policy data/rollouts/state final --workers 16
```

The trainer writes complete batch checkpoints and resumes when given the same output directory. `configs/visible_state.json` sets the paired training walls and checkpoint budgets. To run the independent wait-choice benchmark, use `python -m scripts.benchmark_wait_choices OUTPUT --first 710000 --limit 512 --target 128` in the locked engine environment.


### Try situational riichi

Choose **situational-riichi** under **Opponent model**. For a fresh local practice table, run:

```sh
uv run --locked python -m scripts.play --port 8767 --save data/local/situational-riichi.json --policy situational-riichi --open
```

At a declaration opportunity, open **AI policy scores** and compare riichi with the best quiet tenpai discard. The notes list visible winning-tile counts, estimated base ron payment in dama, the share of unseen draws that could widen the wait, and the learned advantage for declaring now. The selected checkpoint favors riichi for a positive advantage and dama for a negative one. This estimate combines hand points and placement utility. The displayed action shares are the policy softmax. Dama is the ordinary discard action and leaves open the option of declaring later.

## Play on RiichiLab

### Connect a new model

Implement the existing `act(decision) -> int` interface. Return an index into `decision.legal`, preserving the exact tile (including red fives). Add a zero-argument factory under a unique name in `maj.call_policy.MATCH_POLICIES`. The live table, offline arena check, validation client and ranked client all use this registry. For instance, the `situational-riichi` factory loads its saved policy weights. An evaluation factory should return a fresh agent with frozen weights for each seat or game.

Run a complete local four-player hanchan through serialized observations, legal MJAI replies and the actual game engine. This works offline with the base dependencies. Substitute your registry name in any command below.

```sh
uv run --locked python -m scripts.riichilab local --policy situational-riichi --seed 42 --games 2
```

The adapter in `maj/riichilab.py` reconstructs the seat's public discard history from server events, decodes its RiichiEnv observation, calls the policy and checks the selected move against the server's menu. It preserves red fives, drawn versus held discards, chi/pon/kan tiles and request IDs. Riichi and its discard use two separate requests. Local checks use the project's Mahjong Soul preset. RiichiLab controls legality and scoring online and uses the Tenhou preset. [MJAI protocol](https://riichi.dev/docs/protocol) · [Arena rules and version changes](https://github.com/smly/RiichiEnv/discussions/286).

### Validate and play ranked games

Register a four-player bot on RiichiLab. Save its token as one line in an owner-only file outside the checkout. The default is `~/.config/maj/riichilab.token`. Alternatively pass `--token-file PATH` or set `RIICHILAB_TOKEN` privately. The online dependency group includes WebSocket and SOCKS proxy support. [Bot registration](https://riichi.dev/bots) · [Validation guide](https://riichi.dev/docs/validation).

Run validation once for a pending bot. The server activates it on success and returns `"passed": true`. For an active bot, go straight to ranked play. The default is one game per invocation. Each ranked command below plays exactly one match.

```sh
uv run --locked --extra riichilab python -m scripts.riichilab validate --policy situational-riichi --output data/local/arena-validation
uv run --locked --extra riichilab python -m scripts.riichilab ranked --policy situational-riichi --games 1 --output data/local/arena-ranked-01
```

For a 24-hour ranked session with the trained balanced policy on macOS, use the existing activated bot token. Keep the terminal open. The client prints its new log directory under `data/local/` and checks the deadline before each connection. A queued or active game may finish after the deadline.

```sh
caffeinate -i uv run --locked --extra riichilab python -m scripts.riichilab ranked --policy push-balanced --hours 24 --stop-file data/local/balanced.stop
```

To stop after the current game, run `touch data/local/balanced.stop` from the repository root in another terminal. Clear the stop file before starting another session. On Linux omit `caffeinate -i`. Use either `--hours` or `--games` to limit a ranked session.

For a longer session, set `--games N --stop-file data/local/arena.stop` when starting it. Create that file during play to finish the current game and exit before the next connection. If a connection is already waiting for a table, its game can still play. Remove the stop file before intentionally starting another session. Disconnecting mid-match can cause the server to substitute default moves for the rest of the game.

Use a fresh output directory for each online run. Each JSONL file contains the seat, round starts including your own hand, settlements, server-reported final scores, and a final client summary with action receipts. Check `ended`, `requests` and `acks` for incomplete games, rejected actions or defaults. Compare placements across ranked hanchan and check the bot's profile for its published rating. Validation plays three draw-discard opponents and serves as a connectivity and legality check. [Ranked play](https://riichi.dev/docs/ranked) · [Ratings](https://riichi.dev/docs/rating).

### Download public games and train an offline discard policy

From the project root, download CLANNAD's ranked history and up to 64 recent games for each of the three published four-player leaders. The command uses public endpoints and caches complete compressed MJAI replays by game ID. Reuse a directory to reproduce a snapshot or choose a fresh directory for newer games. Check the operator's data terms for the game dates you download. [Research use](https://github.com/smly/RiichiEnv/discussions/224) · [Policy change](https://github.com/smly/RiichiEnv/discussions/286).

```sh
python3 -m scripts.fetch_arena_replays data/cache/arena
```

The four scorers use the same seat-visible candidate features. The replay trainer reserves the focal bot (CLANNAD by default) for the playing-history audit and splits the three experts' other games by game ID. Fitting and full-match evaluation require the optional PyTorch and NumPy packages.

```sh
uv run --with torch --with numpy python -m scripts.train_arena_discards prepare data/local/arena --cache data/cache/arena
uv run --with torch --with numpy python -m scripts.train_arena_discards train data/local/arena
uv run --with torch --with numpy python -m scripts.train_arena_discards evaluate data/local/arena
```

The training command writes dev-selected weights, validation curves and held-out prediction scores. The evaluation command plays both development winners against frozen situational-riichi on paired offline Tenhou walls. To compare direct terminal placement rewards, run `scripts.tune_arena_reward` with an output directory and the selected uniform checkpoint path from `selection.json`. The research agent can be instantiated with `maj.arena_discard.ArenaDiscard(checkpoint_path)`.

To play a locally trained checkpoint, start a practice table with a separate save.

```sh
uv run --with torch --with numpy python -m scripts.play --arena-checkpoint data/local/arena/uniform-transformer.pt --save data/local/arena-practice.json --port 8768
```

Open http://127.0.0.1:8768/ and look for `arena-uniform-transformer` under **Opponent model**. Use the same checkpoint and save path to resume.

### Train discard choices with paired simulation

Train a research challenger from a saved imitation checkpoint under Mahjong Soul rules. Each trial forces an alternative discard from an exact copy of the same table, then plays through hand and match end. The learner sees seat-visible action features. Use a separate output directory for each run.

```sh
uv run --with torch --with numpy python -m scripts.train_paired_discards data/local/paired-rl data/local/arena/uniform-transformer.pt --exploration runner-up --workers 8
```

Use `--exploration efficiency` to also try the widest minimum-shanten discard when the parent gives up tile efficiency. The same outcome-based reward applies to both modes. The output contains sampled choices, training history, the development-selected `paired-discard.pt`, and the full independent match evaluation. The checkpoint works with the practice table's `--arena-checkpoint` option.

### Run a resumable discard-RL scaling study

Activate the training environment with PyTorch, NumPy and the dependencies in this checkout. From the repository root, pass an output directory on the workspace disk and the frozen imitation checkpoint.

```sh
bash scripts/run_discard_scaling.sh data/local/discard-scaling data/local/arena/uniform-transformer.pt
```

The default study trains on 512, 2,048 and 8,192 source hanchan with 1, 4 and 16 futures per decision. Each pair of candidate discards shares an undrawn wall. The initial future follows the native game. Later futures permute the remaining live draws while preserving the dead wall and concealed hands. The objective uses the actual paired hand-end payoff. The playing test uses complete Mahjong Soul hanchan. Every budget is fitted with two training shuffles and two learning rates. The runner writes the final paired comparisons and compute totals to `report.json`.

- `data/` stores compressed rollout shards. The stored high-repeat arrays supply every smaller budget.
- `fits/` stores per-epoch development scores, the selected policy, and recoverable optimizer and random-generator state for each cell.
- `playing/` stores seat-rotated match outcomes on separate screening and confirmation walls. Run the same command again to resume from completed work.
- Set `ROLLOUT_WORKERS`, `FIT_WORKERS` and `EVAL_WORKERS` to the number of processes available. A CUDA-enabled PyTorch environment can use `FIT_DEVICE=cuda FIT_WORKERS=1`. Rollouts and playing tests use CPU processes.

An optional third argument is a JSON file overriding the default grid. For a quick end-to-end check, use `{"walls":[8,32],"futures":[1,4],"seeds":[47],"dev_walls":8,"diagnostic_walls":8,"screen_walls":8,"confirm_walls":16}`. User-defined wall ranges must be disjoint. To extend a run, retain the same parent, train/dev/diagnostic starts and maximum future count, and add larger training budgets. The collector appends new walls, including to a partial last shard. When a prior confirmation has already been read, choose fresh `screen_start` and `confirm_start` values and a new `PLAYING_DIR` for the extension. Set a new output directory when increasing the maximum futures per position. [Default budget and wall settings](scripts/discard_scaling_config.py).

For the registered full grid, a second learner can reuse its cached returns. It fits a ridge-regression correction to the 48-dimensional frozen Transformer output and saves ordinary practice-table checkpoints. Run it in a separate output directory with the same parent.

```sh
python -m scripts.fit_discard_value data/local/discard-scaling/data data/local/discard-value data/local/arena/uniform-transformer.pt
```

## Play the released Transformer

Choose **arena-scale-64** in **Opponent model**, or start a separate game with the packaged CPU model.

```sh
uv run --locked python -m scripts.play --policy arena-scale-64 --port 8769 --save data/local/arena-scale-64.json
```

The NumPy weights in `data/policies/arena_scale_64.npz` come from the selected ×64 checkpoint (SHA-256 `b720bbf7976b9743aa61442211e9fca99f5f4d349d5ca79b332e18420e0fcf4b`). Training and loading arbitrary PyTorch checkpoints still require PyTorch.

## Train with concealed-hand uncertainty

Use the largest plain Transformer from the discard-value study as the parent checkpoint. The following commands train action-value heads, select a correction strength on separate walls and run the frozen choice in 100 held-out Mahjong Soul hanchan against situational-riichi.

```sh
python -m scripts.train_hidden_discards data/local/discard-value/w8192-f16/policy.pt data/local/hidden-discards --workers 8
python -m scripts.evaluate_hidden_discards data/local/discard-value/w8192-f16/policy.pt data/local/hidden-discards --workers 8
```

Completed shards can be reused when restarting in the same output directory. The training manifest records the parent digest. Each simulated choice shares future draws and concealed-hand perturbations across the candidate discards. The selected checkpoint uses only public observations during play. See `selection.json` for its filename scale and digest, `fit.json` for development losses, and `final-summary.json` for the wall-paired result from 100 games. Individual game outcomes are in `final/`.

## Train and play the risk-aware challenger

Use the research environment with PyTorch and NumPy. Run from the repository root with a fresh output directory on the training disk. The first two commands label immediate ron settlements and fit independent and shared risk and payment networks. The next two fit paired hand returns, then compare models in complete hanchan. The final two commands search over wait earnings and potential losses, then restrict the intervention to higher-risk decisions.

```sh
python -m scripts.collect_ron_cost data/local/risk --workers 8
python -m scripts.fit_ron_cost data/local/risk
python -m scripts.train_push_value data/local/risk/selected.json data/local/push --workers 8
python -m scripts.evaluate_push_value data/local/push --workers 8
python -m scripts.evaluate_push_value data/local/surplus --surplus-from data/local/push/combined-12.json --workers 8
python -m scripts.evaluate_push_value data/local/target --surplus-from data/local/push/combined-12.json --workers 8 --targeted
```

Each evaluation writes `selection.json` before confirmation. The runs use fixed independent wall ranges. Rerunning with those ranges reproduces the study. Use fresh ranges to confirm a later tuning decision.

To try the balanced policy with an independent save, run the command below and open [the practice table](http://127.0.0.1:8770/). Retain the same checkpoint and save path to resume. Expand **AI policy scores** to see estimated immediate ron risk, expected loss on the discard and payment on a win when ready.

```sh
python -m scripts.play --push-checkpoint data/local/target/balanced.json --save data/local/push-balanced.json --port 8770
```
