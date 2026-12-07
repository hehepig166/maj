# Agent methods

| Evidence | Implication for this project |
|---|---|
| REPORTED. Suphx used deep RL, global reward prediction, oracle guiding and run-time adaptation on Tenhou. [Li et al.](https://arxiv.org/abs/2003.13590) | Final placement makes credit assignment across hands difficult. Start with a terminal-reward control before adding a learned value function. Its reported Tenhou strength does not measure this environment. |
| REPORTED. Mjx exposes a multi-agent framework and discusses shanten-based and learned agents. [Mjx paper](https://ieee-cog.org/2022/assets/papers/paper_162.pdf) | A deterministic efficiency policy is a cheap opponent and label source. It ignores deal-in risk and endgame incentives. |
| VERIFIED locally. RiichiEnv supplies legal actions, hand evaluation and an explicit MJSoul preset. See maj/environment.py and tests/. [Upstream](https://github.com/smly/RiichiEnv) | Share one adjudicator across all agents. Preserve the rule lock and run replay fixtures before engine upgrades. |
| REPORTED. Mortal is a deep RL riichi agent with an MJAI interface. [Author repository](https://github.com/Equim-chan/Mortal) | A versioned external opponent would make a better later strength anchor. Record model version and rule compatibility before comparisons. |

## Three development directions

1. Improve the teacher with live-copy ukeire, then compare adding genbutsu defense independently. Measure fourth rate as well as rank.
2. Imitate the teacher's legal actions from seat-visible rollouts. Hold out whole matches. Measure agreement and head-to-head placement to separate copying accuracy from policy quality.
3. Optimize terminal rank against frozen opponents. Wave 02 tests the estimator on five features. A value baseline and a frozen opponent pool are candidates if variance or specialization dominates. Keep oracle information out of actor inputs.
