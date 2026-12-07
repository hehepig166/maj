# Evaluation protocol

One sample of gameplay is one completed hanchan. Score the nominated seat using its one-based terminal placement. Lower mean placement is better. Also report fourth-place frequency and mean raw final points to expose tradeoffs. Room rank points require a separately specified room and rank.

Pair candidate and control on the same initial seat, seed, engine, and frozen opponents. Rotate all four seats per seed. Actions may change later deals and match duration. For uncertainty, average the four paired rank differences within each seed, then compute the mean and a two-sided 95% t interval across independent seed blocks. Keep the raw rows, checkpoint, configuration and dependency lock. A zero observed standard error in a saturated screen gives no population guarantee. Never pool hands as independent observations. Training and development seeds are disjoint; confirm selected improvements on new seeds and stronger opponents.
