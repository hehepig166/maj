# Milestones
1. Target standard ranked four-player East–South play. Identify the official profile and audit the simulator. Delegate adjudication to an existing engine with an explicit profile. Expose only player-visible decisions.
2. Ship a CPU baseline and run complete matches. Freeze a comparison protocol before measuring performance.
3. Improve discard efficiency, then imitate that teacher and train against frozen opponents with terminal placement rewards. Move larger runs to xtx once the repository and parity evidence are portable.

Decisions for kickoff: one Python package, one engine, no GPU scheduler. Use a private GitHub repository by default. Preserve raw, per-game results. Treat parity and policy strength as separate questions.
