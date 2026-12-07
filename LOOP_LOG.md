# Operational log

- 2026-12-07 · Added five behavioral tests derived from the ranked rules. Both South 4 threshold paths, temporary and riichi furiten, own-discard furiten and zero-score continuation matched the published outcomes. CPU only.
- 2026-12-07 · Completed 256 CPU training games and 128 held-out games for wave 02. No queued jobs or GPU allocation. Results and checkpoint in data/scores/rank-gradient.json.
- 2026-12-07 · Completed 80 CPU baseline matches. Switched the next comparison to frozen shanten opponents.
- 2026-12-07 · Repaired reset-only seeding and retained failed and repaired outputs. Verified known tenpai and starting-score anchors before running the waves.
