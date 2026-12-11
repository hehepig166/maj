import json
import tempfile
import unittest

from riichienv import ActionType, GameRule, MjaiReplay, RiichiEnv
from riichienv.convert import tid_to_mjai
from maj.call_policy import situational_riichi
from maj.efficiency import unseen_counts
from maj.environment import observe, run_match
from maj.replay_discard import public_discards, restore_copies


class ArenaReplayTests(unittest.TestCase):
    def test_indicators_and_chi_restrictions_at_discard_time(self):
        events = [
            dict(type="start_kyoku", dora_marker="5mr"),
            dict(type="chi", actor=1, pai="3s", consumed=["4s", "5sr"]),
            dict(type="dahai", actor=1, pai="1p"),
            dict(type="dora", dora_marker="W"),
            dict(type="dahai", actor=2, pai="1m"),
        ]
        first, second = public_discards(events)[0]
        self.assertEqual(first[2], (16,))
        self.assertEqual(first[4], {20, 23})
        self.assertEqual(list(map(tid_to_mjai, second[2])), ["5mr", "W"])
        self.assertFalse(second[4])

    def test_logged_discard_matches_native_visibility_menu_and_policy(self):
        seed = 1
        game = RiichiEnv(
            seed=seed, game_mode="4p-red-half", rule=GameRule.default_tenhou()
        )
        agent = situational_riichi()
        native = {}

        def key(d):
            return (
                d.round_wind,
                d.hand_index,
                d.honba,
                d.seat,
                tuple(map(len, d.discards)),
            )

        def capture(d, pick):
            if not any(d.riichi) and all(
                a.action_type == ActionType.Discard for a in d.legal
            ):
                native[key(d)] = (
                    unseen_counts(d),
                    {tid_to_mjai(a.tile) for a in d.legal},
                    tid_to_mjai(d.legal[pick].tile),
                )

        run_match(game, seed, [agent] * 4, capture)
        count = 0
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl") as file:
            for event in game.mjai_log:
                print(json.dumps(event), file=file)
            file.flush()
            replay = MjaiReplay.from_jsonl(file.name, "tenhou")
            for hand, discards in zip(
                replay.take_kyokus(), public_discards(game.mjai_log), strict=True
            ):
                for seat in range(4):
                    for obs, action in hand.steps(seat=seat, skip_single_action=True):
                        d = observe(obs)
                        if (
                            key(d) not in native
                            or action.action_type != ActionType.Discard
                        ):
                            continue
                        _, _, markers, declaring, forbidden = discards[
                            sum(map(len, d.discards))
                        ]
                        if declaring or any(
                            a.action_type != ActionType.Discard for a in d.legal
                        ):
                            continue
                        restored = restore_copies(d, obs.melds, markers, forbidden)
                        visible, menu, actual = native[key(d)]
                        self.assertEqual(unseen_counts(restored), visible)
                        self.assertEqual(
                            {tid_to_mjai(a.tile) for a in restored.legal}, menu
                        )
                        self.assertEqual(
                            tid_to_mjai(restored.legal[agent.act(restored)].tile),
                            actual,
                        )
                        count += 1
        self.assertGreater(count, 300)
