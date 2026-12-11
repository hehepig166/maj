import random
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "optional RL dependencies")
class DiscardScalingTests(unittest.TestCase):
    def test_live_wall_permutation_preserves_published_tiles_and_changes_next_draw(
        self,
    ):
        from maj.environment import engine
        from scripts.scale_discard_rollouts import live_wall
        from riichienv.convert import tid_to_mjai
        from riichienv import ActionType

        game = engine(12)
        p = game.reset(seed=12)
        clone = game.clone()
        wall = game.wall
        clone.wall = live_wall(game, random.Random(147))
        self.assertEqual(clone.wall[:14], wall[:14])
        self.assertEqual(sorted(clone.wall), sorted(wall))
        self.assertNotEqual(clone.wall[-1], wall[-1])
        self.assertEqual(clone.hands, game.hands)
        self.assertEqual(clone.dora_indicators, game.dora_indicators)
        self.assertEqual(clone.mjai_log, game.mjai_log)
        self.assertEqual(game.wall, wall)
        upcoming = clone.wall[-1]
        seat, obs = next(iter(p.items()))
        cut = next(
            a for a in obs.legal_actions() if a.action_type == ActionType.Discard
        )
        follow = clone.step({seat: cut})
        if clone.mjai_log[-1]["type"] != "tsumo":
            follow = clone.step(
                {
                    s: next(
                        a for a in o.legal_actions() if a.action_type == ActionType.Pass
                    )
                    for s, o in follow.items()
                }
            )
        self.assertEqual(clone.mjai_log[-1]["pai"], tid_to_mjai(upcoming))

    def test_nested_subsets_and_partial_write_recovery(self):
        import numpy as np
        from scripts.scale_discard_rollouts import STARTS, atomic, immutable
        from scripts.fit_discard_scaling import dataset

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "train").mkdir()
            start = STARTS["train"]
            point = np.array(
                [[[0, 4000], [3000, 0]], [[1000, 0], [0, 160000]]], dtype=np.int32
            )
            np.savez(
                root / "train" / f"{start:09}.npz",
                blocks=[start, start + 1],
                meta=[[start, 1, 1, 1, 0, 1], [start + 1, 1, 1, 1, 1, 0]],
                x=np.zeros((2, 14, 1), np.float32),
                lengths=[2, 2],
                points=point,
            )
            a = dataset(root, "train", 1, 1)
            b = dataset(root, "train", 2, 2)
            self.assertEqual(a[-1].shape, (1, 1))
            self.assertEqual(a[-1][0, 0].item(), b[-1][0, 0].item())
            self.assertEqual(b[-1][1, 1].item(), 2.0)
            manifest = root / "manifest.json"
            immutable(manifest, {"seed": 1})
            with self.assertRaises(ValueError):
                immutable(manifest, {"seed": 2})

            def fail(f):
                f.write(b"incomplete")
                raise RuntimeError()

            with self.assertRaises(RuntimeError):
                atomic(manifest, fail)
            self.assertFalse(any(root.glob(".partial-*")))
            immutable(manifest, {"seed": 1})

    def test_interrupted_fit_recovers_same_policy_and_curve(self):
        from unittest.mock import patch
        import json
        import torch
        from maj.arena_discard import ChoiceModel
        from scripts import fit_discard_scaling as trainer

        torch.manual_seed(100)
        model = ChoiceModel(3, "linear")
        x = torch.randn(12, 3, 3)
        mask = torch.ones((12, 3), dtype=torch.bool)
        pair = torch.tensor([[0, 1]] * 12)
        returns = torch.linspace(-1, 1, 12)
        old = model(x, mask).log_softmax(-1).detach()
        batch = x, mask, pair, returns, old
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent = root / "parent.pt"
            torch.save(dict(width=3, arch="linear", state=model.state_dict()), parent)
            (root / "collection.json").write_text("{}")
            full = (root, root / "full", parent, 512, 1, 47, "cpu", 32)
            resumed = (root, root / "resumed", *full[2:])
            original = trainer.save_pt

            def interrupt(path, value):
                original(path, value)
                if path.name == "recovery.pt" and value["epoch"] == 2:
                    raise InterruptedError()

            with patch.object(trainer, "prepare", return_value=batch):
                trainer.fit(full)
                with patch.object(trainer, "save_pt", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        trainer.fit(resumed)
                trainer.fit(resumed)
            a = full[1] / trainer.label(512, 1, 47)
            b = resumed[1] / trainer.label(512, 1, 47)
            self.assertEqual(
                json.loads((a / "fit.json").read_text())["curves"],
                json.loads((b / "fit.json").read_text())["curves"],
            )
            for k, v in torch.load(a / "policy.pt", weights_only=True)["state"].items():
                torch.testing.assert_close(
                    v,
                    torch.load(b / "policy.pt", weights_only=True)["state"][k],
                    rtol=0,
                    atol=0,
                )

    def test_value_direction_can_be_deployed_in_existing_transformer_head(self):
        import torch
        from maj.arena_discard import ChoiceModel
        from scripts.fit_discard_value import estimate

        torch.manual_seed(48)
        model = ChoiceModel(3, "transformer").eval()
        x = torch.randn(7, 3, 3)
        mask = torch.ones(7, 3, dtype=torch.bool)
        with torch.no_grad():
            h = model.encoder(model.project(x), src_key_padding_mask=~mask)
            d = (h[:, 1] - h[:, 0]).double()
            r = torch.randn(7, dtype=torch.double)
            w = estimate(d, r, 0.01)
            old = model(x, mask)
            model.score.weight.add_(8 * w.float()[None])
            logits = model(x, mask)
            torch.testing.assert_close(
                logits, old + 8 * (h @ w.float()), atol=1e-5, rtol=1e-5
            )
