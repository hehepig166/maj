import random
from pathlib import Path

from importlib.util import find_spec
import tempfile
import unittest



@unittest.skipUnless(find_spec("torch"), "optional RL dependencies")
class HiddenDiscardTests(unittest.TestCase):
    def test_hidden_future_preserves_focal_and_public_tiles(self):
        from maj.environment import engine
        from riichienv import calculate_shanten
        from scripts.train_hidden_discards import hidden_future
        game = engine(73)
        pending = game.reset(seed=73)
        seat = next(iter(pending))
        trial, swaps = hidden_future(game, seat, random.Random(73))
        assert swaps > 0
        assert trial.hands[seat] == game.hands[seat]
        assert trial.wall[:14] == game.wall[:14]
        assert trial.dora_indicators == game.dora_indicators
        def pool(g):
            return sorted(g.wall + [t for h in g.hands for t in h])
        assert pool(game) == pool(trial)
        assert list(map(calculate_shanten, game.hands)) == list(map(calculate_shanten, trial.hands))
        assert trial.mjai_log == game.mjai_log
        assert trial.hands != game.hands


    def test_public_correction_uses_same_candidate_order_as_training(self):
        import torch
        from maj.arena_discard import ArenaDiscard, inputs, public_value_features
        from maj.environment import engine, observe
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        from maj.arena_discard import ChoiceModel, eligible
        from maj.call_policy import situational_riichi
        for seed in range(100):
            g = engine(seed)
            d = observe(next(iter(g.reset(seed=seed).values())), trace=True)
            if eligible(d):
                break
        idx, rows, _ = inputs(d, situational_riichi())
        model = ChoiceModel(len(rows[0]), "transformer")
        length = len(public_value_features(d, idx, rows)[0])
        w = torch.linspace(-1, 1, length)
        path = tmp_path / "policy.pt"
        torch.save(dict(width=len(rows[0]), arch="transformer", state=model.state_dict(),
                        public_value_weights=w), path)
        agent = ArenaDiscard(path)
        x = torch.tensor(rows, dtype=torch.float32)[None]
        with torch.inference_mode():
            expected = agent.model(x, torch.ones(x.shape[:2], dtype=torch.bool))[0]
            expected += torch.tensor(public_value_features(d, idx, rows)) @ w
        assert agent.act(d) == idx[int(expected.argmax())]
        assert torch.allclose(expected, torch.tensor([d.trace.scores[i] for i in idx]))
