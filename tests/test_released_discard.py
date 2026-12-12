from importlib.util import find_spec
import unittest

from maj.call_policy import MATCH_POLICIES
from maj.discard_features import eligible, inputs
from maj.environment import engine, observe


class ReleasedDiscardTest(unittest.TestCase):
    def test_scored_legal_choice(self):
        agent = MATCH_POLICIES["arena-scale-64"]()
        game = engine(73)
        d = observe(game.reset(seed=73)[0], trace=True)
        self.assertTrue(eligible(d))
        choice = agent.act(d)
        self.assertIn(choice, range(len(d.legal)))
        self.assertEqual(d.trace.metric, "Arena discard score")
        self.assertAlmostEqual(sum(d.trace.probabilities.values()), 1)
        self.assertEqual(d.trace.scores[choice], max(d.trace.scores.values()))

    @unittest.skipUnless(find_spec("torch"), "optional PyTorch reference")
    def test_cpu_scores_match_trained_architecture(self):
        import torch
        from maj.arena_cpu import weights
        from maj.arena_discard import ChoiceModel, public_value_features

        agent = MATCH_POLICIES["arena-scale-64"]()
        arrays = weights()
        model = ChoiceModel(arrays["project.weight"].shape[1], "transformer").eval()
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
        for seed in range(10):
            d = observe(engine(seed).reset(seed=seed)[0])
            if not eligible(d):
                continue
            indices, rows, _ = inputs(d, agent.base)
            x = torch.tensor(rows, dtype=torch.float32)[None]
            extra = torch.tensor(public_value_features(d, indices, rows))
            with torch.inference_mode():
                expected = model(x, torch.ones(x.shape[:2], dtype=torch.bool))[0]
                expected += extra @ torch.from_numpy(arrays["public_value_weights"])
            actual = torch.tensor(agent.logits(d, indices, rows))
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
