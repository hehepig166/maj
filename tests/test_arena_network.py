import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "optional arena training dependency")
class NetworkTests(unittest.TestCase):
    def test_padding_and_candidate_order(self):
        import torch
        from maj.arena_discard import ChoiceModel

        torch.manual_seed(73)
        x = torch.randn(1, 4, 39)
        mask = torch.tensor([[True, True, True, False]])
        for arch in ("linear", "mlp1", "mlp3", "transformer"):
            model = ChoiceModel(39, arch).eval()
            with torch.no_grad():
                padded = model(x, mask)
                reordered = model(x[:, [2, 0, 1]], mask[:, :3])
            torch.testing.assert_close(
                padded[:, [2, 0, 1]], reordered, atol=1e-5, rtol=1e-5
            )
            self.assertEqual(padded.softmax(-1)[0, 3].item(), 0.0)
