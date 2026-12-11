import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "optional RL dependencies")
class PairedDiscardTests(unittest.TestCase):
    def test_paired_advantage_moves_probability_towards_better_alternative(self):
        import torch
        from maj.arena_discard import ChoiceModel
        from scripts.train_paired_discards import objective

        parent = ChoiceModel(1, "linear")
        with torch.no_grad():
            parent.score.weight.zero_()
            parent.score.bias.zero_()
        policy = ChoiceModel(1, "linear")
        policy.load_state_dict(parent.state_dict())
        x = torch.tensor([[[0.0], [1.0], [9.0]]])
        mask = torch.tensor([[True, True, False]])
        pair = torch.tensor([[0, 1]])
        value, gain, kl = objective(
            policy, parent, (x, mask, pair, torch.tensor([1.0]))
        )
        self.assertEqual((gain.item(), kl.item()), (0.0, 0.0))
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        (-value).backward()
        optimizer.step()
        self.assertGreater(policy(x, mask)[0, 1].item(), policy(x, mask)[0, 0].item())
        self.assertEqual(policy(x, mask).softmax(1)[0, 2].item(), 0.0)
        self.assertIsNone(parent.score.weight.grad)

    def test_weak_opening_and_balanced_rotations(self):
        from scripts.train_paired_discards import weak_opening, seats

        self.assertTrue(
            weak_opening(tuple("1m 4m 7m 1p 4p 7p 1s 4s 7s E S W N".split()))
        )
        self.assertFalse(
            weak_opening(tuple("1m 2m 3m 4m 5mr 6m 7m 8m 9m E E S S".split()))
        )
        for block in range(12):
            self.assertEqual(sorted(seats(block) + seats(block, True)), [0, 1, 2, 3])
