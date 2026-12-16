"""Check data generation, memory updates and gradient flow without training.

Run with python -m unittest -v from the project directory. Each test checks
a property that should hold even for a randomly initialized network. Accuracy
on the recall task is evaluated separately by train.py and compare.py.
"""
import unittest

import torch

from probe import distract
from recall import EVENTS, VALUES, batch, build


class RecallTests(unittest.TestCase):
    """Keep the task definition and the model's implementation consistent."""

    def setUp(self):
        """Reset weight and data randomness before each independent test."""
        torch.manual_seed(7)
        self.rng = torch.Generator().manual_seed(7)

    def test_labels_against_python_history(self):
        """Check the vectorized label calculation against a simple list.

        Test the minimum history length, the largest training length and
        one longer evaluation length. Reuse each original label after
        adding distractors to check that the insertion preserves the answer.
        """
        for length in (8, 24, 128):
            x, y = batch(128, length, self.rng)
            for samples in (x, distract(x, 64, self.rng)):
                for row, label in zip(samples.tolist(), y.tolist()):
                    # divmod returns the key index and the question kind.
                    # Decode every matching write in chronological order.
                    # Using a list here makes the check independent of the
                    # topk and gather operations in the data generator.
                    key, kind = divmod(row[-1] - EVENTS, 2)
                    history = [t % VALUES for t in row[:-1] if t // VALUES == key]
                    # kind=0 selects history[-1]. kind=1 selects history[-2].
                    self.assertEqual(label, history[-1 - kind])

    def test_streaming_matches_full_sequence(self):
        """Check that splitting a history preserves its final prediction.

        The recurrent networks expose update() and answer() separately.
        The Transformer comparison processes a complete history in one call
        and has no corresponding two-vector streaming interface.
        """
        x, _ = batch(16, 24, self.rng)
        for name in ("transfer", "parallel", "hard", "hardparallel", "tied"):
            net = build(name)
            state = None
            # Remove the query, then split 24 writes into 5, 5, 5, 5 and 4.
            # This exercises both the initial state and an uneven final chunk.
            for part in x[:, :-1].split(5, dim=1):
                state = net.update(part, state)
                # Each of 16 histories carries 2 * 64 scalar entries. This
                # assertion concerns the returned state, not peak memory use.
                self.assertEqual(sum(v.numel() for v in state), 16 * 128)
            # Compare all eight scores, since two incorrect states could
            # still produce the same winning digit. Allow small rounding
            # differences from matrix operations on differently sized chunks.
            torch.testing.assert_close(net.answer(state, x[:, -1]), net(x))

    def test_transfer_uses_pre_write_state(self):
        """Force a full write with known values to detect reversed updates."""
        net = build("hard")
        # Edit a fresh model only for this test. Zero weights remove any
        # dependence on the token embedding. The first 64 bias entries stay
        # at zero, making the proposal tanh(0)=0. Both gate blocks receive
        # a bias of 4, so hard sigmoid makes every write and save rate 1.
        with torch.no_grad():
            net.write.weight.zero_()
            net.write.bias.zero_()
            net.write.bias[64:] = 4
        old = torch.ones(1, 64)
        # Start with a=1 and b=-1. After a full write we expect a=0, b=1.
        # If a changed first, b would incorrectly copy the new zero instead.
        a, b = net.update(torch.tensor([[0]]), (old, -old))
        torch.testing.assert_close(a, torch.zeros_like(a))
        torch.testing.assert_close(b, old)

    def test_gradients(self):
        """Verify that all trainable tensors participate in backpropagation.

        A disconnected parameter would have grad=None and the check would
        fail. A NaN or infinity fails the finite-value check. Individual zero
        gradients are allowed, for example on unused embedding rows. This
        test cannot establish whether a model learns the task successfully.
        """
        x, y = batch(16, 12, self.rng)
        for name in ("transfer", "parallel", "hard", "hardparallel", "tied", "transformer"):
            net = build(name)
            loss = torch.nn.functional.cross_entropy(net(x), y)
            loss.backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
