from __future__ import annotations

import unittest

import numpy as np
import torch

from arc_stop import Core13RiskHead, core13_features, patience2_exit


class ReferenceContractTest(unittest.TestCase):
    def test_parameter_count(self) -> None:
        model = Core13RiskHead()
        self.assertEqual(sum(value.numel() for value in model.parameters()), 649)

    def test_suffix_causality(self) -> None:
        rng = np.random.default_rng(20260902)
        logits = rng.normal(size=(4, 16, 11)).cumsum(axis=1) / np.arange(1, 17)[None, :, None]
        changed = logits.copy()
        changed[:, 8:] += rng.normal(size=changed[:, 8:].shape) * 100.0
        before = core13_features(logits, max_steps=16)
        after = core13_features(changed, max_steps=16)
        np.testing.assert_array_equal(before[:, :8], after[:, :8])

    def test_patience_and_fallback(self) -> None:
        scores = np.array([[0.8, 0.2, 0.1, 0.9], [0.8, 0.2, 0.1, 0.9]])
        winners = np.array([[1, 1, 1, 2], [1, 1, 2, 2]])
        exits = patience2_exit(scores, winners, threshold=0.5, start_index=1)
        np.testing.assert_array_equal(exits, np.array([2, 3]))

    def test_forward_shape(self) -> None:
        output = Core13RiskHead()(torch.zeros(7, 13))
        self.assertEqual(tuple(output.shape), (7,))


if __name__ == "__main__":
    unittest.main()

