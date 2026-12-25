import unittest

import numpy as np
import torch

from .obs_utils import delayed_io_windows
from .symmetry import apply_symmetry


def _legacy_delayed_io_windows(proprio, actions, step, history, *, pad_start=False):
    if not pad_start:
        proprio_hist = proprio[step - history : step].astype(np.float32)
    else:
        proprio_hist = np.empty((history, proprio.shape[-1]), dtype=np.float32)
        for k in range(history):
            proprio_hist[k] = proprio[max(0, step - history + k)]
    action_hist = np.zeros((history, 12), dtype=np.float32)
    for k in range(history):
        action_idx = step - history + k - 1
        if action_idx >= 0:
            action_hist[k] = actions[action_idx]
    return proprio_hist, action_hist


class DelayedWindowParityTest(unittest.TestCase):
    def test_vectorized_windows_match_legacy_loops(self):
        rng = np.random.default_rng(0)
        proprio = rng.normal(size=(40, 30)).astype(np.float32)
        actions = rng.normal(size=(40, 12)).astype(np.float32)
        for step in (0, 1, 7, 8, 9, 20, 39):
            for pad_start in (False, True):
                if not pad_start and step < 8:
                    continue
                got = delayed_io_windows(proprio, actions, step, 8, pad_start=pad_start)
                expected = _legacy_delayed_io_windows(
                    proprio, actions, step, 8, pad_start=pad_start
                )
                np.testing.assert_array_equal(got[0], expected[0])
                np.testing.assert_array_equal(got[1], expected[1])


class BatchedSymmetryParityTest(unittest.TestCase):
    def test_grouped_symmetry_matches_per_sample(self):
        torch.manual_seed(0)
        proprio = torch.randn(32, 8, 30)
        action_hist = torch.randn(32, 8, 12)
        goals = torch.randn(32, 8, 16)
        actions = torch.randn(32, 16, 12)
        for index in range(4):
            batched = apply_symmetry(
                proprio, action_hist, goals, actions, index=index, mode="quadruped"
            )
            for row in range(32):
                sample = apply_symmetry(
                    proprio[row],
                    action_hist[row],
                    goals[row],
                    actions[row],
                    index=index,
                    mode="quadruped",
                )
                for left, right in zip(batched, sample):
                    torch.testing.assert_close(left[row], right, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
