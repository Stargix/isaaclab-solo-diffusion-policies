import unittest
from .strict_arrival import crossing


class StrictArrivalTest(unittest.TestCase):
    def test_forward_boundary(self):
        self.assertAlmostEqual(crossing([[.9, 0], [1.1, 0]], [[0, 0], [1, 0]], .02), .03)

    def test_outside_then_reentry_is_not_crossing(self):
        self.assertIsNone(crossing([[.9, .2], [1.1, .2], [1.2, 0]], [[0, 0], [1, 0]], .02))

    def test_sample_on_plane_and_no_motion(self):
        self.assertAlmostEqual(crossing([[.9, 0], [1., 0], [1., 0]], [[0, 0], [1, 0]], .02), .04)

    def test_invalid_terminal_tangent(self):
        with self.assertRaises(ValueError):
            crossing([], [[1, 0], [1, 0]], .02)
