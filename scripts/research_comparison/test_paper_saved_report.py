import unittest
from .paper_saved_report import mean_sd, normalized_args


class SavedReportTests(unittest.TestCase):
    def test_normalizes_paths_but_not_settings(self):
        a = {"args": ["evaluate", "--checkpoint", "a", "--exec_horizon", "4", "--output_dir", "x"]}
        b = {"args": ["evaluate", "--checkpoint", "b", "--exec_horizon", "4", "--output_dir", "y"]}
        self.assertEqual(normalized_args(a), normalized_args(b))
        b["args"][4] = "10"
        self.assertNotEqual(normalized_args(a), normalized_args(b))

    def test_between_actor_sd(self):
        self.assertEqual(mean_sd([1, 2, 3]), {"mean": 2, "sd": 1})
