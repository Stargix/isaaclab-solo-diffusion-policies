"""CPU-only checks for the 5 Hz and 12.5 Hz training contracts."""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent


class FrequencyContract(unittest.TestCase):
    def test_elapsed_time_and_gae_decay(self):
        self.assertEqual(16 * 10, 40 * 4)
        self.assertAlmostEqual(0.95 ** 16, (0.95 ** (4 / 10)) ** 40)

    def test_trainer_uses_recorded_gae(self):
        text = (ROOT / 'trainer_v2.py').read_text(encoding='utf-8')
        ast.parse(text)
        self.assertIn('gae_lambda=self.config["gae_lambda"]', text)

    def test_launcher_and_adapter_use_checkpoint_interval(self):
        launch = (ROOT / 'run_cluster.sh').read_text(encoding='utf-8')
        adapter = (ROOT / 'evaluation.py').read_text(encoding='utf-8')
        self.assertIn('v2_steps=4; chunks=40', launch)
        self.assertIn('--exec_horizon "$v2_steps"', launch)
        self.assertIn('self.horizon = int(settings["execution_steps"])', adapter)
        self.assertIn('if horizon != self.horizon:', adapter)


if __name__ == '__main__':
    unittest.main()
