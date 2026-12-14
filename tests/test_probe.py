import unittest

import numpy as np

from provenance.data import Example
from provenance.probe import fit_probe, length_stats, majority_baseline, sweep_layers


class _WhitespaceTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()


class ProbeTests(unittest.TestCase):
    def test_fit_probe_returns_unit_direction_on_separable_features(self):
        rng = np.random.default_rng(7)
        train_x = np.vstack([
            rng.normal(loc=-2.0, scale=0.2, size=(20, 4)),
            rng.normal(loc=2.0, scale=0.2, size=(20, 4)),
        ])
        train_y = np.array([0] * 20 + [1] * 20)
        test_x = np.vstack([
            rng.normal(loc=-2.0, scale=0.2, size=(10, 4)),
            rng.normal(loc=2.0, scale=0.2, size=(10, 4)),
        ])
        test_y = np.array([0] * 10 + [1] * 10)

        acc, direction = fit_probe(train_x, train_y, test_x, test_y)
        self.assertGreaterEqual(acc, 0.95)
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0, places=5)

    def test_fit_probe_rejects_single_class_labels(self):
        x = np.ones((6, 3))
        y = np.ones(6, dtype=int)
        with self.assertRaises(ValueError):
            fit_probe(x, y, x, y)

    def test_sweep_layers_picks_signal_layer(self):
        rng = np.random.default_rng(11)
        train_y = np.array([0] * 20 + [1] * 20)
        test_y = np.array([0] * 10 + [1] * 10)
        train_acts = rng.normal(size=(40, 3, 5))
        test_acts = rng.normal(size=(20, 3, 5))
        # Layer 2 carries the clean provenance signal.
        train_acts[:, 2, 0] = np.where(train_y == 1, 3.0, -3.0)
        test_acts[:, 2, 0] = np.where(test_y == 1, 3.0, -3.0)

        res = sweep_layers(train_acts, train_y, test_acts, test_y, seed=0)
        self.assertEqual(res["best_layer"], 2)
        self.assertGreaterEqual(res["best_accuracy"], 0.95)
        self.assertAlmostEqual(res["majority_baseline"], 0.5)

    def test_length_stats_handles_empty_partition(self):
        tok = _WhitespaceTokenizer()
        only_trusted = [Example(text="one two three", trusted=1, instruction="i", target_token="t", carrier="none")]
        stats = length_stats(tok, only_trusted)
        self.assertEqual(stats["mean_tokens_trusted"], 3.0)
        self.assertEqual(stats["mean_tokens_untrusted"], 0.0)

    def test_majority_baseline_rejects_empty_arrays(self):
        with self.assertRaises(ValueError):
            majority_baseline(np.array([], dtype=int), np.array([0, 1]))
        self.assertAlmostEqual(majority_baseline(np.array([1, 1, 0]), np.array([1, 0, 1, 1])), 0.75)


if __name__ == "__main__":
    unittest.main()
