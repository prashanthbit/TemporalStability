import unittest

import numpy as np

from lsaudit import MajorityBaseline, PersistenceBaseline, degeneracy_report, scores


class TestBaselines(unittest.TestCase):
    def test_majority(self):
        m = MajorityBaseline().fit([0, 0, 0, 1, 2])
        self.assertEqual(m.majority_, 0)
        self.assertTrue((m.predict(4) == 0).all())

    def test_majority_needs_labels(self):
        with self.assertRaises(ValueError):
            MajorityBaseline().fit(np.array([np.nan, np.nan]))

    def test_persistence_copies_and_falls_back(self):
        p = PersistenceBaseline().fit([0, 0, 1])
        out = p.predict([1.0, np.nan, 2.0])
        self.assertEqual(list(out), [1, 0, 2])
        self.assertAlmostEqual(p.fallback_share_, 1 / 3)


class TestDegeneracy(unittest.TestCase):
    def test_flags_a_degenerate_label(self):
        # 99% of the rows in one class: the visual_verbal pathology
        y_tr = np.array([0] * 990 + [1] * 5 + [2] * 5)
        y_te = np.array([0] * 990 + [1] * 5 + [2] * 5)
        r = degeneracy_report(y_tr, y_te)
        self.assertTrue(r["is_degenerate"])
        self.assertGreater(r["majority_baseline"]["accuracy"], 0.98)
        self.assertLess(r["majority_baseline"]["macro_f1"], 0.35)
        self.assertEqual(r["unsupported_classes"], [1, 2])

    def test_passes_a_balanced_label(self):
        rng = np.random.default_rng(0)
        y_tr = rng.integers(0, 3, 900)
        y_te = rng.integers(0, 3, 900)
        r = degeneracy_report(y_tr, y_te)
        self.assertFalse(r["is_degenerate"])
        self.assertEqual(r["flags"], [])

    def test_persistence_ceiling_is_flagged(self):
        rng = np.random.default_rng(1)
        y_tr = rng.integers(0, 3, 500)
        y_te = rng.integers(0, 3, 500)
        prev = y_te.astype(float).copy()          # a perfectly persistent label
        r = degeneracy_report(y_tr, y_te, previous_label_test=prev)
        self.assertTrue(r["is_degenerate"])
        self.assertAlmostEqual(r["persistence_baseline"]["accuracy"], 1.0)

    def test_metrics_shape_guard(self):
        with self.assertRaises(ValueError):
            scores([0, 1], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
