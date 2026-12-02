import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression

from lsaudit import label_family_probe, linear_probe_r2, strict_family_ablation


class TestProbe(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 600
        self.family = rng.normal(size=(n, 2))
        self.noise = rng.normal(size=(n, 3))
        self.total = self.family.sum(1) + 0.01 * self.noise.sum(1)   # mixed aggregate
        self.y = self.family[:, 0] - self.family[:, 1]               # label FROM family
        self.X = np.column_stack([self.family, self.noise, self.total])
        self.names = ["fam_a", "fam_b", "z1", "z2", "z3", "total"]
        self.tr = np.zeros(n, bool); self.tr[:400] = True
        self.te = ~self.tr

    def test_probe_recovers_a_deterministic_label(self):
        r = linear_probe_r2(self.X[:, :2], self.y, self.tr, self.te)
        self.assertGreater(r["r2"], 0.99)

    def test_disjoint_block_carries_nothing(self):
        r = label_family_probe(self.X, self.names, self.y, self.tr, self.te,
                               label_family=["fam_a", "fam_b"],
                               mixed_aggregates=["total"])
        self.assertGreater(r["label_family"]["r2"], 0.99)
        self.assertLess(abs(r["disjoint"]["r2"]), 0.05)
        self.assertEqual(r["disjoint"]["n_features"], 3)
        self.assertEqual(r["disjoint_plus_mixed"]["n_features"], 4)

    def test_constant_columns_are_dropped(self):
        X = np.column_stack([self.X, np.ones(len(self.X))])
        r = linear_probe_r2(X, self.y, self.tr, self.te)
        self.assertEqual(r["n_features"], self.X.shape[1])


class TestStrictAblation(unittest.TestCase):
    def test_score_drops_when_the_family_is_removed(self):
        rng = np.random.default_rng(1)
        n = 800
        fam = rng.normal(size=(n, 2))
        z = rng.normal(size=(n, 2))
        y = (fam[:, 0] > fam[:, 1]).astype(int)
        X = np.column_stack([fam, z, fam.sum(1)])
        names = ["fam_a", "fam_b", "z1", "z2", "total"]
        tr = np.zeros(n, bool); tr[:500] = True
        te = ~tr

        def fp(Xtr, ytr, Xte):
            return LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict(Xte)

        out = strict_family_ablation(fp, X, names, y, tr, te,
                                     label_family=["fam_a", "fam_b"],
                                     mixed_aggregates=["total"])
        self.assertGreater(out["full"]["score"], 0.9)
        self.assertLess(out["family_strict"]["score"], 0.7)
        self.assertGreater(out["leak_estimate_full_minus_strict"], 0.2)
        self.assertEqual(out["family_strict"]["n_features"], 2)
        self.assertEqual(out["family"]["dropped"], ["fam_a", "fam_b"])

    def test_removing_every_column_is_an_error(self):
        X = np.zeros((10, 1))
        with self.assertRaises(ValueError):
            strict_family_ablation(lambda a, b, c: np.zeros(len(c)), X, ["a"],
                                   np.zeros(10), np.ones(10, bool), np.ones(10, bool),
                                   label_family=["a"])


if __name__ == "__main__":
    unittest.main()


class TestProbeRobustness(unittest.TestCase):
    def test_auto_ridge_survives_extreme_test_side_values(self):
        rng = np.random.default_rng(3)
        n = 500
        X = rng.normal(size=(n, 20))
        y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=n)
        tr = np.zeros(n, bool); tr[:300] = True
        te = ~tr
        X[te, 5:] *= 500.0                      # rare behaviour, huge z on the test side
        r = linear_probe_r2(X, y, tr, te)
        self.assertGreater(r["r2"], 0.5)
        self.assertIn("alpha", r)

    def test_fixed_ridge_is_honoured(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(200, 5))
        y = X[:, 0]
        tr = np.zeros(200, bool); tr[:120] = True
        r = linear_probe_r2(X, y, tr, ~tr, ridge=1.0)
        self.assertEqual(r["alpha"], 1.0)
        self.assertGreater(r["r2"], 0.95)
