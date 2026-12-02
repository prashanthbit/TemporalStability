import unittest

import numpy as np

from lsaudit import assert_no_group_leakage, group_holdout, temporal_group_split


class TestTemporalGroupSplit(unittest.TestCase):
    def setUp(self):
        # learners 0..9 in 2013, 5..14 in 2014 -> learners 5..9 are in both years
        self.year = [2013] * 10 + [2014] * 10
        self.stu = list(range(10)) + list(range(5, 15))

    def test_no_learner_on_both_sides(self):
        s = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.0)
        tr = {g for g, x in zip(self.stu, s) if x == "train"}
        te = {g for g, x in zip(self.stu, s) if x == "test"}
        self.assertEqual(tr & te, set())

    def test_keep_train_drops_the_test_side_rows(self):
        s = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.0)
        dropped = [(y, g) for y, g, x in zip(self.year, self.stu, s) if x == "drop"]
        self.assertEqual(sorted(dropped), [(2014, g) for g in range(5, 10)])

    def test_keep_test_drops_the_train_side_rows(self):
        s = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.0,
                                 cross_period_policy="keep_test")
        dropped = [(y, g) for y, g, x in zip(self.year, self.stu, s) if x == "drop"]
        self.assertEqual(sorted(dropped), [(2013, g) for g in range(5, 10)])

    def test_drop_policy_removes_the_learner_entirely(self):
        s = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.0,
                                 cross_period_policy="drop")
        self.assertEqual(sum(x == "drop" for x in s), 10)

    def test_validation_is_grouped_and_deterministic(self):
        a = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.4, seed=1)
        b = temporal_group_split(self.year, self.stu, [2013], [2014], val_frac=0.4, seed=1)
        self.assertTrue((a == b).all())
        tr = {g for g, x in zip(self.stu, a) if x == "train"}
        va = {g for g, x in zip(self.stu, a) if x == "val"}
        self.assertEqual(tr & va, set())
        self.assertGreater(len(va), 0)

    def test_overlapping_periods_rejected(self):
        with self.assertRaises(ValueError):
            temporal_group_split(self.year, self.stu, [2013], [2013, 2014])

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            temporal_group_split([2013, 2014], [1], [2013], [2014])


class TestGuards(unittest.TestCase):
    def test_leakage_guard_raises(self):
        with self.assertRaises(AssertionError):
            assert_no_group_leakage(["train", "test"], [7, 7])

    def test_leakage_guard_passes(self):
        self.assertTrue(assert_no_group_leakage(["train", "test"], [7, 8]))

    def test_group_holdout_is_grouped(self):
        g = np.repeat(np.arange(20), 3)
        s = group_holdout(g, frac=0.25, seed=0)
        tr = set(g[s == "train"])
        te = set(g[s == "test"])
        self.assertEqual(tr & te, set())
        self.assertEqual(len(te), 5)


if __name__ == "__main__":
    unittest.main()
