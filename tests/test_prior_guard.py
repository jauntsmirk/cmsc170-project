"""
Tests for prior_rule="guarded" (experiment._tune_prior), Ivan's comparison rule.
Hand-made score arrays, so no data and no real models are needed.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hsclf import experiment


class Scores:
    """Stand-in model: the 'features' already are the scores."""
    def scores(self, X):
        return X


class TestPriorGuard(unittest.TestCase):
    def setUp(self):
        # chapter 0 is nine times more common in real traffic, so the prior adds log(9) to it
        self.lr = np.array([np.log(9.0), 0.0])
        # natural 2022 sample: 90 rows of chapter 0 that need more and more prior to be fixed, 10 sure chapter-1 rows
        rows = [[0.0, m] for m in [0.5] * 30 + [1.5] * 30 + [3.5] * 30] + [[0.0, 10.0]] * 10
        self.Xn, self.yn = np.array(rows), np.array([0] * 90 + [1] * 10)
        # balanced validation: chapter-1 rows (margin 2.0) are lost once strength reaches 1
        self.Xv = np.array([[3.0, 0.0]] * 50 + [[0.0, 2.0]] * 50)
        self.yv = np.array([0] * 50 + [1] * 50)

    def test_without_guard_the_strongest_prior_wins(self):
        best, table = experiment._tune_prior("naive_bayes", Scores(), self.Xn, self.yn, self.Xv, self.yv,
                                             2, self.lr, 170, "natural_acc")
        self.assertEqual(best, 2)  # accuracy 1.0 at strength 2 and 4, tie keeps the weaker
        self.assertAlmostEqual(table[2][0], 1.0)

    def test_guard_blocks_strengths_that_wreck_balanced_validation(self):
        best, _ = experiment._tune_prior("naive_bayes", Scores(), self.Xn, self.yn, self.Xv, self.yv,
                                         2, self.lr, 170, "guarded")
        self.assertEqual(best, 0.25)  # 1, 2 and 4 are blocked; 0.25 and 0.5 tie on accuracy

    def test_guard_never_blocks_strength_zero(self):
        # every non-zero strength already loses the chapter-1 validation rows, so only 0 is left
        Xv = np.array([[3.0, 0.0]] * 50 + [[0.0, 0.3]] * 50)
        best, _ = experiment._tune_prior("naive_bayes", Scores(), self.Xn, self.yn, Xv,
                                         np.array([0] * 50 + [1] * 50), 2, self.lr, 170, "guarded")
        self.assertEqual(best, 0)

    def test_guarded_is_a_prior_rule(self):
        self.assertIn("guarded", experiment.PRIOR_RULES)


if __name__ == "__main__":
    unittest.main()
