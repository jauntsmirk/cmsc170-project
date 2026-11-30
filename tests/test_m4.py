"""
Tests for the Milestone 4 additions: inverted-index k-NN (and its tie rule), the Lab 06
k-NN variant, and the "combined" prior-strength rule. Tiny fake data only.
"""
import csv
import importlib.util
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from hsclf import experiment
from hsclf.models import KNN, top_k_rows
from hsclf.text import CSR, Vectorizer


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_csr(n, V, seed, binary=False):
    r = np.random.RandomState(seed)
    ind = [np.unique(r.choice(V, r.randint(1, 8), replace=False)) for _ in range(n)]
    ip = np.concatenate([[0], np.cumsum([len(w) for w in ind])])
    ii = np.concatenate(ind)
    data = np.ones(len(ii), np.float32) if binary else r.rand(len(ii)).astype(np.float32)
    return CSR(ip, ii, data, (n, V))


class TestFastKNN(unittest.TestCase):
    def test_index_matches_dense(self):
        Xt = random_csr(800, 300, 1).l2_normalize()
        Xq = random_csr(120, 300, 2).l2_normalize()
        y = np.random.RandomState(3).randint(0, 7, 800)
        a = KNN(7, k=15).fit(Xt, y)
        b = KNN(7, k=15, search="dense").fit(Xt, y)
        sa, la = a.neighbours(Xq, 30)
        sb, lb = b.neighbours(Xq, 30)
        np.testing.assert_allclose(sa, sb, atol=1e-5)  # same similarities, best first
        for k in (1, 5, 15):
            # where the k-th and (k+1)-th similarity are equal, either row is a correct
            # neighbour, so compare votes only for queries without such a tie
            clear = np.abs(sa[:, k - 1] - sa[:, k]) > 1e-5
            self.assertGreater(clear.sum(), 20)
            np.testing.assert_allclose(a.scores_from_neighbours(sa, la, k)[clear],
                                       b.scores_from_neighbours(sb, lb, k)[clear], atol=1e-4)

    def test_ties_give_the_same_rows_in_both_searches(self):
        # many exact duplicates, as in the customs data: equal similarities must be broken the
        # same way (lower training row first) by the index search and the dense reference
        base = random_csr(40, 60, 4).l2_normalize()
        rows = [i % 40 for i in range(400)]  # every row repeated 10 times
        Xt = base.take_rows(np.array(rows))
        Xq = random_csr(60, 60, 5).l2_normalize()
        y = np.random.RandomState(6).randint(0, 5, 400)
        a = KNN(5, k=15).fit(Xt, y)
        b = KNN(5, k=15, search="dense").fit(Xt, y)
        sa, la = a.neighbours(Xq, 15)
        sb, lb = b.neighbours(Xq, 15)
        np.testing.assert_allclose(sa, sb, atol=1e-9)
        np.testing.assert_array_equal(la, lb)  # same rows, so the same labels, ties included

    def test_tie_rule_prefers_lower_row(self):
        sims = np.array([0.5, 0.9, 0.5, 0.9, 0.1, 0.5])
        np.testing.assert_array_equal(top_k_rows(sims, 3), [1, 3, 0])
        np.testing.assert_array_equal(top_k_rows(sims, 4), [1, 3, 0, 2])

    def test_query_with_no_known_words(self):
        Xt = random_csr(50, 20, 1).l2_normalize()
        empty = CSR([0, 0], [], [], (1, 20))
        m = KNN(3, k=5).fit(Xt, np.zeros(50, int))
        s, _ = m.neighbours(empty, 5)
        self.assertTrue(np.all(s == 0))

    def test_k_larger_than_training_set(self):
        Xt = random_csr(4, 10, 1).l2_normalize()
        m = KNN(2, k=10).fit(Xt, np.array([0, 0, 1, 1]))
        s, l = m.neighbours(Xt, 10)
        self.assertTrue(np.all(np.isinf(s[:, 4:])))
        self.assertEqual(m.scores_from_neighbours(s, l, 10).shape, (4, 2))


class TestEuclideanKNN(unittest.TestCase):
    def test_matches_brute_force_distance(self):
        Xt = random_csr(300, 40, 4, binary=True)
        Xq = random_csr(30, 40, 5, binary=True)
        m = KNN(5, k=5, metric="euclid", weighted=False).fit(Xt, np.zeros(300, int))
        s, _ = m.neighbours(Xq, 5)
        Q, T = Xq.dense(0, 30).astype(float), Xt.dense(0, 300).astype(float)
        D = ((Q[:, None, :] - T[None, :, :]) ** 2).sum(2)
        # score = 2 q.t - |t| = |q| - distance^2, so distance^2 = |q| - score
        np.testing.assert_allclose(np.sort(D, 1)[:, :5], Q.sum(1)[:, None] - s)

    def test_majority_vote(self):
        m = KNN(2, k=3, metric="euclid")
        self.assertFalse(m.weighted)
        out = m.scores_from_neighbours(np.array([[5.0, 1.0, 0.5]]), np.array([[0, 1, 1]]))
        np.testing.assert_allclose(out, [[1, 2]])  # one vote each, chapter 1 wins 2 to 1


def fake_rows(year, chapter, n, desc):
    return [{"year": str(year), "hs_chapter": chapter, "source_row": f"{year}-{chapter}-{i}-{desc}",
             "goods_description": desc, "dutiable_value_php": "1"} for i in range(n)]


class TestRunOneM4(unittest.TestCase):
    def setUp(self):
        pool = []
        for y in (2015, 2016, 2022, 2024):
            pool += fake_rows(y, "84", 40, "pump motor") + fake_rows(y, "84", 20, "motor")
            pool += fake_rows(y, "85", 20, "cable motor") + fake_rows(y, "85", 40, "motor")
            pool += fake_rows(y, "01", 30, "live goat")
        nat = fake_rows(2022, "84", 80, "motor") + fake_rows(2022, "85", 10, "motor") + fake_rows(2022, "01", 10, "live goat")
        counts = {"84": 9000, "85": 1000, "01": 1000}
        experiment._DATA.clear()
        experiment._DATA.update({
            "pool": [r for r in pool if int(r["year"]) != 2024],
            "test_bal": [r for r in pool if int(r["year"]) == 2024],
            "test_nat": fake_rows(2024, "84", 90, "motor") + fake_rows(2024, "85", 10, "motor"),
            "nat": nat,
            "log": {"years": {str(y): {"chapter_counts": counts} for y in range(2012, 2023)}},
        })

    def tearDown(self):
        experiment._DATA.clear()

    def test_new_methods_run(self):
        for m in ("knn_euclid",):
            rows = experiment.run_one(m, 170, max_features=50)
            self.assertEqual({r["test_set"] for r in rows}, {"test_bal", "test_nat"})
            self.assertIn(rows[0]["best_param"], experiment.GRIDS[m])
            self.assertGreater(rows[0]["accuracy"], 0.5, m)  # "pump", "cable", "goat" are learnable

    def test_both_prior_rules(self):
        for rule in ("natural_acc", "combined"):
            rows = experiment.run_one("naive_bayes", 170, max_features=50, prior="real", prior_rule=rule)
            self.assertTrue(all(r["prior_rule"] == rule for r in rows))
            self.assertIn(rows[0]["prior_strength"], experiment.PRIOR_GRID)
        bal = experiment.run_one("naive_bayes", 170, max_features=50)
        self.assertEqual(bal[0]["prior_rule"], "")

    def test_combined_rule_is_never_worse_on_its_own_score(self):
        # the combined rule maximises (natural acc + balanced macro-F1) / 2, so its pick must score
        # at least as well as the natural_acc pick on that same validation score
        Xn = random_csr(200, 30, 10)
        Xv = random_csr(200, 30, 11)
        yn, yv = np.random.RandomState(12).randint(0, 3, 200), np.random.RandomState(13).randint(0, 3, 200)
        from hsclf.models import MultinomialNB
        m = MultinomialNB(3, 1.0).fit(random_csr(300, 30, 14), np.random.RandomState(15).randint(0, 3, 300))
        lr = np.log(np.array([0.7, 0.2, 0.1]) / (1 / 3))
        _, comb = experiment._tune_prior("naive_bayes", m, Xn, yn, Xv, yv, 3, lr, 170, "combined")
        best_c, _ = experiment._tune_prior("naive_bayes", m, Xn, yn, Xv, yv, 3, lr, 170, "combined")
        best_n, _ = experiment._tune_prior("naive_bayes", m, Xn, yn, Xv, yv, 3, lr, 170, "natural_acc")
        self.assertGreaterEqual(comb[best_c][2], comb[best_n][2])


class TestCsvRule(unittest.TestCase):
    def test_old_real_rows_get_m3_rule(self):
        rs = load_script("run_seeds")
        old = ["phase", "method", "seed", "max_features", "bigrams", "numbers", "prior", "exclude_chapters",
               "train_frac", "best_param", "prior_strength", "test_set", "accuracy", "macro_f1", "weighted_f1",
               "top3", "value_err", "ch01_predicted", "seconds"]
        row = dict.fromkeys(old, "")
        row.update(phase="seeds", method="perceptron", seed="172", max_features="40000", bigrams="1",
                   numbers="0", prior="real", train_frac="1.0", test_set="test_nat", accuracy="0.6")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "seeds.csv")
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=old)
                w.writeheader()
                w.writerow(row)
            rs.append_rows(path, [dict(row, seed="173", prior_rule="combined")])
            rows = rs.read_rows(path)
            self.assertEqual([r["prior_rule"] for r in rows], ["natural_acc", "combined"])
            # an old natural_acc run and a new combined run with the same seed are different runs
            self.assertNotEqual(rs.run_key(rows[0]), rs.run_key(dict(rows[0], prior_rule="combined")))


if __name__ == "__main__":
    unittest.main()
