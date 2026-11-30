# Milestone 4: Progress Report (Team Kramer)

**Project:** Classifying Philippine Import Goods into HS Chapters from Their Descriptions  
**Repository:** https://github.com/jauntsmirk/cmsc170-project  
**Project page:** https://jauntsmirk.github.io/cmsc170-project/

---

## A. Progress Overview

- **All three methods implemented, tuned and compared** (Naive Bayes with Laplace smoothing, multi-class averaged Perceptron, cosine k-NN). Hyperparameters are tuned on the 2022 validation year for every seed, and the vocabulary is chosen by a validation-only sweep.
- **Lab 06 k-NN as a variant** (`knn_euclid`: Euclidean distance on binary word vectors, majority vote), as promised in the proposal. It is a variant of k-NN, not a fourth method.
- **Real chapter prior for every method**, with its strength chosen by the **combined rule**: the best average of natural-2022 accuracy and balanced-2022 macro-F1. It uses 2022 data only, so the test sets are never used to choose anything. The **guarded rule** is kept as a comparison (see C.3).
- **Faster, deterministic k-NN.** An inverted-index search reads only the training rows that share a word with the query. Equal similarities (common, because many descriptions are exact duplicates) now always go to the lower training row, so the fast and the old search return identical neighbours. One k-NN seed went from 56 to 120 minutes to about one minute.
- **Learning curve** for all three methods at 10%, 25%, 50% and 100% of the training rows, five seeds (`--train-frac`).
- **Chapter-01 exclusion** for all three methods, five seeds (`--exclude 01`).
- **Decision Tree dropped (scope).** It was listed as optional since Milestone 2 and was implemented on the `m4` branch, but we kept three methods, the spec's minimum, so each could be tuned, run over five seeds and explained in full.
- **Complete comparison tables and figures** (`results/seeds_summary.md`, `results/m3_comparison.md`, `results/figures/fig1` to `fig8`), **GitHub Pages project page** (`index.html`), **README** and **task log** (`docs/TASKLOG.md`).

---

## B. Final Results

Five seeds (170 to 174), mean ± sample standard deviation. Vocabulary 40,000 with bigrams (20,000 words for the Lab 06 k-NN, its best sweep setting).

| Method | Prior | Balanced acc | Balanced macro-F1 | Natural acc | Natural macro-F1 | Natural top-3 | Value on wrong rows (natural) | Predicted as ch. 01 (natural) |
|---|---|---|---|---|---|---|---|---|
| Naive Bayes | balanced | 0.6991 ± 0.0011 | 0.7007 ± 0.0013 | 0.5500 ± 0.0031 | 0.4834 ± 0.0010 | 0.7502 ± 0.0005 | 26.7% | 273 |
| Perceptron | balanced | 0.7227 ± 0.0016 | 0.7219 ± 0.0019 | 0.5480 ± 0.0030 | 0.4813 ± 0.0030 | 0.7323 ± 0.0025 | 26.8% | 225 |
| k-NN | balanced | 0.6482 ± 0.0042 | 0.6465 ± 0.0040 | 0.4675 ± 0.0139 | 0.4055 ± 0.0053 | 0.6657 ± 0.0212 | 36.0% | 404 |
| k-NN (Lab 06) | balanced | 0.5305 ± 0.0112 | 0.5397 ± 0.0106 | 0.2879 ± 0.0187 | 0.3036 ± 0.0070 | 0.3138 ± 0.0392 | 54.1% | 2,612 |
| Naive Bayes | real, combined rule | 0.6585 ± 0.0016 | 0.6818 ± 0.0014 | 0.6218 ± 0.0018 | 0.5841 ± 0.0023 | 0.8257 ± 0.0029 | 20.4% | 9 |
| Perceptron | real, combined rule | 0.6768 ± 0.0065 | 0.6990 ± 0.0042 | **0.6287 ± 0.0026** | **0.6001 ± 0.0046** | 0.8238 ± 0.0034 | 20.4% | 4 |
| k-NN | real, combined rule | 0.6224 ± 0.0217 | 0.6373 ± 0.0144 | 0.5549 ± 0.0127 | 0.4829 ± 0.0202 | 0.7324 ± 0.0182 | 25.3% | 140 |
| k-NN (Lab 06) | real, combined rule | 0.5288 ± 0.0151 | 0.5397 ± 0.0107 | 0.3108 ± 0.0332 | 0.3164 ± 0.0222 | 0.3267 ± 0.0681 | 51.7% | 2,141 |

For comparison, the Milestone 3 rule (strength chosen by natural-2022 accuracy only) gave the same natural accuracy but an unstable balanced score: Naive Bayes 0.6448 ± 0.0304 and Perceptron 0.6497 ± 0.0566 balanced accuracy. The guarded rule gives exactly the same results as the combined rule (C.3).

### Learning curve (balanced prior, five seeds)

| Method | Share of training rows | Balanced macro-F1 | Natural acc |
|---|---|---|---|
| Naive Bayes | 10% | 0.6449 | 0.4664 |
| | 25% | 0.6664 | 0.4947 |
| | 50% | 0.6814 | 0.5215 |
| | 100% | 0.7007 | 0.5500 |
| Perceptron | 10% | 0.6722 | 0.4748 |
| | 25% | 0.6890 | 0.4987 |
| | 50% | 0.7042 | 0.5229 |
| | 100% | 0.7219 | 0.5480 |
| k-NN | 10% | 0.6199 | 0.4134 |
| | 25% | 0.6278 | 0.4339 |
| | 50% | 0.6379 | 0.4483 |
| | 100% | 0.6465 | 0.4675 |

### Chapter-01 exclusion (balanced prior, five seeds)

Change from removing chapter 01 from every split, in percentage points, against the same five seeds with all chapters:

| Method | Balanced acc | Balanced macro-F1 | Natural acc | Natural macro-F1 |
|---|---|---|---|---|
| Naive Bayes | +0.5 | +0.4 | +0.4 | +0.1 |
| Perceptron | +0.4 | +0.4 | +0.6 | +0.4 |
| k-NN | +0.5 | +0.4 | +1.6 | +0.5 |

---

## C. Findings and Explanations

The explanations are our reading of the results, not tested causes.

1. **The ranking is stable.** The Perceptron is best on the balanced test. With the real prior it is also best on the natural test (0.629 accuracy, 0.600 macro-F1), with Naive Bayes within a point. k-NN is last and the least stable.
2. **The real prior is the largest gain.** Natural accuracy rises 7.2 points (Naive Bayes), 8.1 points (Perceptron) and 8.7 points (k-NN), and natural macro-F1 rises 10.1, 11.9 and 7.7 points. Rows wrongly predicted as chapter 01 fall from 273, 225 and 404 to 9, 4 and 140. Balanced macro-F1 falls 1.9, 2.3 and 0.9 points: rare chapters pay a little for the gain on real traffic.
3. **The combined rule reproduces the guarded rule without using test data.** For Naive Bayes and the Perceptron both rules chose the same strength on every seed (1 and 0.25), so the results are identical. The guard's tolerance (0.04) was set after seeing Milestone 3 test results; the combined rule uses only 2022 data. We therefore report the combined rule as the final method and the guard as a comparison. Both fix the Milestone 3 rule's unstable picks: the balanced-test standard deviation of accuracy falls from 0.030 to 0.002 (Naive Bayes) and from 0.057 to 0.007 (Perceptron).
4. **The Lab 06 k-NN is much worse than our k-NN** (0.288 against 0.468 natural accuracy). Every word counts the same, so generic words such as "parts" weigh as much as "transistor". A description with no known words is equally far from many rows, and those ties fall to the lowest chapter, which is our reading of why it predicts chapter 01 for 2,612 rows. This supports tf-idf weighting and the similarity-weighted vote.
5. **k-NN ties explained part of its instability.** With the tie rule fixed, its natural-accuracy spread over seeds fell from 0.023 to 0.014.
6. **More data would help.** Each doubling of the training rows adds about 1.5 to 2.2 points of balanced macro-F1 and 2.4 to 2.9 points of natural accuracy for Naive Bayes and the Perceptron, and the curves have not flattened at our cap of 1,500 rows per chapter. k-NN gains less (about 1 point of macro-F1 per doubling).
7. **Chapter-01 label noise is a small effect.** Removing it changes Naive Bayes and Perceptron scores by about half a point or less, and k-NN's natural accuracy by 1.6 points. Part of that is mechanical, because the test sets also lose those rows.
8. **The main errors are in the large chapters** 84, 85, 39, 73 and 90, where short part descriptions fit several chapters.

---

## D. Division of Tasks

| Member | Task | Can explain |
|---|---|---|
| Mark | Runner, seeds and feature sweep (Milestone 3); merge of the two Milestone 4 branches, k-NN tie rule and its tests, Linux run script, full Milestone 4 runs (done with Claude) | `experiment.py`, `run_seeds.py`, `summarize_seeds.py`, `top_k_rows` in `models.py`, `run_m4.sh` |
| Jose | Real chapter priors and number tokens; fast k-NN search, Lab 06 k-NN, combined prior rule (written with Claude) | `adjust_for_prior`, `prior_log_ratio` and `KNN` in `models.py`, `_tune_prior` in `experiment.py`, `text.py` |
| Joas | Figures, comparison table, tests | `plot_results.py`, `tests/` |
| Joas | Guarded prior, `--train-frac` and `--exclude` options (drafted with Claude) | `_tune_prior` in `experiment.py`, `run_seeds.py`, `tests/test_prior_guard.py` |
| Joas | README, project page, task log, reports (drafted with Claude) | `README.md`, `index.html`, `docs/TASKLOG.md` |

The full history by milestone is in `docs/TASKLOG.md`.

---

## E. Problems Encountered

- **Long k-NN runs.** One k-NN seed took 56 to 120 minutes with the dense search. The inverted-index search cut it to about one minute and made the five-seed k-NN, prior, learning-curve and chapter-01 runs possible.
- **k-NN ties.** Many descriptions are exact duplicates, so many training rows tie on similarity. The old search broke ties arbitrarily, so the fast and the old search disagreed on 11% of 3,000 validation rows even though the unit tests passed (they had no ties). Fixed with one tie rule and a test full of duplicates; the old k-NN rows are archived in `results/archive_knn_m3_dense_search.csv`.
- **Unstable prior strength** in Milestone 3 (Perceptron seed 172 and Naive Bayes seed 173), fixed by the combined rule (and by the guard, whose tolerance is partly informed by test results).
- **Diverging branches.** Two members changed the prior rule in parallel on separate branches; they were merged into `m4-merged`, which keeps all three rules.
- **Label noise** in the source labels (for example chapter 01) limits scores in some chapters.
- **Test-set noise.** Gaps under about 1 point are treated as ties.

---

## F. Plan for Presentation Day

- Write the slides: problem, dataset, methods, results, conclusion. Add the slide link to the project page.
- Divide the parts so every member presents, and rehearse to about 15 minutes.
- Prepare for Q&A: every member should be able to explain every file, especially the three models, the metrics, the sampling, and the prior rules.
- Final check of the repository: README instructions, tests passing, and no changes after the deadline.
- Submit the peer evaluation forms.
- If time allows: the `--numbers 1` seed runs.
