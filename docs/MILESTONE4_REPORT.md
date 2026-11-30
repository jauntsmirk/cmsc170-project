# Milestone 4: Progress Report (Team Kramer)

**Project:** Classifying Philippine Import Goods into HS Chapters from Their Descriptions  
**Repository:** https://github.com/jauntsmirk/cmsc170-project  
**Project page:** https://jauntsmirk.github.io/cmsc170-project/

---

## A. Progress Overview

- **All three methods implemented, tuned and compared** (Naive Bayes with Laplace smoothing, multi-class averaged Perceptron, cosine k-NN). Hyperparameters are tuned on the 2022 validation year for every seed, and the vocabulary is chosen by a validation-only sweep.
- **Guarded real-chapter prior** (`--prior real_guarded`). A prior strength is allowed only if it costs at most 0.04 macro-F1 on the balanced validation set. It fixed the two unstable picks from Milestone 3 (`hsclf/experiment.py`, `tests/test_prior_guard.py`).
- **Learning curve** for Naive Bayes and the Perceptron at 10%, 25%, 50% and 100% of the training rows (`--train-frac`).
- **Chapter-01 exclusion** for all three methods, removing chapter 01 from every split (`--exclude 01`).
- **Complete comparison tables and figures** (`results/seeds_summary.md`, `results/m3_comparison.md`, `results/figures/fig1` to `fig8`).
- **GitHub Pages project page** with the ten required sections (`index.html`), a full **README** with reproduce instructions, and the **task log** (`TASKLOG.md`).

---

## B. Final Results

Five seeds (170 to 174), vocabulary 40,000 with bigrams, mean ± sample standard deviation.

| Method | Prior | Balanced acc | Balanced macro-F1 | Natural acc | Natural macro-F1 | Natural top-3 | Value on wrong rows (natural) |
|---|---|---|---|---|---|---|---|
| Naive Bayes | balanced | 0.6991 ± 0.0011 | 0.7007 ± 0.0013 | 0.5500 ± 0.0031 | 0.4834 ± 0.0010 | 0.7502 ± 0.0005 | 26.7% |
| Perceptron | balanced | 0.7227 ± 0.0016 | 0.7219 ± 0.0019 | 0.5480 ± 0.0030 | 0.4813 ± 0.0030 | 0.7323 ± 0.0025 | 26.8% |
| k-NN | balanced | 0.6514 ± 0.0094 | 0.6502 ± 0.0091 | 0.4504 ± 0.0231 | 0.3999 ± 0.0134 | 0.6327 ± 0.0443 | 39.2% |
| Naive Bayes | real | 0.6448 ± 0.0304 | 0.6729 ± 0.0195 | 0.6210 ± 0.0018 | 0.5876 ± 0.0098 | 0.8266 ± 0.0026 | 20.2% |
| Perceptron | real | 0.6497 ± 0.0566 | 0.6792 ± 0.0415 | 0.6275 ± 0.0042 | 0.5951 ± 0.0111 | 0.8245 ± 0.0029 | 20.5% |
| Naive Bayes | real + guard | 0.6585 ± 0.0016 | 0.6818 ± 0.0014 | 0.6218 ± 0.0018 | 0.5841 ± 0.0023 | 0.8257 ± 0.0029 | 20.4% |
| Perceptron | real + guard | 0.6768 ± 0.0065 | 0.6990 ± 0.0042 | 0.6287 ± 0.0026 | 0.6001 ± 0.0046 | 0.8238 ± 0.0034 | 20.4% |

k-NN was not run with a real prior (a single k-NN seed takes 1 to 2 hours on our machine).

### Learning curve (balanced prior, seeds 170 to 172; 100% uses five seeds)

| Method | Share of training rows | Balanced macro-F1 | Natural acc |
|---|---|---|---|
| Naive Bayes | 10% | 0.6456 | 0.4655 |
| | 25% | 0.6689 | 0.4956 |
| | 50% | 0.6820 | 0.5214 |
| | 100% | 0.7007 | 0.5500 |
| Perceptron | 10% | 0.6706 | 0.4739 |
| | 25% | 0.6887 | 0.4993 |
| | 50% | 0.7041 | 0.5231 |
| | 100% | 0.7219 | 0.5480 |

### Chapter-01 exclusion (balanced prior, seeds 170 to 172)

Change from removing chapter 01 from every split, in percentage points, against the same three seeds with all chapters:

| Method | Balanced acc | Balanced macro-F1 | Natural acc | Natural macro-F1 |
|---|---|---|---|---|
| Naive Bayes | +0.5 | +0.4 | +0.4 | +0.1 |
| Perceptron | +0.3 | +0.3 | +0.5 | +0.4 |
| k-NN | +1.0 | +0.8 | +2.8 | +1.2 |

---

## C. Findings and Explanations

The explanations are our reading of the results, not tested causes.

1. **The ranking is stable.** The Perceptron is best on the balanced test, Naive Bayes matches it on the natural test and ranks better on top-3, and k-NN is last and least stable.
2. **The real prior is the largest gain.** With the guard, natural accuracy rises 7.2 points (Naive Bayes) and 8.1 points (Perceptron), natural macro-F1 rises about 10 to 12 points, and balanced macro-F1 falls about 2 points.
3. **The guard works as a stabiliser.** It does not raise the mean much. It removes the two bad strength picks, so the balanced-test standard deviation of accuracy falls from 0.030 to 0.002 (Naive Bayes) and from 0.057 to 0.007 (Perceptron). Its tolerance of 0.04 was chosen after seeing test results, so it is partly informed by them. We state this as a limitation.
4. **More data would help.** Each doubling of the training rows adds about 1.3 to 1.9 points of balanced macro-F1 and 2.4 to 2.9 points of natural accuracy, and the curves have not flattened at our cap of 1,500 rows per chapter.
5. **Chapter-01 label noise is a small effect.** Removing it changes Naive Bayes and Perceptron scores by about half a point or less. Part of that is mechanical, because the test sets also lose those rows.
6. **The main errors are in the large chapters** 84, 85, 39, 73 and 90, where short part descriptions fit several chapters.

---

## D. Division of Tasks

| Member | Task | Can explain |
|---|---|---|
| Mark | Runner, seeds and feature sweep | `experiment.py`, `run_seeds.py`, `summarize_seeds.py` |
| Jose | Real chapter priors and number tokens | `adjust_for_prior` and `prior_log_ratio` in `models.py`, `text.py` |
| Joas | Figures, comparison table, tests | `plot_results.py`, `tests/` |
| Joas | Guarded prior, `--train-frac` and `--exclude` options, extra experiments (drafted with Claude) | `_tune_prior` in `experiment.py`, `run_seeds.py`, `tests/test_prior_guard.py` |
| Joas | README, project page, task log, reports (drafted with Claude) | `README.md`, `index.html`, `TASKLOG.md` |

The full history by milestone is in `TASKLOG.md`.

---

## E. Problems Encountered

- **Long k-NN runs.** One k-NN seed took 56 to 120 minutes on our machine, against about 17 minutes in earlier runs. The three k-NN chapter-01 runs took about four and a half hours in total. We ran k-NN one seed at a time so progress was visible and nothing was lost if a run stopped.
- **Unstable prior strength** in Milestone 3 (Perceptron seed 172 and Naive Bayes seed 173), fixed by the guard. The tolerance value is partly informed by test results.
- **Label noise** in the source labels (for example chapter 01) limits scores in some chapters.
- **Test-set noise.** Gaps under about 1 point are treated as ties.
- **Fewer seeds for extra experiments.** The learning curve and the chapter-01 runs use three seeds, and k-NN has no prior or learning-curve runs, because of run time.

---

## F. Plan for Presentation Day

- Write the slides: problem, dataset, methods, results, conclusion. Add the slide link to the project page.
- Divide the parts so every member presents, and rehearse to about 15 minutes.
- Prepare for Q&A: every member should be able to explain every file, especially the three models, the metrics, the sampling, and the guarded prior.
- Final check of the repository: README instructions, tests passing, and no changes after the deadline.
- Submit the peer evaluation forms.
- If time allows: the `--numbers 1` seed runs, and k-NN with the guarded prior on one seed.
