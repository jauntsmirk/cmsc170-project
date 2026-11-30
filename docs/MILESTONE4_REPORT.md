# Milestone 4: Progress Report (Team Kramer) (DRAFT)

**Project:** Classifying Philippine Import Goods into HS Chapters from Their Descriptions
**Repository:** https://github.com/jauntsmirk/cmsc170-project
**Project page:** https://jauntsmirk.github.io/cmsc170-project/

> Draft. Numbers marked **[run]** come from `scripts/run_m4.sh` (or `run_m4.ps1` on Windows); fill them in from
> `results/m3_comparison.md` and `results/seeds_summary.md`, then delete this note.

## A. Progress Overview

- **Decision Tree dropped (scope).** It was listed as an optional fourth method since Milestone 2 and
  was implemented on the `m4` branch, but the final comparison keeps three methods, the spec's
  minimum, so each can be tuned, run over five seeds and explained in full.
- **Lab 06 k-NN variant** (`knn_euclid`): Euclidean distance on binary word vectors with a plain
  majority vote, the comparison promised in Milestone 1.
- **Faster k-NN, same results.** The neighbour search uses an inverted index (for each word, the
  training rows that contain it), so only rows sharing a word are scored. A test checks it gives the
  same neighbours as the Milestone 3 dense search. This made the k-NN runs below affordable.
- **Deterministic k-NN ties.** Many descriptions are exact duplicates, so many rows tie on
  similarity. Both searches now break ties by the lower training row (`top_k_rows`); before, 11%
  of 3,000 validation rows got different neighbours from the two searches. The Milestone 3 cosine
  k-NN rows were archived and rerun.
- **Stable prior strength.** The strength is now chosen by the average of natural-2022 accuracy and
  balanced-2022 macro-F1 (`--prior-rule combined`), instead of natural accuracy alone.
- **All methods with the real prior**, including both k-NN versions.
- **Guarded prior rule kept as a comparison.** Ivan's guard (`--prior-rule guarded`) is in the code
  and results, but its 0.04 tolerance was set after seeing Milestone 3 test results, so the
  combined rule, which uses 2022 data only, is the final one.
- **Learning curve** (10%, 25%, 50%, 100% of the training rows) and **chapter 01 excluded**.
- **Project page** (`index.md`, GitHub Pages), full README, task log (`docs/TASK_LOG.md`).
- Tests: `tests/test_m4.py` (54 tests in total pass).

## B. Final comparison (five seeds, mean ± std)

**[run]** Paste the table from `results/m3_comparison.md` (balanced prior, real prior with the
Milestone 3 rule, real prior with the combined rule, all methods).

## C. Learning curve and chapter 01

**[run]** Figure 7 (`fig7_learning_curve.png`): does macro-F1 still rise from 50% to 100%? If yes,
more data would help; if flat, our sample is large enough.
**[run]** Figure 8 (`fig8_exclude_ch01.png`): change in natural accuracy and macro-F1 when chapter 01
is removed from every split (note the test sets also lose chapter 01 rows).

## D. Findings and explanations

**[run]** Write after the results. Points to check:
1. Lab 06 k-NN against cosine k-NN: binary Euclidean ignores word importance (no idf) and favours
   short training rows, so we expect it to be weaker.
2. Combined prior rule: are the chosen strengths the same across seeds now, and how much natural
   gain is kept?
3. k-NN with the real prior: smaller gain expected, because the prior can only reweight chapters
   already among the k neighbours.

## E. Division of Tasks

| Member | Task | Can explain |
|---|---|---|
| _fill in_ | Fast k-NN and Lab 06 variant | `KNN` in `models.py` |
| _fill in_ | Combined prior rule, M4 runs | `_tune_prior` in `experiment.py`, `run_m4.ps1` |
| _fill in_ | Figures, tables, project page, slides | `plot_results.py`, `index.md` |

## F. Problems encountered

- k-NN cost (about 18 minutes per seed with the dense search), solved with the inverted index.
- Two branches (`priors-and-numbers` and `m4`) changed the prior rule in different ways; they were
  merged into one, keeping both rules plus the Milestone 3 one.
- k-NN ties made the fast and the old search disagree on real data even though the tests passed
  (the tests had no ties); fixed with one tie rule and a test full of duplicates.
- **[run]** Anything that happened during the final runs.

## G. AI tool disclosure

See the project page. The Milestone 4 code listed in section A was written with Claude and
reviewed, tested and explained by the group.
