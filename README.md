# CMSC 170 Project: Classifying Philippine Import Goods into HS Chapters

**Team Kramer:** Mark Justin Feliciano, Ivan Joas Managat, Jose Anrhed Pesimo

Given the free-text goods description on a Bureau of Customs import declaration, predict its
Harmonized System (HS) chapter (the first two digits of the HS code, 96 classes). We compare
Naive Bayes, a multi-class Perceptron, k-Nearest Neighbors and a Decision Tree (CART), all
written from scratch.

Project page: https://jauntsmirk.github.io/cmsc170-project/
Presentation slides: _link to be added_

## Rules we follow

Standard library, NumPy and Matplotlib only. No pandas, scikit-learn or any library that
implements the methods. Metrics are our own code. See "AI tool disclosure" at the end.

## Repository layout

| Path | What it holds |
|---|---|
| `hsclf/` | Our library: `sampling.py`, `text.py` (preprocessing and features), `split.py`, `metrics.py`, `models.py`, `experiment.py` |
| `scripts/` | Command-line tools (see the steps below) |
| `tests/` | Unit tests (no data needed) |
| `docs/` | Milestone reports, `SAMPLING.md` (how samples are drawn), `RUNNER.md` (how experiments are run) |
| `results/` | Result tables, `seeds.csv` (every run), figures in `results/figures/` |
| `data/` | Created on your machine, not stored in Git (see below) |

## Setup

Python 3.10 or newer.

```
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1
# macOS or Linux:      source .venv/bin/activate
pip install -r requirements.txt
```

Use pip's NumPy. A NumPy installed through `apt` ran about 80 times slower on our laptop.

Check the code works (needs no data):

```
python -m unittest discover -s tests
```

## Data

We use the Philippine Bureau of Customs import transactions for 2012 to 2025, compiled by
BetterGov.PH. The raw files are too large for Git (205 MB to 1.8 GB each, about 12.4 GB in total),
so they are not in this repository.

Download the 14 yearly files `2012.csv` to `2025.csv` from
https://huggingface.co/datasets/bettergovph/open-customs-data/tree/main/yearly/csv
and put them in `data/raw/`. Do not download `combined.parquet`.

## Reproduce the results

Run these from the repository root. The seeds are fixed, so the same files give the same samples.

1. **Sample each year** (one streaming pass per file, reservoir sampling; details in `docs/SAMPLING.md`):
   ```
   python scripts/sample_customs.py --data-dir data/raw --out-dir data/pool
   ```
   The last line should read `balanced_pool.csv: 517,161 rows | natural_sample.csv: 70,000 rows`.
   You can run one year at a time with `--years 2012` and delete the raw file afterwards.

2. **Build the splits** (train 2012 to 2021, validation 2022, test 2023 to 2025):
   ```
   python scripts/build_dataset.py
   ```
   Expected rows: train 143,051, validation 19,050, balanced test 19,200, natural test 15,000.

3. **Choose the vocabulary on validation only** (feature sweep):
   ```
   python scripts/run_seeds.py --phase sweep --vocab 2000,5000,10000,20000,40000
   ```

4. **Compare the methods over five seeds** (170 to 174):
   ```
   python scripts/run_seeds.py --phase seeds
   python scripts/run_seeds.py --phase seeds --prior real --methods nb,perceptron
   ```
   Results are saved after every run, so you can stop and restart.

   Milestone 4 runs (new methods, stable prior rule, learning curve, chapter 01 excluded) are all
   in one script that can be stopped and restarted:
   ```
   powershell -ExecutionPolicy Bypass -File scripts\run_m4.ps1
   ```

5. **Summarize and plot:**
   ```
   python scripts/summarize_seeds.py     # results/seeds_summary.md
   python scripts/plot_results.py        # results/figures/*.png and results/m3_comparison.md
   python scripts/show_tree_rules.py     # results/tree_rules.txt, the top of the Decision Tree
   ```

Other options of `run_seeds.py`: `--methods tree,knn_euclid` (Decision Tree, Lab 06 k-NN),
`--prior-rule combined|natural_acc`, `--numbers 1` (keep tokens such as `220v`), `--train-frac 0.25`
(learning curve), `--exclude 01` (leave out a noisy chapter). `docs/RUNNER.md` explains each one.

To test the pipeline without the real data, `python scripts/make_synthetic.py` writes fake yearly
files. Never report results from them.

## Milestone reports

[Milestone 1](docs/MILESTONE1_REPORT.md), [Milestone 2](docs/MILESTONE2_REPORT.md),
[Milestone 3](docs/MILESTONE3_REPORT.md), [Milestone 4](docs/MILESTONE4_REPORT.md). Each lists who did what.

## Task log

The member task log is in [docs/TASK_LOG.md](docs/TASK_LOG.md).

## AI tool disclosure

We used Claude (Anthropic) during the project. It helped search and compare datasets and draft the
Milestone 1 proposal, explain and review the code, and it wrote parts of the code that the group
reviewed and can explain. The details are in the "AI tool disclosure" section of the project page.
