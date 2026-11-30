# Classifying Philippine Import Goods into HS Chapters

**Team Kramer** (CMSC 170: Introduction to Artificial Intelligence, UP Los Baños)
Mark Justin Feliciano, Ivan Joas Managat, Jose Anrhed Pesimo

Given the free-text goods description on a Philippine import declaration, predict its Harmonized System (HS) chapter, the first two digits of the tariff code (96 classes). We compare three methods written from scratch: **Naive Bayes with Laplace smoothing**, a **multi-class averaged Perceptron**, and **cosine k-NN** (plus the Lab 06 version of k-NN, Euclidean distance with a majority vote, as a variant). We also test a correction for the real chapter mix.

Project page: https://jauntsmirk.github.io/cmsc170-project/

## Code rules

Only the Python standard library, NumPy (arrays and basic linear algebra) and Matplotlib (plots) are used. There is no pandas, scikit-learn or other machine-learning library. See the AI tool disclosure on the project page.

## Repository layout

```
hsclf/                 the library
  sampling.py          streaming reservoir samplers for the yearly files
  split.py             year split and per-chapter capping
  text.py              cleaning, tokenizer, vocabulary, tf-idf, sparse matrix
  models.py            Naive Bayes, Perceptron, k-NN, real-prior correction
  metrics.py           accuracy, macro-F1, top-3, value on wrong rows, confusion matrix
  experiment.py        one experiment = one method, one seed, one feature setting
  tabular.py           small CSV helpers
scripts/
  sample_customs.py    step 1: sample the raw yearly files
  build_dataset.py     step 2: build train, validation and test sets
  run_experiments.py   Milestone 2 single run (seed 170)
  run_seeds.py         sweep and multi-seed comparison, saved to results/seeds.csv
  summarize_seeds.py   mean and std table, results/seeds_summary.md
  plot_results.py      figures in results/figures/ and results/m3_comparison.md
  show_errors.py       example misclassified descriptions
  make_synthetic.py    FAKE data for testing the pipeline only
  run_m4.sh            all Milestone 4 runs in order (run_m4.ps1 on Windows)
tests/                 unit tests (no download needed)
docs/                  milestone reports and sampling notes
results/               result tables and figures
index.html             the GitHub Pages project page
docs/TASKLOG.md        contributions of each member
```

## Setup

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

NumPy installed with `apt` can use a slow reference BLAS (we measured about 80 times slower). Use the venv, and check the speed:

```bash
python -c "
import numpy as np, time
a=np.random.rand(2048,5000).astype(np.float32); b=np.random.rand(5000,2000).astype(np.float32)
a@b
t=time.time(); a@b; dt=time.time()-t; print(f'{dt:.2f}s  {2*2048*5000*2000/dt/1e9:.0f} GFLOPS')
"
```

It should print hundreds of GFLOPS.

## Dataset

Bureau of Customs import transactions, 2012 to 2025 (65,163,468 rows, 37 columns), compiled by BetterGov.PH: https://huggingface.co/datasets/bettergovph/open-customs-data

The data is about 12 GB, so it is **not** in this repository (`data/` is in `.gitignore`). Put one CSV per year in `data/raw/` as `2012.csv` ... `2025.csv`. The reader accepts both header formats (2012–2019 and 2020–2025) and uses only the columns common to both: the HS code, the goods description and the dutiable value.

You can sample one file at a time, so you can download, sample and delete each raw file in turn. Only one big file (up to 1.8 GB) is then on disk at a time:

```bash
mkdir -p data/raw
for y in $(seq 2012 2025); do
  curl -L --fail -o data/raw/$y.csv \
    "https://huggingface.co/datasets/bettergovph/open-customs-data/resolve/main/yearly/csv/$y.csv"
  python scripts/sample_customs.py --years $y
  rm data/raw/$y.csv
done
```

On Windows PowerShell use `curl.exe` and `Remove-Item` instead. If a download fails partway, rerun the loop from that year; finished years are kept.

## Reproduce the results

Run from the repository root. Every step is seeded, so a rerun gives the same numbers.

```bash
# 1. Sample every yearly file (seed 170): data/pool/
python scripts/sample_customs.py --data-dir data/raw --out-dir data/pool

# 2. Build train / validation / test sets: data/processed/
python scripts/build_dataset.py

# 3. Feature sweep, validation only (about 25 minutes)
python scripts/run_seeds.py --phase sweep --vocab 2000,5000,10000,20000,40000
python scripts/run_seeds.py --phase sweep --vocab 20000,40000 --numbers 1 --methods nb,perceptron

# 4. Comparison over seeds 170-174, each method with its best sweep setting
python scripts/run_seeds.py --phase seeds                                          # balanced prior
python scripts/run_seeds.py --phase seeds --prior real                             # real prior, combined rule (final)
python scripts/run_seeds.py --phase seeds --prior real --prior-rule natural_acc    # Milestone 3 rule
python scripts/run_seeds.py --phase seeds --prior real --prior-rule guarded        # guarded rule (comparison only)

# 5. Tables and figures
python scripts/summarize_seeds.py    # results/seeds_summary.md
python scripts/plot_results.py       # results/figures/*.png, results/m3_comparison.md
```

Runs are saved to `results/seeds.csv` as they finish, and a rerun skips anything already there, so it is safe to stop and restart. For long runs: `nohup python scripts/run_seeds.py --phase seeds > results/seeds_run.log 2>&1 &`

Approximate time on an Intel Core Ultra 9 185H with pip's NumPy: Naive Bayes and the Perceptron take 1 to 2 minutes per seed. k-NN took about 17 minutes per seed with the Milestone 3 search; the inverted-index search (Milestone 4) finds the same neighbours in under a minute. Real-prior runs take longer.

All Milestone 4 runs in order: `bash scripts/run_m4.sh` (Linux/macOS) or `scripts/run_m4.ps1` (Windows).

Extra experiments (seeds phase only):

```bash
python scripts/run_seeds.py --phase seeds --exclude 01 --seeds 170-172          # drop chapter 01 everywhere
python scripts/run_seeds.py --phase seeds --train-frac 0.25 --methods nb,perceptron --seeds 170-172   # learning curve
```

## Tests

```bash
python -m unittest discover -s tests
```

The tests use tiny fake data. No download is needed.

## Testing without the real data

`python scripts/make_synthetic.py` writes **fake** yearly files to `data/synthetic_raw/` so the whole pipeline can be tried quickly. Never report results from it. Add `--years 2012-2025` if you want to try the real-prior runs too; they need every training year in the sampling log.

## Design notes

- Years are split, not rows: train 2012–2021, validation 2022, test 2023–2025.
- Two test sets: balanced (200 rows per chapter) and natural (the real chapter mix).
- Chapters with fewer rows than the cap are kept whole and never copied. See `docs/SAMPLING.md`.
- The vocabulary and idf weights are fitted on training text only; hyperparameters are chosen on validation only.
- The seed changes which training rows survive the per-chapter cap. The test sets are the same for every seed, so the spread measures sensitivity to the training sample. See `docs/RUNNER.md`.
