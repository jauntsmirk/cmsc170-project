# Task log of member contributions (Team Kramer)

This log follows the milestone reports. Each person can explain the files listed against their name.

| Member | Full name |
|---|---|
| Mark | Mark Justin Feliciano |
| Jose | Jose Anrhed Pesimo |
| Joas | Ivan Joas Managat |

## Milestone 1: Proposal and setup

| Task | Done by |
|---|---|
| Choose the dataset and frame the task | Whole group |
| Draft the proposal (AI-assisted, see disclosure on the project page) | Whole group |
| Create the repository and add the instructor | Whole group |

## Milestone 2: Data preparation and implementation

| Member | Task | Can explain |
|---|---|---|
| Ivan Joas Managat | Data download and sampling | `sampling.py`, `sample_customs.py` |
| Jose Anrhed Pesimo | Preprocessing and features | `text.py` |
| Mark Justin Feliciano | Metrics and splits | `metrics.py`, `split.py`, `build_dataset.py` |
| Jose Anrhed Pesimo | Models and experiments | `models.py`, `run_experiments.py` |

## Milestone 3: Comparison

| Member | Task | Can explain |
|---|---|---|
| Mark | Runner, seeds and feature sweep | `experiment.py`, `run_seeds.py`, `summarize_seeds.py` |
| Jose | Real chapter priors and number tokens | `adjust_for_prior` and `prior_log_ratio` in `models.py`, `text.py` |
| Joas | Figures, comparison table and Milestone 3 report | `plot_results.py` |
| Joas | Tests | `tests/` |

## Milestone 4: Full results

| Member | Task | Can explain |
|---|---|---|
| Joas | `--train-frac` and `--exclude` options, guarded prior rule and its tests (drafted with Claude, applied and run by Joas) | `run_seeds.py`, `_tune_prior` in `experiment.py`, `tests/test_prior_guard.py` |
| Joas | README, project page and this task log (drafted with Claude) | `README.md`, `index.html` |
| Jose | Inverted-index k-NN search, Lab 06 k-NN variant, combined prior rule, Milestone 4 report draft and run script (written with Claude) | `KNN` in `models.py`, `_tune_prior` in `experiment.py`, `tests/test_m4.py`, `run_m4.ps1` |
| Mark | Merge of the `priors-and-numbers` and `m4` branches: guarded rule kept as a comparison rule, Decision Tree left out, k-NN tie rule (`top_k_rows`) and its tests, Linux run script, full Milestone 4 runs, final numbers in the report and page (done with Claude) | `top_k_rows` in `models.py`, `experiment.py`, `run_m4.sh` |

## AI tool use

Claude (Anthropic) was used to draft parts of the work, as listed under AI tool use on the project page. Every member must be able to explain every line of the code and the report.
