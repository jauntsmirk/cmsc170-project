#!/usr/bin/env bash
# Milestone 4 experiments, in order (Linux/macOS version of run_m4.ps1).
# Run from the repository root with the venv active:
#     source .venv/bin/activate
#     bash scripts/run_m4.sh
# For a long unattended run:
#     nohup bash scripts/run_m4.sh > results/m4_run.log 2>&1 &
# Every run is saved to results/seeds.csv as soon as it finishes, and finished runs are
# skipped, so you can stop (Ctrl+C) and start this script again at any time.
set -euo pipefail

run() {
    echo
    echo "==== $1 ===="
    shift
    echo "python $*"
    python "$@"
}

# 0. Check the code (no data needed)
run "unit tests" -m unittest discover -s tests

# 1. Feature sweep for both k-NN versions (validation only, seed 170). Cosine k-NN is rerun
#    because its tie rule changed (old rows: results/archive_knn_m3_dense_search.csv)
run "sweep: k-NN and Lab 06 k-NN" scripts/run_seeds.py --phase sweep --methods knn,knn_euclid \
    --vocab 2000,5000,10000,20000,40000

# 2. Five seeds for both k-NN versions (balanced prior)
run "seeds: k-NN and Lab 06 k-NN" scripts/run_seeds.py --phase seeds --methods knn,knn_euclid

# 3. Real prior with the final rule (combined) for every method
run "seeds: real prior, combined rule" scripts/run_seeds.py --phase seeds --prior real \
    --prior-rule combined --methods nb,perceptron,knn,knn_euclid

# 4. Real prior with the Milestone 3 rule for k-NN (NB and Perceptron already have it)
run "seeds: k-NN real prior, Milestone 3 rule" scripts/run_seeds.py --phase seeds --prior real \
    --prior-rule natural_acc --methods knn

# 5. Learning curve (1.0 already exists)
for f in 0.1 0.25 0.5; do
    run "learning curve, train-frac $f" scripts/run_seeds.py --phase seeds --train-frac "$f" \
        --methods nb,perceptron,knn
done

# 6. Without the noisy chapter 01
run "chapter 01 excluded" scripts/run_seeds.py --phase seeds --exclude 01 --methods nb,perceptron,knn

# 7. Tables and figures
run "summary table" scripts/summarize_seeds.py
run "figures" scripts/plot_results.py

echo
echo "Done. Check results/seeds_summary.md, results/m3_comparison.md and results/figures/"
