# Milestone 4 experiments, in order. Run from the repository root with the venv active:
#     .\.venv\Scripts\Activate.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\run_m4.ps1
# Every run is saved to results\seeds.csv as soon as it finishes, and finished runs are
# skipped, so you can stop (Ctrl+C) and start this script again at any time.
# A log is written to results\m4_run.log.

$ErrorActionPreference = "Stop"
Start-Transcript -Path results\m4_run.log -Append | Out-Null

function Run($label, $cmd) {
    Write-Host ""
    Write-Host "==== $label ====" -ForegroundColor Cyan
    Write-Host "python $cmd"
    Invoke-Expression "python $cmd"
    if ($LASTEXITCODE -ne 0) { throw "failed: $label" }
}

# 0. Check the code (no data needed)
Run "unit tests" "-m unittest discover -s tests"

# 1. Feature sweep for both k-NN versions (validation only, seed 170). Cosine k-NN is rerun
#    because its tie rule changed (old rows: results\archive_knn_m3_dense_search.csv)
Run "sweep: k-NN and Lab 06 k-NN" "scripts/run_seeds.py --phase sweep --methods knn,knn_euclid --vocab 2000,5000,10000,20000,40000"

# 2. Five seeds for both k-NN versions (balanced prior)
Run "seeds: k-NN and Lab 06 k-NN" "scripts/run_seeds.py --phase seeds --methods knn,knn_euclid"

# 3. Real prior with the new, stable rule (combined) for every method
Run "seeds: real prior, combined rule" "scripts/run_seeds.py --phase seeds --prior real --prior-rule combined --methods nb,perceptron,knn,knn_euclid"

# 4. Real prior with the Milestone 3 rule for k-NN (NB and Perceptron already have it)
Run "seeds: k-NN real prior, Milestone 3 rule" "scripts/run_seeds.py --phase seeds --prior real --prior-rule natural_acc --methods knn"

# 5. Learning curve (1.0 already exists)
foreach ($f in 0.1, 0.25, 0.5) {
    Run "learning curve, train-frac $f" "scripts/run_seeds.py --phase seeds --train-frac $f --methods nb,perceptron,knn"
}

# 6. Without the noisy chapter 01
Run "chapter 01 excluded" "scripts/run_seeds.py --phase seeds --exclude 01 --methods nb,perceptron,knn"

# 7. Tables and figures
Run "summary table" "scripts/summarize_seeds.py"
Run "figures" "scripts/plot_results.py"

Write-Host ""
Write-Host "Done. Check results\seeds_summary.md, results\m3_comparison.md, and results\figures\" -ForegroundColor Green
Stop-Transcript | Out-Null
