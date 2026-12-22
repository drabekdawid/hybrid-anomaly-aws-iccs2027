#!/usr/bin/env bash
# Pakiet B (2026-12-22): zapis wyników okien dla głównego protokołu oraz wariant realistycznych ataków.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
L=results/logs
M="IF,LOF,OC-SVM,AE,AE->IF,AE+IF,IF[X+AEerr]"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
$PY experiments/flaws_main.py --seeds 10 --models "$M" --tag main_scores --save-scores > $L/b_main_scores.log 2>&1 &
$PY experiments/flaws_build_realistic.py --seeds 10 > $L/b_build_realistic.log 2>&1
$PY experiments/flaws_main.py --seeds 10 --models "$M" --cache realistic --tag realistic --save-scores > $L/b_realistic.log 2>&1
wait
echo "B ok"
