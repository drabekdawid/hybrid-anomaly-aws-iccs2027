#!/usr/bin/env bash
# Przeliczenie wszystkich eksperymentów flAWS po poprawce protokołu (v2, 2026-12-21).
# Główny przebieg idzie sam (pomiar czasu bez konkurencji o CPU), reszta równolegle.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
L=results/logs
TRIM="AE+IF,Trim@base=AE+IF;q=0.02;it=1,Trim@base=AE+IF;q=0.05;it=1,Trim@base=AE+IF;q=0.1;it=1,Trim@base=AE+IF;q=0.05;it=2,IF,Trim@base=IF;q=0.05;it=1"

$PY experiments/flaws_main.py --seeds 10 --fusion-grid --models "IF,LOF,OC-SVM,AE,AE->IF,AE+IF,IF[X+AEerr]" --tag main > $L/v2_main.log 2>&1
$PY experiments/flaws_main.py --seeds 10 --models "LOF,OC-SVM,LOF@scale=std,OC-SVM@scale=std,LOF@scale=robust,OC-SVM@scale=robust" --tag scaling > $L/scaling.log 2>&1
echo "main ok"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY experiments/flaws_main.py --seeds 10 --models "AE+IF@z=2,AE+IF@z=4,AE+IF@z=16,AE+IF@z=32" --tag zdim > $L/v2_zdim.log 2>&1 &
for t in clean contam0.01 contam0.05; do
  $PY experiments/flaws_main.py --seeds 10 --models "$TRIM" --train $t --tag robust_$t > $L/v2_robust_$t.log 2>&1 &
done
$PY experiments/trivial_baselines.py > $L/v2_trivial.log 2>&1 &
wait
echo "all ok"
