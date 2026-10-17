#!/usr/bin/env bash
set -euo pipefail

mkdir -p runs

for i in 1 2 3 4; do
    checkpoint="runs/attention_${i}.pt"
    logfile="runs/results_${i}.txt"

    echo "=== Run ${i} ==="
    echo "Checkpoint: ${checkpoint}"
    echo "Logfile: ${logfile}"

    python3 -u main.py "${checkpoint}" 2>&1 | tee "${logfile}"
done
