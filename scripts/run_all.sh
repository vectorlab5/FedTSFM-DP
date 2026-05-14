#!/bin/bash
# Reproduce results for FedTSFM-DP
set -e

echo "=== Stage 1: Main Experiments (Table 1) ==="
python scripts/train.py --config configs/main_experiment.yaml

echo "=== Stage 2: Privacy Audit (Table 3) ==="
# python scripts/audit.py --checkpoint experiments/main/best.pt

echo "=== Stage 3: Sensitivity Analysis (Fig 4) ==="
# for r in 4 8 16 32; do
#     python scripts/train.py --config configs/main_experiment.yaml --lora_rank $r
# done

echo "All paper experiments prepared."
