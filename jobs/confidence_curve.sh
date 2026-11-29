#!/bin/bash
# The HA's confidence over training (ECE and AUROC at every validation step), for the slides/paper.
# Baseline: the shared-adapter HA trained jointly (attempt 2). H3a: the frozen separately fine-tuned HA,
# so any change there comes only from the DA's tests.
#
#   sbatch --export=ALL,SCRIPT=jobs/confidence_curve.sh slurm/cpu_script.sbatch
#
# Output: outputs/confidence_curve.csv (aggregate per step, no patient data) and a table in the job log.
set -euo pipefail
"$PY" -u scripts/confidence_curve.py \
  --run baseline=outputs/cost_sweep/cost_1_attempt2/train \
  --run h3a=outputs/h3/h3a_ha0/train \
  --out outputs/confidence_curve.csv
