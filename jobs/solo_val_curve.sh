#!/bin/bash
# A7: validation curve of the solo DA (no HA), to choose its step by the pre-registered rule in
# docs/ABLATION_A7_SOLO_DA.md (best validation accuracy over steps 100-700, excluding steps with
# < 0.5 tests per patient; ties go to the lower cost).
#
#   sbatch --export=ALL,SCRIPT=jobs/solo_val_curve.sh slurm/cpu_script.sbatch
#
# Output: the Markdown table in logs/lacdm_cpu_<jobid>.out, and
# outputs/h3/solo_ha0/train/episodes/val_curve.csv
set -euo pipefail
TRAIN_DIR=outputs/h3/solo_ha0/train
ls "$TRAIN_DIR"/episodes/val_step_*_summary.json
"$PY" -u scripts/validation_curve.py "$TRAIN_DIR"
