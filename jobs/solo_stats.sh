# A7 (docs/ABLATION_A7_SOLO_DA.md): the solo DA vs H3a (step 700 by default; the fallback uses H3a's best step in
# the same range), and the baseline.
#   sbatch --export=ALL,SCRIPT=jobs/solo_stats.sh,STEP=<solo step> slurm/cpu_script.sbatch
#   fallback: add H3A_STEP=<H3a's best validation step within the same range>
# diagnosis = the DA's own diagnosis; final_hypothesis = the HA's answer from each DA's tests (hidden from the solo DA).
# Output: outputs/h3/solo_ha0/stats_<score>/test_stats.md
: "${STEP:?Set STEP (the validation-chosen step of the solo DA)}"
H3A_STEP="${H3A_STEP:-700}"
S=outputs/h3/solo_ha0/hidden_ha_seed0_$(printf 'step_%04d' "$STEP")
A=outputs/h3/h3a_ha0/frozen_ha_seed0_$(printf 'step_%04d' "$H3A_STEP")
for score in diagnosis final_hypothesis; do
  "$PY" -u scripts/test_stats.py --score "$score" --resamples 2000 --focus-dir "solo=$S" \
    --extra "h3a=$A" --extra "baseline=outputs/cost_sweep/cost_1_attempt2/test_step_0600" \
    --out-dir "outputs/h3/solo_ha0/stats_$score"
done
