# Hypothesis H3d: halving the test-cost weight

**Written November 26, 2026, before training.** Fixed before any H3d result exists.

## Why

Every DA trained long enough drifted to ordering (almost) no tests: the H4c frozen arm (step 1100:
0.00 tests, 78.8% on test), the H4c joint rerun (from step 1200: ≤ 0.17 tests), and H3c (step 700: 0.33
tests). The reward explains it:
- a correct diagnosis earns +1.0, while a CT costs −0.128, an ultrasound −0.126 and an MRI −0.48
  (`configs/reward_function/defaults.yaml`);
- the separately fine-tuned HA is already about 78% right from the history alone, and tests raise it
  to about 88%, so +10 points of accuracy cost about one CT;
- under this reward, "no tests" scores at least as well. For example, frozen step 1100 (78.8%, $0)
  beats H3a (85.8%, $1,025) in reward.

A better HA made tests less valuable to a cost-sensitive DA. **Halving the cost weight** (a CT is then
worth about 6 accuracy points instead of 13) should make informative tests pay off again, trading cost
for accuracy.

"Require at least one test" was considered and rejected: a urinalysis (−0.005) or a blood count
(−0.007) is nearly free, so the DA could satisfy the rule with an uninformative test (the H3b failure mode).

## Design

- **One change from the base design:** the test-cost multiplier is **0.5** instead of 1.0
  (`reward_function.reward_functions.2.multiplier=0.5`). Everything else is identical: frozen
  separately fine-tuned HA, new DA, 700 steps, 4 rollouts, validation every 100 steps, resume fix.
- **Base design** (`DESIGN`), decided by H3c's test result before H3d starts:
  - `defer` (H3c: the HA's hypothesis is always the diagnosis) if H3c's test accuracy is at least
    H3a + defer's (88.3%);
  - otherwise `plain` (H3a: the DA makes its own diagnosis).
- **Outputs:** `outputs/h3/h3d_<design>_ha0/`.

## Checkpoint choice (validation only)

As H3c: the highest validation accuracy among steps 100–700, excluding steps with < 0.5 tests per
patient; ties go to the lower cost.

## Comparisons (240 MIMIC test patients, paired; `jobs/h3d_stats.sh`)

- **Primary:** H3d vs the same design at cost weight 1 (H3c for `defer`; H3a for `plain`), on accuracy.
  **Supported** ("a lower cost weight buys accuracy") if the 95% CI is entirely above 0. The cost
  difference is reported alongside (expected to rise).
- **Secondary:**
  - H3d vs the baseline (better if the CI is above 0);
  - H3d vs H3a + defer;
  - tests per patient, CT rate, cost.
- **Caveat:** a single run, and a different point on the accuracy–cost trade-off, not a free gain.
  Reward-based comparisons with weight-1 runs are not meaningful; compare accuracy and cost separately.

## Run

```bash
sbatch --export=ALL,DESIGN=<defer|plain>,SMOKE=1 slurm/train_h3d.sbatch     # 4 steps
sbatch --export=ALL,DESIGN=<defer|plain> slurm/train_h3d.sbatch             # 700 steps
```

**Test after choosing the step:**
```bash
# DESIGN=defer
sbatch --export=ALL,RUN_ROOT=outputs/h3/h3d_defer_ha0,ADAPTER_STEP=<step> slurm/evaluate_defer_ha.sbatch
# DESIGN=plain
sbatch --export=ALL,RUN_ROOT=outputs/h3/h3d_plain_ha0,ADAPTER_STEP=<step>,COST_MULTIPLIER=0.5 slurm/evaluate_frozen_ha.sbatch
# then
sbatch --export=ALL,SCRIPT=jobs/h3d_stats.sh,DESIGN=<design>,STEP=<step> slurm/cpu_script.sbatch
```

## Results

- **Design decided (November 26):** H3c's test accuracy was 83.8% < 88.3%, so **DESIGN=plain**: H3a with
  the cost weight halved. Primary comparison: H3d vs H3a (step 700).
- **Training finished** in one job (52967681, 2026-11-26 22:23 → 2026-11-27 22:19, `train exit=0`).

**Validation curve** (accuracy, tests per patient, cost):

| Step | 0 | 100 | 200 | 300 | 400 | 500 | 600 | **700** |
|---|---|---|---|---|---|---|---|---|
| Accuracy | 4.4% | 39.2% | 51.7% | 56.0% | 67.0% | 66.1% | 69.6% | **69.6%** |
| Tests | 0.96 | 1.66 | 1.76 | 1.48 | 1.72 | 1.70 | 1.86 | **1.89** |
| Cost | $714 | $1,083 | $1,189 | $1,188 | $1,037 | $831 | $702 | **$562** |

**Chosen step: 700.** It ties with 600 on validation accuracy, and the tie goes to the lower validation
cost; both pass the 0.5-tests guard. Unlike the weight-1 runs, tests per patient *rose* over training
(no drift to zero within 700 steps), but cost fell, which suggests more, cheaper tests. The test run
shows whether they help the HA.

**Test run:** 53193730 (evaluation, step 700) → 53193731 (`jobs/h3d_stats.sh`).

**Test (step 700; `outputs/h3/h3d_plain_ha0/frozen_ha_seed0_step_0700`, statistics `stats_*` and
`outputs/final_analyses/a6_defer_vs_baseline.md`):** **75.4%** [69.6, 80.4], 2.06 tests per patient,
**$467** per case.

| Comparison | Other | Difference [95% CI] | Wins/losses | p |
|---|---|---|---|---|
| **vs H3a (primary, same design at weight 1)** | 85.8 | **−10.4 [−15.4, −5.4]** | +7/−32 | < 0.001 |
| vs baseline | 85.4 | −10.0 [−15.8, −4.2] | +17/−41 | 0.002 |
| vs H3a + defer | 88.3 | −12.9 [−17.5, −8.3] | +2/−33 | < 0.001 |

**Tests ordered (share of test patients):** CT **0%**, MRI 0%, ultrasound 0.8%, radiograph 36.7%, blood count
95.8%, basic metabolic panel 48.8%, liver panel 18.8%. No CT for any disease.

**The HA's final hypothesis from H3d's tests** (`stats_final_hypothesis/test_stats.md`): **76.7%** [70.9, 81.6],
class-mean 74.7%, vs 88.3% from H3a's tests and 87.1% from the baseline's. The cheap tests leave the HA
without the information it needs, so the loss is in the search, not in the DA ignoring the HA.

**Verdict: rejected, in the opposite direction.** Halving the cost weight did not buy accuracy: the DA
settled on cheap laboratory panels and radiographs and never used CT, much like H3b (CT 1.7%, 74.6%). With
CT costing half as much reward it should have been *more* attractive, so the simple account ("the cost
weight makes informative tests not worth it") is incomplete. A more plausible reading: with one patient
and 4 rollouts per step, GRPO locks into the test strategy it finds early, and an expensive test that
pays off only sometimes is rarely reinforced. Which strategy a run finds looks path-dependent (H3a found
CT; H3b and H3d did not). Single run, so the reward change and run-to-run variation cannot be separated.
