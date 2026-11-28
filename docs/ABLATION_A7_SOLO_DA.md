# A7: a DA trained without any HA (ablation)

**Written November 28, 2026, before training.** Fixed before any A7 result exists. Exploratory: decided after
the main results. Deadline: end of day, November 29.

## Why

A4a (`docs/FINAL_ANALYSES.md`) hid the HA from DAs that were *trained with* one: the baseline DA fell from
85.4% to 59.2% and H3a's DA from 85.8% to 73.3%. Those DAs were confused by a missing input they had always
seen, so A4a measures **reliance**, not how good a DA trained alone can be. A7 trains a DA from scratch that
never sees a hypothesis. Does the HA help the DA *learn*, or only *diagnose*?

## Design (`src/train_hidden_ha.py`, `slurm/train_solo_da.sbatch`)

- **The same as H3a in every other way:** a new DA from scratch, original reward (cost weight 1),
  4 rollouts, validation on 240 patients every 100 steps, resume fix.
- **The one change:** the environment is `HiddenHAEnvironment` from step 0. The frozen separately fine-tuned
  HA is still computed after every test and logged, but its hypothesis is **never** added to the DA's
  transcript. So the DA learns alone, and we can still measure how good its tests are for the HA.
- **Budget: 700 steps** (about 21 h), the same as H3a.
- **Caveat:** the DA's instructions are unchanged and still describe a hypothesis agent; only the hypotheses
  are missing.
- **Outputs:** `outputs/h3/solo_ha0/train/`; test (HA still hidden): `outputs/h3/solo_ha0/hidden_ha_seed0_step_XXXX/`.

## Checkpoint choice (validation only)

- **Solo DA:** the highest validation accuracy among steps 100–700, excluding steps with < 0.5 tests
  per patient; ties go to the lower cost.
- **Comparison:** H3a at its validation-chosen step 700 (the same budget; already tested).
- **Fallback if the run is not finished in time for the deadline:** choose the solo DA's step by the
  same rule among the validated steps reached, and compare it with H3a's best validation step within the
  same range (tested with `slurm/evaluate_frozen_ha.sbatch`). Reported as such.

## Comparisons (240 MIMIC test patients, paired; `jobs/solo_stats.sh`)

- **Primary:** solo DA's diagnosis vs H3a's DA diagnosis (step 700). **"The HA helps the DA learn"** if
  H3a minus solo has a 95% CI entirely above 0. If the CI includes 0, the HA's value is its diagnosis,
  not the DA's training.
- **Secondary:**
  - the HA's final hypothesis computed silently from the solo DA's tests vs from H3a's tests
    (is a solo DA's search as good for the HA?);
  - solo vs the baseline;
  - tests per patient, CT rate, cost.
- **Caveat:** single run (exploratory).

## Run

```bash
s=$(sbatch --parsable --export=ALL,SMOKE=1 slurm/train_solo_da.sbatch)     # 4 steps
j=$(sbatch --parsable --dependency=afterok:$s slurm/train_solo_da.sbatch)  # 700 steps
sbatch --dependency=afterany:$j slurm/train_solo_da.sbatch                 # spare
```

## Results

**Run log:** submitted on November 28, 2026: 53196492 (smoke, 4 steps) → 53196493 (700 steps) → 53196494 (spare).

(to be filled in)
