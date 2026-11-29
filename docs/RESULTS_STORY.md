# Results story: every experiment in one line of reasoning

**The single summary of all results, in order.** Last updated **November 26, 2026**. Update it
whenever a result arrives; the details behind each bullet are in the linked documents.

Unless noted, everything is on the same **240 MIMIC test patients**.

**Statistics used throughout:**
- **Accuracy differences:** exact **McNemar** p-values and **paired bootstrap 95% CIs** (2,000
  resamples of the same patients).
- **Cost, tests and F1:** **paired permutation** tests.
- **Multiple comparisons:** **Holm** correction.
- **A single system's accuracy:** **Wilson** 95% intervals.
- Checkpoints were always chosen on **validation**, and decision rules were **written down before results**.

**Names:**
- **Baseline HA:** jointly trained in the shared adapter.
- **Separately fine-tuned HA:** H2 (called the "new HA" in Week 8).
- **CLM HA:** the contrastive HA.

---

- **Zero-shot (untrained Llama-3-8B):**
  - As the whole system (DA + HA): **8.8%** accuracy. It mostly failed the action format.
  - As an HA alone, scored by probabilities (so format can't fail), on the baseline DA's records:
    **82.5%**; with no tests 61.3%, with all tests 75.4%; ECE 10.8%.
  - **The knowledge is there; the agent behaviour isn't.** (Week 7; `docs/HYPOTHESIS_H2.md`)
- **Baseline (our LA-CDM reproduction, attempt 2, step 600):**
  - The DA and HA share one LoRA adapter and train jointly, as in the paper.
  - Test: **85.4%** [80.4, 89.3], class-mean 84.3% [79.3, 89.2], **$1,259** per case, 1.19 tests,
    HA final hypothesis 87.1%, HA ECE 14.8%, confidence AUROC 0.750.
  - **Matches the paper:** its 81.3% mean per-class accuracy and $1,295.61 average test cost lie inside
    our 95% CIs. Source: LA-CDM arXiv **v3** (2026-02-28), Table 1, with the test-cost reward (micro F1 84.1,
    macro F1 81.3; without the cost reward 82.3% at $1,427.85, Table 2). The paper reports mean per-class
    accuracy, not overall accuracy, so compare it with our 84.3%, not 85.4%. (arXiv v1, June 2025, had no
    cost reward and reported 73.3%.)
  - **The reference for everything below.**
  - **Its HA grew overconfident over training** (validation, every HA call; `scripts/confidence_curve.py`,
    job 53389327): accuracy stayed at about 65–72%, but mean confidence rose from 67% to 96%, ECE from 6% to
    28–30%, and AUROC fell from about 0.72 to 0.54–0.59 by steps 1,800–1,920. The jump starts near step 600
    (ECE 7% → 14%). The frozen HA during H3a's training stays at ECE 5–7% and AUROC 0.82–0.86 throughout.
- **Attempt 3** (the baseline recipe with the HA training fix): 75.4%, $1,115, about **10 points below
  the baseline**. One run per version, so this is at least partly run-to-run noise. The HA was the
  weak spot (44% recall on pancreatitis).
- **H1: does the DA's choice of tests matter?** (`docs/HYPOTHESIS_H1.md`)
  - **Hypothesis:** most of the system's accuracy comes from *how many* tests are ordered and from the
    HA reading them, not from *which* tests the DA chooses, so ordering the same number of tests at
    random gives nearly the same accuracy. (Supported if "DA's tests minus random tests" lies within
    ±5 points.) Motivated by LDTL, where a random planner with a strong diagnoser beat LA-CDM.
  - **Setup:** the baseline HA kept; only the tests change.
  - With the DA's tests: **87.1%**; with random tests of the same number: 64.6%. **+22.5 points**
    [+16.7, +28.3], McNemar p < 0.001; attempt 3 replicated it (+9.6 [+4.6, +14.6]).
  - All tests: 86.2% at about 3× the cost.
  - **Verdict: rejected.** The DA picks good tests. The ceiling is the HA.
- **H2: is a separately fine-tuned HA a better diagnoser?** (`docs/HYPOTHESIS_H2.md`)
  - **Hypothesis:** an HA with its own LoRA adapter, trained alone by supervised fine-tuning on full
    and partial patient records and then frozen, diagnoses better than the HA inside the LA-CDM
    shared adapter, given exactly the same test results.
  - Results, each HA alone on identical records (separately fine-tuned **vs** baseline HA, then the difference):
  - **History only (no tests): 78.3% vs 63.3%, +15.0 points** [+8.7, +21.3].
  - **Random tests (same number as the baseline DA ordered): 80.8% vs 64.6%, +16.2** [+10.0, +22.1].
  - The baseline DA's tests: 88.8% vs 87.9%, +0.9 (not significant).
  - All tests: 90.0% vs 87.9%, +2.1 [−2.1, +6.2], not significant.
  - ECE (all tests): 4.5% vs 5.6%.
  - A pre-registered stability check failed: two seeds differ by 3.7 points on all tests (p = 0.022).
  - **Verdict: supported for partial records** (no tests, random tests); no detectable difference
    with the DA's tests or with all tests. A much better diagnoser from partial records.
- **Step 2: does the better HA make the existing system better?** (baseline DA + separately fine-tuned
  HA, no retraining; `docs/STEP2_COMBINED.md`) vs baseline:
  - DA accuracy **+0.0** [−3.8, +3.7]; HA final hypothesis +2.1 [−1.7, +5.8]; cost +$27 [−30, +91].
    None significant.
  - Calibration much better: ECE 14.8% → 5.2%, AUROC 0.750 → 0.936.
  - **Answer: no.** A better HA alone doesn't make the system more accurate.
- **H3: does a DA trained against a fixed, well-calibrated HA do better?** (`docs/HYPOTHESIS_H3.md`)
  - **Hypothesis:** training the DA against a fixed, well-calibrated HA gives a better DA than training
    it together with the HA in one shared adapter. (An arm is supported if the 95% CI of its accuracy
    gain is entirely above 0.) Two arms separate the effect of the HA from that of the reward:
    **H3a** changes only the HA; **H3b** also adds a reward for raising the HA's belief in the right disease.
- **H3a** (a new DA trained against the frozen separately fine-tuned HA, original reward; step 700 chosen):
  - Test **85.8%**, HA final 88.3%, 1.27 tests, **$1,025**.
  - vs step 2: accuracy +0.4 [−2.5, +3.3] (p = 1.00), **cost −$260** [−348, −182] (p < 0.001).
  - **vs baseline directly (A5): accuracy 85.8% vs 85.4%, +0.4 [−3.8, +4.6], not significant;
    cost $1,025 vs $1,259, −$234 [−305, −170], Holm p = 0.003.** On external data it was also
    significantly cheaper (below).
  - **Verdict: not supported on accuracy** (no detectable gain), but about 19% cheaper than the
    baseline at the same accuracy: the best accuracy–cost trade-off.
- **H3b** (H3a plus a reward for raising the HA's belief; step 700):
  - 74.6%, $536, 2.10 tests.
  - vs step 2 (85.4%): **−10.8 points** [−16.7, −5.4]; vs H3a (85.8%): −11.2 [−16.2, −6.2];
    vs baseline (85.4%, A5): −10.8 [−16.7, −5.0], Holm p = 0.004. All p < 0.001 before correction.
  - It nearly stopped ordering CT (1.7% vs 66.7%).
  - **Verdict: rejected (worse).** That reward is gamed with cheap, uninformative tests.
- **H4: does a contrastive (CLM) HA that learns alongside the DA help?** (`docs/HYPOTHESIS_H4.md`)
  - **Hypothesis:** a contrastive HA (a frozen Llama embeds the patient state; two small trained heads
    match it to the diseases) diagnoses at least as well as the separately fine-tuned HA (**H4a**,
    non-inferior if the CI's lower bound is above −3 points), and a new DA trained while that HA keeps
    learning beats one trained against a frozen copy (**H4c**, CI above 0). **H4b** (the baseline DA
    with the CLM HA) is informative only.
- **H4a, the CLM HA alone** (frozen Llama + separately fine-tuned adapter + contrastive heads):
  - Baseline DA's records: **89.2%** vs the separately fine-tuned HA's 88.8%: +0.4 [−1.3, +2.1],
    **non-inferior** (margin −3). vs the baseline HA: +1.3 [−2.5, +5.0], p = 0.66.
  - ECE 6.3% vs 4.6%.
  - Accuracy mostly **inherited** from the separately fine-tuned adapter: on plain Llama the CLM HA
    reached 85.4%.
  - **Verdict: supported (non-inferior),** but not better.
- **H4b** (baseline DA + CLM HA, no retraining) vs baseline:
  - **82.9% vs 85.4%:** −2.5 [−6.2, +1.2], p = 0.31; cost $1,235 vs $1,259, not significant.
    Also −2.5 vs step 2 (p = 0.15).
  - CLM confidence much better than the baseline HA's (AUROC 0.915 vs 0.750).
  - **Verdict: informative only (no rule).** Swapping in the CLM HA without retraining neither
    helped nor clearly hurt.
- **H4c** (a new DA trained with the CLM HA, 700 steps):
  - **Joint** (heads learn every step; step 600): **84.2%**, HA final 87.5%, $1,189.
  - **Frozen** (heads fixed; step 400): **82.1%**, $1,434.
  - Joint − frozen **+2.1** [−2.5, +6.7], p = 0.47: **no detectable gain** from joint learning. Joint
    was cheaper (−$245, p < 0.001), but the two arms were tested at different steps.
  - Joint vs H3a: −1.7 [−5.4, +2.1], +$164 (p < 0.001).
  - **vs baseline (A5):** joint 84.2% vs 85.4%, −1.2 [−6.2, +4.2]; frozen 82.1% vs 85.4%, −3.3
    [−8.3, +1.7]. Neither significant. Frozen costs $175 more (p < 0.001); joint $70 less (p = 0.075).
  - Joint matches the paper's 81.3% class-mean accuracy at lower cost.
  - **Verdict: not supported.** Learning together gave no detectable gain over frozen heads.
- **External validation: do the systems hold up on patients outside MIMIC?** (Edward's 152 published
  case reports; each fixed system run once, nothing tuned; paired against the baseline; `edward/README.md`):
  - **Baseline 86.8%.**
  - **H3a 89.5%:** +2.6 [−3.3, +7.9], not significant; **−$298** [−401, −203], **p < 0.001**. The cost
    result replicates on new data.
  - **H4b 87.5%:** +0.7 vs the baseline [−4.6, +5.9], not significant.
  - **H4c joint 78.9%:** −7.9 [−15.1, −1.3], McNemar p = 0.050, Holm p = 0.15. A likely drop that isn't
    established; its HA dropped too.
  - The set is probably easier than MIMIC (radiology names the answer for 37% of patients), so the
    claim is "generalises at least as well", not "better".
  - **Answer: yes for the baseline, H3a and H4b;** H4c joint probably not (its HA dropped too).
- **A pattern across every system,** MIMIC and external:
  - The HA's final hypothesis is **as accurate as or more accurate than** the DA's diagnosis: 87–92% vs 79–90%.
  - The DA overrides a correct HA more often than it corrects a wrong one.
  - On external data, "always use the HA's answer" was 2.6–3.3 points better in every system. Each
    difference is small and not significant alone (for example 4 vs 0, p ≈ 0.13).
- **A1: would using the HA's final hypothesis as the diagnosis ("defer") beat the DA's own diagnosis?**
  (`docs/FINAL_ANALYSES.md`)
  - **Rule (pre-registered):** "defer" is supported for a system if it is ahead of the DA with
    Holm-corrected p < 0.05 (exact McNemar, 7 systems). Secondary: "fallback" (the HA only when the
    DA gave no diagnosis) and a confidence threshold chosen on validation.
  - "Defer" was **ahead of the DA in all 7 systems** (+1.7 to +6.7 points) and never behind:
  - baseline 85.4 → 87.1; step 2 85.4 → **89.2**; H3a 85.8 → 88.3; H3b 74.6 → 78.3; H4b 82.9 → 88.8;
    H4c joint 84.2 → 87.5; H4c frozen 82.1 → 88.8.
  - Significant after Holm only for **H4c frozen (+18/−2 patients, Holm p = 0.003)**; H4b was
    borderline (Holm p = 0.056).
  - A validation-chosen confidence threshold deferred almost always, so it added nothing beyond "defer".
  - **The weak DA (A4b; frozen arm at step 200):** DA 78.3%, but its HA's final hypothesis 89.2%,
    a 10.9-point gap. Even a weak DA gathers tests from which the HA reaches about 89%.
  - **Verdict: supported for 1 of 7 systems** (H4c frozen); the direction is the same in all 7. The
    system's last step, the DA's final decision, loses accuracy; the HA's answer is the better
    diagnosis in every system.
- **A2: can an ensemble of CLM heads give useful confidence bounds?** (Xuefeng's LCB/UCB idea)
  - **Question (descriptive, fixed in advance):** do bounds (mean ± 2 SD over 10 sets of heads) flag
    the HA's errors better than its plain confidence, and does "get more tests when not decisive" help?
  - Ensembling keeps accuracy (89.2% vs 88.8%) and **improves calibration** on every record set
    (baseline DA's records: ECE 5.4% vs 7.0%).
  - The bounds split records cleanly: "decisive" ones 93.7% correct, "non-decisive" ones 36.8%.
    But they flag errors **no better than the plain confidence** (AUROC 0.936 vs 0.933, n.s.).
  - "Get all tests when not decisive" (offline sketch): 89.2% → 90.0% (n.s.) for +$235 per case.
    The HA's remaining errors are not fixed by more tests (all tests: 90.4% at $4,082).
  - **Answer:** better calibration, and a clean "unsure" flag, but **no better than plain confidence**,
    and testing more barely helps.
- **A3: does averaging HAs beat the best single HA?**
  - **Rule (pre-registered):** four fixed equal-weight averages vs the separately fine-tuned HA on the
    baseline DA's records, exact McNemar with Holm.
  - **No combination beat the separately fine-tuned HA** on any record set (on the baseline DA's
    records, best 89.6% vs 88.8%, n.s.). Averaging it with the baseline HA gave the best calibration
    (ECE 1.9% vs 3.5%).
  - **Verdict: no accuracy gain.**
- **A4a: how much do the DAs rely on the HA?** (the HA still computed from the DA's tests, but not
  shown to the DA; descriptive, compared paired with the same DA with the HA shown):
  - Baseline DA: **85.4% → 59.2%** (−26.2 [−32.9, −20.0], p < 0.001), with 25% of patients undiagnosed.
    H3a's DA: **85.8% → 73.3%** (−12.5 [−17.5, −7.1], p < 0.001).
  - But the HA's answer from those same tests stayed at **89.6% / 87.5%**, unchanged.
  - **The DAs rely on the HA to diagnose, not to choose tests.** The HA's value is its diagnosis.
    (Caveat: these DAs were trained with the HA, so this measures reliance, not a DA trained without one.)
- **A6: is "H3a + defer" more accurate than the baseline?** (H3a's DA chooses the tests; its frozen
  separately fine-tuned HA's final hypothesis is the diagnosis; both parts fixed before this test)
  - **Rule (pre-registered):** better if the 95% CI of the accuracy difference vs the baseline is
    entirely above 0 (MIMIC, primary).
  - MIMIC: **88.3% vs 85.4%, +2.9 [−1.7, +7.5]** (+20/−13 patients), p = 0.30. External: 92.1% vs
    86.8%, +5.3 [0.0, +11.2], p = 0.12.
  - **Verdict: not better by the rule** (the CI includes 0), but leaning positive on both data sets, at
    **$1,025 vs $1,259** (−$234, significant). The strongest system we have: at least as accurate as
    the paper's method and about 19% cheaper.
- **A5: is any system more accurate than the baseline?** (every system vs the baseline on MIMIC,
  paired, Holm over 6; descriptive)
  - **Answer: no.** Only H3b is less accurate (−10.8, significant). H3a is the only one significantly
    cheaper (−$234).
- **The resume bug** (found during H4): restarting a two-adapter run silently reset the DA to untrained.
  - It **explains H3's late "instability"**, correcting Week 8.
  - No reported result is affected: every chosen checkpoint was saved before any restart.
- **Training longer: does training on (nearly) all patients help?** (exploratory, decided after the
  700-step results; both H4c arms extended to 1,900 steps; `docs/HYPOTHESIS_H4.md`). **Answer: no.**
  Every long run converged on spending as little as possible:
  - Validation rose from 70.0% (best within 700 steps) to **76.4% at step 1,100**.
  - **On test, step 1,100 scored 78.8% while ordering no tests at all ($0 per case).** The DA had
    learned to diagnose from the history alone, trading accuracy for zero cost: −7.1 vs H3a (Holm
    p = 0.048), −6.7 vs the baseline (p = 0.052). **Training longer did not help; it drifted to a
    degenerate zero-test policy** that choosing on validation accuracy alone did not catch.
  - **The joint arm drifted the same way:** from step 1,200 on, 0.04–0.17 tests per patient, while
    validation accuracy rose to 73–75%. **H3c was starting to drift by step 700** (0.33 tests). With this
    reward, longer training reliably learns to skip tests, and accuracy-only validation rewards it,
    likely because shorter episodes leave fewer chances for format errors.
  - **Joint at step 1,000** (the best step with ≥ 0.5 tests, exploratory): **77.5% with 1.52 tests but
    $223 per case**. It switched to cheap, uninformative tests, so the test-count guard was gamed.
    −8.3 vs H3a, −7.9 vs baseline (both significant after Holm). **Longer training converges on minimal
    spending, either no tests or cheap ones.**
  - The joint arm's accidental repeat of steps 100–700 differed from the original by up to 10.7
    points at the same step: direct evidence of **run-to-run noise**.
- **H3c: does training the DA to defer beat deferring afterwards?** (`docs/HYPOTHESIS_H3C.md`)
  - **Hypothesis:** a new DA trained against the frozen separately fine-tuned HA, where the HA's hypothesis
    is always recorded as the diagnosis (the DA only chooses tests and when to stop), beats "H3a +
    defer" (the same HA, deferral applied only after training). Supported if the CI is above 0.
  - Step 500 chosen on validation (70.6%, 1.63 tests).
  - **Test: 83.8%**, 1.67 tests, $1,035.
  - **vs H3a + defer (88.3%, primary): −4.6 [−7.5, −1.7], +1/−12 patients, p = 0.003: worse.** vs
    baseline −1.7 and vs H3a −2.1 (both n.s.).
  - **Verdict: rejected (worse).** Training the DA with deferral built in was worse than training it to
    diagnose and deferring afterwards. Single run; one plausible reason is a weaker learning signal
    when its own diagnosis does not count.
- **Why longer training skips tests (the reward):** a correct diagnosis earns +1.0, while a CT costs
  −0.128 and an ultrasound −0.126. The separately fine-tuned HA is about 78% right from the history alone
  and about 88% with tests, so +10 points of accuracy cost about one CT, and spending nothing scores at
  least as well (frozen step 1,100's 78.8% at $0 beats H3a's 85.8% at $1,025 in reward). **A better HA
  made tests less valuable to a cost-sensitive DA.**
- **A7: how good is a DA trained without any HA?** (`docs/ABLATION_A7_SOLO_DA.md`; exploratory, 700 steps)
  - **Rule (fixed before results):** a new DA that never sees a hypothesis (the frozen HA is computed silently,
    for measurement only), compared with H3a at the same budget. "The HA helps the DA *learn*" if H3a minus
    solo has a 95% CI above 0.
  - Step 200 chosen on validation (61.0%; the curve plateaued at 58–61%).
  - **Test: 70.4%**, 2.13 tests, $1,006. vs H3a **−15.4 [−21.3, −9.6]** (+10/−47, p < 0.001); vs baseline
    −15.0 (p < 0.001). Same cost as H3a, $253 cheaper than the baseline.
  - The silent HA's answer from the solo DA's tests: 83.3%, vs 88.3% from H3a's (−5.0 [−8.3, −2.1], Holm
    p = 0.008) and 87.1% from the baseline's (−3.7, n.s.).
  - **Verdict: supported.** The HA's hypotheses matter *during training*: a DA trained alone diagnoses 15 points
    worse and chooses somewhat less useful tests. It does no better than H3a's DA with the HA hidden (A4a,
    73.3%). Single run.
- **H3d: does a lower test-cost weight buy accuracy?** (`docs/HYPOTHESIS_H3D.md`)
  - **Hypothesis:** H3a with the **test-cost weight halved** (a CT then costs about 6 accuracy points of
    reward instead of 13) is more accurate than H3a. Supported if the CI is above 0.
  - Base design **plain** (H3a), because H3c scored below 88.3%. Step 700 chosen on validation.
  - **Test: 75.4%, 2.06 tests, $467.** vs H3a **−10.4 [−15.4, −5.4]** (+7/−32, p < 0.001); vs baseline
    −10.0 (p = 0.002); vs H3a + defer −12.9.
  - It ordered **no CT at all** and almost no ultrasound: blood count 96%, metabolic panel 49%,
    radiograph 37%. The same cheap-test strategy as H3b.
  - The HA's final hypothesis from H3d's tests: **76.7%** [70.9, 81.6] (H3a's: 88.3%). The cheap tests starve
    the HA too, so the loss is in the search, not the DA ignoring the HA.
  - **Verdict: rejected, in the opposite direction.** A cheaper CT did not make the DA use it, so "the cost
    weight makes tests not worth it" is incomplete. GRPO (one patient, 4 rollouts per step) appears to
    lock into whichever test strategy it finds early; H3a found CT, H3b and H3d did not. Single run each.

## Where the details are

| Topic | Document |
|---|---|
| H1–H4 plans, rules, full results | `docs/HYPOTHESIS_H1.md` … `docs/HYPOTHESIS_H4.md`, `docs/STEP2_COMBINED.md` |
| H3c (DA trained to defer), H3d (cost weight halved) | `docs/HYPOTHESIS_H3C.md`, `docs/HYPOTHESIS_H3D.md` |
| Final analyses A1–A5 | `docs/FINAL_ANALYSES.md` |
| External validation | `edward/README.md` |
| Ideas not yet run | `docs/NEXT_EXPERIMENTS.md` |
| Weekly reports | `weekly_reports/week_7` … `week_9` |
