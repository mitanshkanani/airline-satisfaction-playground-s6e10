# Month Roadmap

Sequencing for ~4 weeks. Each week has a definition of done that is *verifiable*, not a vibe.

## The one decision that gates everything — ✅ ANSWERED 2026-10-01

**The metric is ROC AUC**, read off the competition's Evaluation tab: *"Submissions are
evaluated on area under the ROC curve between the predicted probability and the observed
target."* Deadline 2026-10-31 11:59 PM UTC. Full consequences in
[01_metric_and_validation.md](01_metric_and_validation.md).

Practical effect on the plan: calibration (Week 4 Step 5) drops off the critical path,
and Week 4 Step 3 rank-averaging becomes the primary submission rather than a conditional
branch. Everything else runs as written.

## Guiding principles for the whole month

1. **Every run goes through one CV harness.** Same folds, same seed. A number from a different harness is not comparable and is worthless.
2. **A gain must exceed 2× the fold std (~0.001) to be real.** Below that, it is noise on 700k rows.
3. **Re-run any decision worth trusting across 2–3 seeds** before believing it.
4. **Save OOF predictions from day one.** Retrofitting them means re-running everything.
5. **Log every run** to `results/experiments.csv`, including the failures. The negative results are what stop us re-running the same dead end in week 4.

---

## Week 1 — Foundations and the reference number

**Goal:** a trustworthy number to beat, and the data insights already banked.

- [x] Confirm the evaluation metric — ✅ **ROC AUC**, 2026-10-01
- [ ] Build the data loader with the assertions from [model_1_preprocessing_plan.md](model_1_preprocessing_plan.md) — row counts, positive rate, zero-rating counts, train/test column parity
- [ ] Build the CV harness: stratified 5-fold, seed 42, saves OOF
- [ ] **Model 1a: LightGBM on the 21 raw features.** Just get a number. This is the control for everything that follows.
- [ ] **Model 1b: LightGBM + Group A/B/C features.** The first real comparison.
- [ ] Ablate the feature groups — which of A (digital zeros), B (aggregates), C (distance/age) actually earn their place?
- [ ] Commit the harness. Everything builds on it.

**Done when:** two comparable numbers exist, OOF files are on disk, and the feature ablation is written up.

**Realistic outcome:** ~~LightGBM lands ~0.93 AUC. Feature engineering adds a
little.~~ **Measured: 0.958666 AUC / 0.227400 logloss** — far above the estimate.
The data is more separable than the marginal correlations suggested. See
[BENCHMARKS.md](BENCHMARKS.md).

## Week 2 — The tree family

**Goal:** three strong, tuned, decorrelated boosters.

- [x] **Model 1:** LightGBM — ✅ **0.958666** measured. Staged tuning *not* worth it: fold σ ≈ 0.0007 and the defaults already sit there, so no setting clears the 0.0015 decision threshold.
  - **2026-10-01 update:** the **notebook itself** has now been executed end to end (it
    previously crashed in the feature-matrix cell and had never run). Measured **0.958954**,
    +0.00029 over the script baseline — inside noise, so the "staged tuning not worth it"
    conclusion is now confirmed by the artifact that runs on Kaggle, not just asserted.
    Details and the corrected runtime/importance claims in [BENCHMARKS.md](BENCHMARKS.md).
- [x] **Model 2:** CatBoost, including `max_ctr_complexity` — ✅ **0.958464 measured on
  the notebook itself, GPU, 447s** (2026-10-01). The earlier "local benchmark timed out at
  30 min" was not a slow model — the notebook inferred its device from
  `torch.cuda.is_available()`, so with torch absent it silently ran CPU. Fixed with a
  CatBoost GPU probe. **`max_ctr_complexity=3` did not buy decorrelation: Pearson with
  LightGBM is 0.99778, the highest redundancy measured so far, and the best blend gain is
  +0.000116 — 8% of the decision threshold.** The plan's expectation that CatBoost's
  "errors will differ most usefully from LightGBM's" is refuted.
- [x] **Model 3:** XGBoost — ✅ **0.958362** measured, only 0.0003 behind LightGBM.
- [ ] Record the **OOF correlation matrix** — needed for Week 4. Model 6 computes it.
- [ ] Multi-seed confirmation of the best two

**Done when:** all three measured, OOF saved, correlation matrix computed.

**Watch for — this already happened.** The three landed within 0.0003 of each
other, not the ~0.001 predicted. Combined with ExtraTrees at 0.9937 correlation,
the prior for the tree blend is now **~0 gain**. The ensemble's value has to
come from Model 4. Do not spend Kaggle hours tuning Models 2 and 3 in the hope
of a better blend member — measure the correlation first, then decide.

## Week 3 — Diversity and the neural net

**Goal:** models that fail *differently*.

- [x] **Model 4 preprocessing first** — [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md). ✅ Built and validated: 128 float32 cols, 0 NaN, 0 inf, fold-scoped scaler verified.
- [x] **Logistic regression on the preprocessed features.** ✅ **0.949269** — *not* the ~0.85 predicted, and that is the useful result: it proves the encoding is sound. See [BENCHMARKS.md](BENCHMARKS.md).
- [ ] **Model 4:** the MLP. **Go/no-go bar: must clear 0.947 AUC on the same fold.** A NumPy-fallback probe scored 0.9553 (2 folds × 1 epoch), so the bar is cleared in principle — but the **torch** path has never been executed.
- [x] **Model 5:** ExtraTrees — ✅ 0.955556, but **0.9937 correlated** with LightGBM and its optimal blend weight is **0.00**. Measured, not assumed. Do not re-tune it.
- [ ] Recompute correlations. **The question this week answers: is the MLP meaningfully decorrelated from LightGBM?**

**Done when:** MLP beats logistic regression on a real torch run, and its
correlation with LightGBM is below ~0.95.

**If the MLP is 0.97+ correlated with LightGBM:** stop and re-read the preprocessing plan. The diversity thesis failed, and the week's work needs redoing before Week 4. Better to catch it here.

## Week 4 — Ensemble and submission

**Goal:** the blend, and a verified submission.

- [ ] **Model 6 Step 1:** full diagnostics — per-model OOF metrics, correlation matrix, disagreement analysis
- [ ] **Step 2:** optimal weighted average, weights fitted on OOF
- [ ] **Step 3:** rank-averaging if the metric is AUC
- [ ] **Step 4:** one stacking attempt, honestly cross-validated — and only if Step 2 shows headroom
- [ ] **Step 5:** calibration if the metric is log loss
- [ ] **Step 6:** multi-seed averaging for the MLP
- [ ] Write the submission, record the exact blend weights
- [ ] **Submit and check the leaderboard.** Compare against the CV estimate — this is the real validation of the whole harness

**Done when:** a submission is scored, and the leaderboard result is consistent with the CV estimate.

**Critical check:** if the leaderboard score is materially worse than CV, the harness has a leak or a train/serve mismatch. Debug that *before* submitting again — it invalidates every number in the repo.

---

## Fallback if progress stalls

- Behind on tuning → the ensemble and submission are worth more than another tree iteration. **Always be able to submit.**
- Behind on the MLP → ExtraTrees is a 15-minute substitute for blend diversity. It is weaker but it is cheap, and positive blend contribution is the bar.
- Leaderboard not moving → verify the CV harness before assuming the models are wrong. A silently broken harness is the most common cause.

## Anti-goals

Explicitly *not* worth doing this month:

- Chasing `id`-based leakage — there is none (measured corr 0.0001)
- Adversarial validation or distribution-shift handling — train and test are identical (KS p > 0.08 on all 17 numeric columns)
- Kaggle "trick" datasets or external data merges — the data is synthetic; the original 103,440-row dataset is not embedded
- Deep hyperparameter search before the harness is trusted
- Ensembling before OOF correlation is measured
