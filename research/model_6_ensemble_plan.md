# Model 6 — Ensemble / Stacking

**Preprocessing need:** None of its own. Consumes OOF predictions from Models 1–5.

**Priority:** **the highest of any plan in this repo.** On a clean dataset like this one — no leakage, no distribution shift, models landing within ~0.001 of each other — the blend is where the score comes from. Everything else exists to produce a good OOF vector to blend.

## Prerequisite

Do not start here until these exist in `/kaggle/working`, aligned to the same
row order. **These are the notebooks' real filenames**, verified against each
one's `np.save` calls — see [INTERFACE.md](INTERFACE.md):

```
oof_lgb.npy         test_lgb.npy          (Model 1)
oof_catboost.npy    test_catboost.npy     (Model 2)
oof_xgboost.npy     test_xgboost.npy      (Model 3)
oof_mlp.npy         test_mlp.npy          (Model 4)
oof_extratrees.npy  test_extratrees.npy   (Model 5)
y_train.npy                                (any one model)
fold_ids_*.npy                             (Model 3 — optional, verified if present)
```

**The alignment requirement is not optional.** All vectors must come from the
*same fold assignment* (seed 42, stratified 5-fold) and the *same* row order. If
fold boundaries differ, the OOF vectors are not comparable and the fitted blend
weights are meaningless — worse than no blend, because the errors look small and
are not.

Every model plan specifies seed 42 and identical fold logic for this reason. If
a model's folds were built differently, re-run it before blending rather than
working around it. **Model 6's cell 7 checks this itself** — it re-derives the
canonical split and compares it against any `fold_ids_*.npy` present, so a
mismatch is caught rather than silently blended.

Model 6 **trains nothing**. On Kaggle that means running it after Models 1–5
have populated `/kaggle/working` — via *Save Version* → *Save & Run All* with
the upstream notebooks' outputs committed, or by running all five in one
session. If fewer than two `oof_*.npy` files are found it stops with an explicit
error rather than blending one model and calling it an ensemble.

## Step 1 — Diagnose before blending

Never blend blind. First compute, on the OOF matrix:

1. **OOF AUC and log loss per model.** Confirms each model trained correctly.
2. **Pearson correlation between every pair of OOF vectors.** This is the single most informative table in the whole project.

Expected shape: the three boosters (LightGBM / CatBoost / XGBoost) highly correlated, ~0.95–0.99. The MLP lowest, ~0.90–0.95. ExtraTrees moderate.

**The diagnostic that matters:** if the MLP is 0.97+ correlated with LightGBM, its preprocessing work did not buy diversity and the plan's main premise failed — go back to [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md) before proceeding.

3. **Prediction disagreement.** Mean absolute difference between the best two models, and the target rate among rows where they disagree. Blends gain most where models disagree; if they agree everywhere there is nothing to gain.

## Step 2 — Weighted average (do this first)

Search non-negative weights summing to 1, minimising **OOF log loss** (or maximising OOF AUC, per the unresolved metric question in [01_metric_and_validation.md](01_metric_and_validation.md)).

- **Search:** coordinate descent or `scipy.optimize.minimize` with a simplex constraint. Cheap — seconds on 5 models.
- **Do not hand-pick weights.** 0.5/0.5 is almost never optimal, and the whole point is that the optimal weights encode each model's *measured* reliability.
- **Fit weights on OOF, apply to test.** The test predictions are the fold-averaged predictions from each model, already produced during CV.

**Expected gain:** +0.001–0.003 AUC over the best single model. Modest, and that is the honest expectation — a blend cannot exceed what its members know.

## Step 3 — Rank averaging (if the metric is AUC)

If the metric is **ROC AUC**, convert each model's test predictions to ranks and blend the *ranks*. AUC depends only on ordering, so this is a strictly more robust way to combine models with different calibration.

**Caveat:** rank averaging destroys calibration. If the metric turns out to be log loss, use this for ranking insight only and blend raw probabilities for the actual submission.

**Practical compromise that works for either metric:** ~~average the rank-blend and the
probability-blend 50/50~~ — **superseded.** The metric is confirmed ROC AUC, so rank space
is the submission and the hedge exists only to cover a case that no longer applies.
Probability space remains worth printing as the comparison arm. **Measured on the real
Model 1 + Model 4 OOF vectors: rank-space blending is not just unhelpful, it is
negative** — see [BENCHMARKS.md](BENCHMARKS.md).

## Step 4 — Stacking (second-level model)

With 5 models, a proper stacker has little room to work — it's close to saturated. Still worth one attempt:

- **Features:** the 5 OOF prediction columns. Optionally add a handful of the strongest raw features (from Model 1's importance ranking).
- **Model:** logistic regression, or LightGBM with heavy regularisation and few leaves.
- **⚠️ The classic stacking trap:** the level-2 model must be trained on OOF predictions but **evaluated with a second cross-validation loop** over the OOF matrix. Fitting a stacker on OOF and then evaluating it on that same OOF gives an optimistically biased score — the stacker overfits the very data used to score it. With 5 correlated inputs the overfitting is mild, but the bias is real and it will not show up as an error.

  Practically: split the OOF matrix into 5 folds, train the level-2 model on 4, predict the 5th. That estimate is the one to trust.

**Only pursue stacking if Step 2 leaves clear headroom** — i.e. the optimal weighted average is at a vertex (essentially one model) rather than spread across several. If weights come out near-uniform, the models are too correlated for a stacker to add anything, and a weighted average is the better, simpler answer.

## Step 5 — Calibration (**descoped 2026-10-01**)

The metric is confirmed **ROC AUC**, and AUC is invariant to any monotone transform, so
neither tool below can move the score. Kept for the record, not for execution:

1. **Shrinkage toward the prior:** `p' = 0.4436 + s × (p − 0.4436)`, with `s` tuned on OOF. If optimal `s ≈ 1`, no calibration is needed. If `s ≈ 0.9`, the blend was overconfident.
2. **Isotonic or Platt scaling** fit on the OOF matrix, applied to test. Fits once on OOF — never inside the fold loop, since it needs honest held-out data.

## Step 6 — Seed averaging

For the MLP (highest seed variance), average predictions across 2–3 seeds *before* blending. This reduces variance in the blend itself, and is more valuable than a fourth architecture.

For the boosters, multi-seed averaging is also worth it in the final run — cheap, and reliably worth ~0.0005.

## What "done" looks like for this model

- Optimal weights fitted on OOF, recorded in `results/experiments.csv` with the per-model correlation table.
- Blend beats the best single model on the honest (second-level-CV) estimate, by a margin exceeding 2× fold std.
- The gain holds across 2–3 seeds.
- Final test predictions written to `submissions/`, with the exact blend weights recorded in the file name or a sibling JSON, so the submission is reproducible.

## Honest expectation

**Measured baseline (2026-10-01).** LightGBM with Group A/B/C features, 5-fold seed 42, defaults:

| Metric | Value |
|---|---|
| **OOF AUC** | **0.958666** |
| OOF log loss | 0.227400 |
| OOF accuracy | 0.926234 |
| Per-fold AUC | 0.95863 / 0.95760 / 0.95940 / 0.95867 / 0.95909 |
| Runtime | 71s (local CPU, 5 folds) |

*This replaces an earlier estimate of 0.93–0.94, which was too pessimistic.* The
signal is more separable than the marginal correlations suggested — the
`Online boarding` × `Class` × `Type of Travel` structure in particular is very
clean once trees can carve it.

Revised targets from this measured anchor:

| Stage | Expected AUC | Expected gain |
|---|---|---|
| **Measured LightGBM baseline** | **0.9587** | — |
| + tuned LightGBM | 0.959–0.960 | +0.001–0.002, **unlikely** — see below |
| CatBoost / XGBoost | ≈ parity, heavily decorrelated only in principle | XGBoost measured **0.9584** (−0.0003) |
| MLP (standalone) | 0.947–0.955 | worse alone, by design |
| + ensemble | **0.959–0.961** | **+0.000 to +0.002** |

**Decision rule that follows from this:** the baseline is 0.9587 and fold σ is
~0.0007. A gain must exceed **0.0015** (2σ) to be real. Anything smaller is
noise. This is a high bar — most hand-built features will not clear it, and
that is expected.

## ⚠️ The optimistic blend target was revised downward (2026-10-01)

The table above originally promised **0.960–0.962** for the ensemble, on the
reasoning that "models landing within ~0.001 of each other" is exactly the
setup where blending pays. **The first half of that reasoning is measured; the
conclusion does not follow.**

| Model | AUC | vs LightGBM | Mean correlation with others |
|---|---|---|---|
| LightGBM | 0.958666 | — | — |
| XGBoost | 0.958362 | −0.0003 | *pending Model 6* |
| ExtraTrees | 0.955556 | −0.0031 | **0.9937 Pearson** |
| *LogReg on MLP features* | *0.949269* | *−0.0094* | — |

Two measured facts break the original argument:

1. **"Within 0.001 of each other" is not the same as "decorrelated."** ExtraTrees
   is 0.0031 behind LightGBM and 0.9937 correlated with it — its optimal blend
   weight measured **0.00**, with every non-zero weight degrading both metrics
   monotonically. Being *near* a model in accuracy says nothing about being
   *different* in errors. XGBoost at −0.0003 is very likely the same story.
2. **The blend's only real hope is the MLP**, and its standalone number is
   0.949 — 0.010 *below* LightGBM. A model that far behind contributes to a
   blend only if its errors are decorrelated, which is an empirical question
   Model 6 answers, not a planning assumption.

**So the realistic target is 0.959–0.961, and a genuine outcome is ~0 gain.**
The plan's job is to *measure and report* that, not to deliver a number by
construction. The notebook enforces this: it adopts optimised weights only when
a nested cross-validated score beats the equal-weight average by more than
0.0015, and it prints an explicit verdict when the blend fails to clear the bar.

This is not a pessimistic view — it is the measured one. Three of four measured
models sit inside 0.003 of each other on a dataset with a single dominant
learnable structure, and the fourth is a linear model. **On data like this,
there may be exactly one learnable ranking, and the honest submission is the
best single model.**

No trick is available on this dataset: no leakage (`id` corr 0.0001), no shift
(KS p > 0.08). Gains are incremental and come from honest modelling plus the
blend. If a plan claims a large jump, re-verify the validation before believing it.
