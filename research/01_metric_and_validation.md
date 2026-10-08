# 01 — Metric and Validation Strategy

## ✅ RESOLVED 2026-10-01 — the metric is ROC AUC

Read directly off the competition's Evaluation tab (browser-rendered, primary source):

> "Submissions are evaluated on **area under the ROC curve** between the predicted
> probability and the observed target."

Submission format, verbatim: `id,satisfaction`, one probability per test `id`, header
included. Competition tags include `Roc Auc Score`. Deadline **2026-10-31 11:59 PM UTC**.

**Consequences for this repo, in priority order:**

1. **Calibration work is off the critical path.** Isotonic, Platt, and shrinkage-toward-
   the-prior (Knob 1 below, Model 6 Step 5) cannot change AUC at all — any monotone
   transform leaves it identical. They stay documented because they are the fallback if
   the metric were log loss, but do not spend Kaggle time on them.
2. **Blend in rank space** (Model 6 Step 3) is now the primary submission, not a
   conditional branch. Probability-space blending remains worth computing as the
   comparison arm.
3. **Keep tuning on log loss anyway.** It is the more sensitive *per-fold* signal, it is
   monotone with what we care about in practice, and every notebook already reports AUC
   beside it. Switching the early-stopping metric would invalidate the measured
   0.958666 reference. The 50/50 rank/probability compromise in Step 3 is superseded —
   it existed only to hedge an unconfirmed metric.

Everything below this section is the reasoning that was written *before* the metric was
confirmed. It is kept intact, including the dead ends, because it explains why the plans
are shaped the way they are.

### The original uncertainty (now closed)

I could not verify the evaluation metric from an authoritative source.

- Kaggle's competition pages are JavaScript-rendered, so fetching them returns only the page title.
- Web search returned confident-sounding answers ("ROC AUC") that I could not corroborate against any primary source. I am treating that as **unverified**.

### What the data *does* tell us

`sample_submission.csv` ships this value for every row:

```
0.44357272006117476
```

That is **exactly** the train target mean (0.44357272006117476, to 16 digits). Two conclusions follow, and they are solid:

1. **We submit probabilities, not hard labels.** Kaggle's starter submissions for log-loss competitions ship the prior; for accuracy competitions they ship a constant 0 or 1.
2. **The metric is AUC or log loss.** Accuracy is ruled out.

So the real question is **which one**, and it is not cosmetic:

| | ROC AUC | Log Loss |
|---|---|---|
| What it measures | Ranking quality only | Probability accuracy |
| Calibration | **Irrelevant** — any monotone transform of the ranking scores identically | **Directly punished** |
| Confident wrong prediction | Costs little | Costs a lot |
| Effect on blending | Very forgiving — rank-average works | Must blend *calibrated* probabilities |
| Sensitivity to the `0`-artifact | Lower | Higher |

**How to resolve it (2 minutes):** open the competition's *Evaluation* tab, or the sidebar on any submission. If the page says `roc_auc_score` → Plan A. If `logloss` → Plan B.

### The safe path: optimise both, report both

Every model plan here tracks **all three** of accuracy, AUC, and log loss, and every plan is written so that switching metrics requires no refactor. The differences are confined to two knobs:

- **Knob 1 — calibration.** Only relevant if the answer is log loss. See the calibration section below.
- **Knob 2 — blend weights.** If AUC: optimise weights on *rank-averaged* predictions. If log loss: optimise weights on raw probabilities, and verify the blend does not degrade calibration.

If the metric turns out to be AUC, the `0`-artifact and calibration work in the MLP plan drops in priority but costs nothing, since it's already planned.

## Validation design

**Stratified 5-fold K-fold, shuffled, fixed seed (42).** Justified by Finding 3 in [00_dataset_analysis.md](00_dataset_analysis.md): train and test are statistically identical on every one of 17 numeric columns (all KS p > 0.08) and all 4 categoricals. There is no shift to correct for, so a random stratified split is an unbiased estimate of leaderboard performance.

**What we do not need:**
- Adversarial validation (no shift to detect)
- Grouped/stratified-by-id folds (`id` carries no signal)
- Time-series splits (no temporal field)
- Deduplication before splitting (zero duplicates confirmed)

**What we do need:**

| Requirement | Reason |
|---|---|
| Fixed seed, and re-run with 2–3 seeds for any decision worth trusting | One-seed differences below ~0.001 are noise on 700k rows |
| **Out-of-fold predictions saved to disk, always** | Required for stacking (Model 6) and blend-weight optimisation |
| Per-fold std reported alongside the mean | Fold variance is our error bar; a 0.0003 gain inside ±0.001 is not a gain |
| Identical fold assignment across all models | Otherwise blend weights are fitted on mismatched OOF and leak |

**Leakage guard:** a model must never see the validation fold during fitting — including target encoding, imputation statistics, or scaler fits. The MLP is the risk case: scaling and target encoding must be fit *inside* the fold loop, not before. This is called out explicitly in [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md).

## Accuracy vs the real metric — a warning

`accuracy` alone is a **misleading** progress signal on this dataset. With 700k rows, accuracy moves in ~0.0002 increments and saturates; it also hides badly-calibrated models that AUC would punish. Log loss is far more sensitive and is the better internal compass regardless of the official metric. Treat accuracy as a sanity check, log loss as the working metric.

**Standard deviation reference:** expect fold-to-fold accuracy σ of roughly 0.0005–0.001. Anything smaller than 2σ is not a real improvement.

## Calibration (only if the metric is log loss)

Probability quality matters directly. Three tools, in order of effort:

1. **Blend weights optimised on OOF log loss** rather than a hand-picked 0.5/0.5. Cheap, and usually worth a surprising amount.
2. **Per-model isotonic or Platt scaling** fit on OOF, applied to test. Corrects overconfident boosting models.
3. **Shrinkage toward the prior** — move predictions a fixed fraction toward 0.4436. This is a one-parameter fix for exactly the failure log loss punishes, and its strength is tuned on OOF. If a model is well-calibrated, optimal shrinkage is 0 and we simply detect that.

Avoid isotonic *within* the fold loop — it needs honest held-out data to fit, so it belongs on the OOF matrix, fit once, never on training-fold predictions.

## Experiment tracking

Log one row per run to `results/experiments.csv`:

```
experiment, date, accuracy, log_loss, auc, accuracy_std, notes
```

Rules:
- One row per *configuration*, re-running the same config adds a row rather than overwriting.
- `notes` records the seed set, so a lucky seed is visible later.
- Compare only against runs with the same fold count and seed set.

## Threshold tuning — only if the metric is accuracy

Not applicable as established above, and recorded here so the temptation is documented. If the metric were accuracy, the optimal cut would be tuned on OOF (it sits near 0.5 but need not be, given a 44/56 split) rather than hardcoded.
