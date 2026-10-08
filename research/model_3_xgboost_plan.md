# Model 3 — XGBoost

**Preprocessing need:** Light. Same as Model 1, with one difference: no native categorical splitting, so encode the 4 categoricals numerically. See [model_1_preprocessing_plan.md](model_1_preprocessing_plan.md).

**Priority:** medium-high. Included primarily as a **third tree family for blend diversity**, not as a candidate to win outright.

## Why include it

XGBoost, LightGBM and CatBoost all descend from gradient-boosted trees and will be highly correlated. Running all three is still worth it, because:
- XGBoost's **level-wise** growth and different regularisation defaults produce a genuinely different bias/variance trade-off from LightGBM's leaf-wise growth.
- Three-model blends are more stable than two. With only ~0.001 between models, the blend *is* the win.
- It's a cheap, low-risk addition.

But be honest about the ceiling: expect XGBoost to land within ~0.001 of LightGBM, and expect its marginal contribution to the ensemble to be the smallest of the three.

## Setup

- **Categoricals:** XGBoost 2.x+ has `enable_categorical=True`, which works — but it behaves differently from LightGBM's and is a common source of subtle bugs. Two safe options:
  - **(a)** `enable_categorical=True` with pandas `category` dtype. Modern, but verify it produces the same result on a single fold before committing to a full run.
  - **(b)** Ordinal-encode the 4 categoricals as integers. `Class` → Eco=0, Eco Plus=1, Business=2 genuinely *is* ordinal, so this is defensible. Less defensible for `Gender`, where the ordering is arbitrary — a 1/50 effect, so it won't matter.
  
  Start with (b) for predictability, test (a) once out of curiosity.
- **Missing:** native NaN support. Leave the 292 alone.
- **Rating zeros:** NaN-ify, add `n_zero_digital` — same as every other tree plan.
- **`id`:** dropped.

## Validation

Same stratified 5-fold, **same fold assignment** as Models 1 and 2, seed 42. Early stopping on logloss, ~200 rounds. Save OOF.

## Parameters — staged

**Stage 1 — sane defaults for this dataset's size.**
```
n_estimators=2000, learning_rate=0.05, max_depth=6,
min_child_weight=1, subsample=0.9, colsample_bytree=0.9,
reg_alpha=0.1, reg_lambda=1.0, tree_method='hist'
```

**Stage 2 — capacity.** XGBoost is depth-wise, so `max_depth` is the analogue of `num_leaves`. 6 → 8 → 10. Note the parameterisation differs from LightGBM: `max_depth=6` is a *bigger* model than `num_leaves=31` in practice. Do not port settings across libraries.

**Stage 3 — regularisation.**
- `min_child_weight` 1 → 5 → 20
- `reg_alpha` / `reg_lambda` up to ~10
- `subsample` / `colsample_bytree` 0.7–1.0

**Stage 4 — `gamma`.** Minimum loss reduction to split. 0 → 0.1 → 1. Useful for pruning the many low-value splits this dataset generates.

**Stage 5 — learning rate.** 0.02–0.03 with `n_estimators` 4000–8000.

## A note on `tree_method`

On 700k × ~25 features, `hist` is dramatically faster than `exact` and the accuracy difference is negligible. Use `hist`. If GPU is available, `gpu_hist` (or `device='cuda'` in 3.x) is faster still — but check that results stay close to CPU, since GPU histogram construction uses a slightly different approximation.

## Class imbalance

Mild (44.36%). Do **not** set `scale_pos_weight` — same reasoning as the other tree plans; it wrecks calibration and the metric punishes miscalibration.

## Known weaknesses to carry into Model 6

- Most correlated with LightGBM of the three tree libraries. Expect the smallest blend weight.
- `hist` + level-wise growth means it will land close to LightGBM's prediction and add least marginal information.
- Its value is insurance: if LightGBM and CatBoost disagree on a slice, XGBoost is a tiebreaker.

## ⚠️ MEASURED RESULT (2026-10-01)

`max_depth=8, min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
learning_rate=0.05, n_estimators=3000`, early stopping 200, 5-fold, 1102s CPU.

| | AUC | Log loss |
|---|---|---|
| **XGBoost** | **0.958362** | **0.228160** |
| LightGBM | 0.958666 | 0.227400 |
| Gap | **−0.0003** | +0.0008 |

Per-fold AUC: 0.95842 / 0.95725 / 0.95928 / 0.95827 / 0.95860.
Best iterations 529–716 — `n_estimators=3000` was never binding, so a smaller
budget would give the same result in less time.

**The plan predicted "~0.001 behind LightGBM, smallest blend weight."** It came
in at 0.0003 behind — *closer* than predicted, so more redundant, not less. The
prediction about its role (insurance / tiebreaker) holds; the prediction about
its margin was optimistic.

The tuning stages below were **not** run — the defaults already landed inside
the noise band (fold σ ≈ 0.0007), so no setting in stages 2–5 was going to
clear the 0.0015 decision threshold. Tuning XGBoost harder is not where the
score is.

## Success criteria

- Within ~0.001 of LightGBM (being *worse* is acceptable; being wildly different would suggest a preprocessing bug).
- OOF correlation with Models 1 and 2 computed and recorded — this number determines its blend weight, so record it explicitly.
- OOF saved.

## Next

→ [model_4_mlp_plan.md](model_4_mlp_plan.md) — the genuinely *different* model family, and the one that will add real diversity to the blend. That is where the marginal ensemble value is.
