# Model 1 — LightGBM

**Preprocessing need:** Light. Native categorical support, native NaN handling. See [model_1_preprocessing_plan.md](model_1_preprocessing_plan.md) (short — mostly "drop `id`, NaN-ify the rating zeros").

**Priority:** the reference model. Every other plan is measured against this.

## Why LightGBM goes first

The data is shaped for it, per [00_dataset_analysis.md](00_dataset_analysis.md):
- Four **non-monotonic** features (`Gate location`, and the `0`-inversion on digital ratings) — a depth-wise tree handles this for free.
- Two **hard cliffs** (distance ≈ 1200, age > 65) — a tree places a single split.
- A genuine **interaction** (distance × travel type) — trees compose splits natively; no feature needed, though C3 still helps.
- 700k rows × 21 features — small enough for fast iteration, big enough that regularisation matters.

## Setup

- **Categoricals:** pass the 4 string columns as pandas `category` dtype. Do **not** ordinal-encode them — `Class` (Eco/Eco Plus/Business) is nominal, and forcing an order costs accuracy.
- **Missing:** 292 NaN in `Arrival Delay in Minutes`. Leave as NaN and set `use_missing=true` (default). No imputation.
- **Rating zeros:** replace 0 with NaN in the 13 rating columns (feature A1). Trees *can* learn the inversion, but stating it makes the first split available immediately. Add `n_zero_digital` (A2).
- **`id`:** dropped.

## Validation

Stratified 5-fold, shuffled, seed 42. Early stopping on each fold's validation set at **200 rounds**, monitoring **binary logloss** (more sensitive than accuracy; see [01_metric_and_validation.md](01_metric_and_validation.md)). Report mean ± std across folds, plus pooled OOF AUC and log loss.

**Save OOF predictions to disk.** Mandatory — Model 6 stacks on them.

## Parameters — staged

Do not jump to a big search. Each stage is a checkpoint; stop when gains fall under 2× fold std.

**Stage 1 — sane defaults, get a number.**
```
n_estimators=2000, learning_rate=0.05, num_leaves=31,
min_child_samples=50, subsample=0.9, subsample_freq=1,
colsample_bytree=0.9, reg_alpha=0.1, reg_lambda=1.0
```

**Stage 2 — capacity.** The dataset is large and clean, so it can support bigger trees than the defaults.
- `num_leaves`: 31 → 63 → 127
- `min_child_samples`: 50 → 100 → 200 (larger leaves need more data each)
- Watch for the tell: gains that rise on train but not on validation.

**Stage 3 — regularisation.** With no leakage and 700k rows, overfitting is the main risk.
- `reg_alpha` / `reg_lambda` around 0.1–10
- `colsample_bytree` 0.7–1.0
- `subsample` 0.7–1.0

**Stage 4 — learning rate schedule.** Drop to 0.02–0.03 with `n_estimators` raised to 4000–8000. On data this size the slower rate plus early stopping is usually worth a real, if modest, gain.

**Do not** tune on accuracy. Log loss is the working metric.

## Class imbalance

44.36% positive. Mild — do **not** use `scale_pos_weight`. It distorts calibration for no accuracy gain, and log loss/AUC would both suffer.

## Known weaknesses to carry into Model 6

- Learns axis-aligned splits only; the distance×travel interaction is a diagonal boundary it approximates with steps.
- Can slightly overfit `n_zero_digital`, which is close to a deterministic rule for its top bucket (94.4%).
- Highly correlated with XGBoost and CatBoost — which is exactly why the ensemble needs a *diverse* member, and why Models 4 and 5 exist.

## Success criteria

- Beats the majority-class and mean-prior baselines obviously (accuracy > 0.80).
- Improves measurably on the 21-raw-feature version, confirming Group A/B/C features carry weight.
- Produces OOF predictions saved and reproducible from a single seed.

## Next

→ [model_2_catboost_plan.md](model_2_catboost_plan.md) (likely the strongest single model — ordered boosting handles the categorical/interaction structure well)
