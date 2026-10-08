# Model 2 — CatBoost

**Preprocessing need:** Light — same as LightGBM, plus a `cat_features` index. See [model_1_preprocessing_plan.md](model_1_preprocessing_plan.md); it applies almost unchanged.

**Priority:** high. ~~Likely the strongest single model, and the one whose errors will
differ most usefully from LightGBM's.~~

> **⚠️ Measured 2026-10-01 — both halves of that prediction are wrong.**
> The notebook ran end to end on GPU in 447s: **OOF AUC 0.958464** vs LightGBM's
> 0.958954 (−0.0005, inside 1× fold σ — parity, not strength), and **Pearson correlation
> with LightGBM 0.99778 / error correlation 0.99101** — the *most* redundant model
> measured, not the least. Best achievable blend gain over LightGBM alone: **+0.000116**,
> which is 8% of the 0.0015 decision threshold. `max_ctr_complexity=3` did not create the
> decorrelation this plan expected from it. Full numbers in
> [BENCHMARKS.md](BENCHMARKS.md#model-2--catboost-notebook-executed-end-to-end-on-gpu-2026-10-01).
>
> **What this changes:** do not run a Kaggle tuning sweep on Model 2 hoping for a better
> blend member. It is worth running on Kaggle only as insurance against LightGBM having a
> bad day, and as a producer of `oof_catboost.npy` so Model 6 can *report* the redundancy
> rather than assume it.

## Why CatBoost is a strong fit here

- **Ordered target statistics** handle the 4 categoricals without one-hot, and CatBoost's ordered encoding is less prone to target leakage than manual target encoding.
- **`Class` is genuinely ordinal-ish** (Eco → Eco Plus → Business, label rate 0.168 → 0.242 → 0.725) while `Type of Travel` and `Customer Type` are binary. CatBoost's categorical handling suits mixed cases like this.
- **Symmetric trees** grow one feature per level. This is *shallower and less overfit-prone* than LightGBM's leaf-wise growth — a useful counterweight given 700k rows and no leakage to stop it.
- The `Class × Type of Travel` interaction (0.095 → 0.732 across cells) is exactly the kind of thing CatBoost's oblivious trees capture cleanly.

**The main risk:** oblivious trees are axis-aligned and can't carve diagonal boundaries. If the distance×travel interaction matters a lot, CatBoost may underperform LightGBM. Measure it — that's the point of running both.

## Setup

- **Categoricals:** pass the 4 columns by index via `cat_features`. CatBoost needs them as `str`, **not** pandas `category` — convert dtype first. Strings must not contain float-style NaN.
- **Missing:** fill the 292 NaN delays with a sentinel. CatBoost's `nan_mode` options are limited compared to LightGBM; `-1` is the conventional choice and is safely outside the delay range (0–491).
- **Rating zeros:** NaN-ify as in Model 1 (step 3). CatBoost handles NaN natively, so this works cleanly. Add `n_zero_digital`.
- **`id`:** dropped.

## Validation

Identical to Model 1 — same stratified 5-fold, **same fold assignment**, seed 42. Matching folds is not optional: Model 6 blends these OOF vectors, and mismatched folds would make the blend weights fit on inconsistent data.

Early stopping on the fold's validation set, `eval_metric='Logloss'`, ~200 rounds. Save OOF.

**Categorical feature count:** CatBoost's default `max_ctr_complexity=1` on GPU differs from CPU. Set it explicitly (start at 3) so runs are reproducible and don't silently change behaviour when moved to GPU.

## Parameters — staged

**Stage 1 — defaults.**
```
iterations=2000, learning_rate=0.05, depth=6,
l2_leaf_reg=3.0, random_strength=1.0,
bagging_temperature=1.0, loss_function='Logloss'
```

**Stage 2 — depth.** The highest-leverage CatBoost parameter. 6 → 7 → 8. Depth 8 on 700k rows is usually still safe, but watch validation loss for the turn-up that signals overfitting. Beyond ~10, expect nothing.

**Stage 3 — regularisation.**
- `l2_leaf_reg` 3 → 10 → 30
- `random_strength` 0.5 → 1 → 3
- `bagging_temperature` 0.5 → 1 → 2 (higher = more randomness in the bootstrap)

**Stage 4 — `max_ctr_complexity`.** Controls categorical combination depth. 1 → 2 → 3. This is how CatBoost represents interactions among `Class`/`Type of Travel`/`Customer Type`. Given the measured 0.095–0.732 spread across those cells, raising it is well-motivated.

**Stage 5 — learning rate.** 0.03 with `iterations` 4000–6000.

## GPU

Worth it — a 5-fold run drops from minutes to well under a minute, which makes the staged search above practical. Note that `rsm` (colsample) is not supported on GPU, so if you move to GPU, drop `colsample_bytree` from the plan rather than assuming it carried over.

## Class imbalance

44.36% positive — mild. Do **not** set `auto_class_weights`; it distorts calibration and the metric rewards calibrated probabilities.

## Known weaknesses to carry into Model 6

- Oblique boundaries (see above) — the main one.
- Typically more correlated with LightGBM than a third family would be. Expect a modest blend gain, not a large one.
- Slower to tune than LightGBM; CPU runs are the bottleneck if staying off GPU.

## Success criteria

- Beats LightGBM, or matches it within 0.001 while producing *decorrelated* errors. Either outcome is useful; matching-with-decorrelation is arguably better for the blend.
- Beats its own no-feature-engineering version, confirming Group A/B/C carry weight.
- OOF saved and reproducible.

## Next

→ [model_3_xgboost_plan.md](model_3_xgboost_plan.md) (third tree family, for blend diversity) · [model_6_ensemble_plan.md](model_6_ensemble_plan.md) (where CatBoost's value actually gets cashed in)
