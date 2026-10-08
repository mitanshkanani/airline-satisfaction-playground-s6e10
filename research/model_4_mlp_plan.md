# Model 4 — Neural Network (MLP)

**Preprocessing need:** ⚠️ **Heavy — mandatory.** Read [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md) *before* writing any training code. The neural net is the one model on this dataset that will actively fail if fed the raw features, and the preprocessing plan is what stands between a 0.79 and a competitive score.

**Priority:** high — **not for standalone accuracy, but for blend diversity.** It is the only non-tree model in the plan set, and diversity is what the ensemble is bought with.

## Why an MLP is worth the effort

Trees and neural nets fail differently. Trees cut the feature space into axis-aligned boxes; an MLP learns smooth continuous interactions. On this dataset, that difference is real and specific:

- The **distance × travel-type** interaction is a diagonal boundary (personal travel is flat at ~0.10 across *all* distances; business travel climbs 0.449 → 0.780). A tree approximates this with a staircase; a linear layer represents it exactly.
- The **`n_zero_digital` rule** is close to a step function with a 94.4% top bucket — easy for a tree, but the *smooth* transition across buckets 0→4 is something a net approximates naturally.
- The **age cliff** (>65 → 0.097) is a discontinuity that a deep net with enough capacity can carve as a sharp boundary.

**The honest caveat:** an MLP on 21 tabular features with no leakage to exploit will probably *not* beat a well-tuned LightGBM on its own. Its value is entirely in the ensemble. Build it for the OOF vector, not for a leaderboard slot.

## ⚠️ The three things an MLP will get wrong by default

This is the crux of the preprocessing plan, summarised:

1. **The `0`-rating inversion.** Treating `0` as the worst possible value is *exactly backwards* for the all-zero segment, which is 94.4% satisfied. A linear layer will confidently learn the wrong thing. → one-hot encoding with a dedicated `0` level.
2. **Non-monotonicity.** `Gate location` goes 0.543 / 0.514 / 0.465 / 0.337 / 0.411 / 0.625 — rating 0 is *better* than 1–4. A single numeric input forces a monotone-ish response. → one-hot, or explicit spline/quadratic expansion.
3. **Scale.** `Flight Distance` spans 67–4983 and `Age` 7–85. Unscaled inputs with large magnitudes will stall or destabilise SGD. → standardise, inside the fold.

Miss these and the MLP will land *below* a logistic regression, and the temptation will be to "fix" it with more epochs. That won't help — the problem is the representation, not the capacity.

## Architecture

Start small; this dataset does not need a large network.

```
Input (≈55 features after preprocessing)
  → BatchNorm
  → Dense(256, ReLU)
  → Dropout(0.3)
  → Dense(64, ReLU)
  → Dropout(0.2)
  → Dense(1, sigmoid)
```

Adam, binary cross-entropy, batch size 512–2048. With 700k rows, a large batch trains fast and stably — start at 1024.

## Training

- **Same stratified 5-fold, same fold assignment as Models 1–3.** Non-negotiable for the blend.
- **Early stopping** on fold validation log loss, patience ~10 epochs, restore best weights.
- **Epochs:** 30–60 with early stopping. If it's still improving at 60, the architecture is the limit, not the epoch budget.
- **Learning rate:** 1e-3 with `ReduceLROnPlateau` (factor 0.5, patience 3).

## ⚠️ The leakage trap — the real risk in this plan

Everything in the preprocessing plan that learns from data — the scaler, the imputer, and especially any **target encoding** — **must be fit on the training fold only, inside the CV loop.**

The failure mode is quiet and expensive: fit a `StandardScaler` on all 699,635 rows before splitting, and validation log loss looks *better* than reality. You will spend days tuning against a number that does not exist. This is the single most likely way this plan goes wrong.

The preprocessing plan specifies exactly which steps are label-free (safe to fit once) versus fitted per fold. Follow that split precisely.

## Calibration

Neural nets on tabular data are often **overconfident** — the sigmoid saturates and log loss suffers. Mitigations, in order:

1. Train on log loss directly (already doing this).
2. Add label smoothing (~0.01) — usually helps AUC a little and helps calibration more.
3. **Shrink predictions toward the prior** by a factor tuned on OOF. If optimal shrinkage is ~0, the net is already well-calibrated and we drop this.

If the metric turns out to be **log loss**, this section is not optional — it is likely worth more than any architecture change. See [01_metric_and_validation.md](01_metric_and_validation.md).

## Framework

PyTorch or Keras — either. TensorFlow/Keras is faster to write and the preprocessing integrates cleanly with its `ColumnTransformer`. PyTorch gives finer control over the batching and is easier to debug. **Keras if speed of iteration matters, PyTorch if the architecture needs customising.** Do not spend time on this decision; it does not affect the score.

## Known weaknesses to carry into Model 6

- **Underperforms the trees standalone.** Expected and accepted.
- **Highest variance across seeds** of any model here. Neural nets are seed-sensitive; average 2–3 seeds before trusting its blend weight, or its contribution will be noise.
- **Risk of a silent preprocessing bug** (the leakage trap above). Validate against a logistic regression on the same preprocessed features — the net must beat it, or the preprocessing is wrong.

That last check is worth doing deliberately: **fit plain logistic regression on the preprocessed feature set first.** It should reach ~0.85 AUC. If the MLP doesn't beat it, the problem is upstream in the preprocessing, not in the network.

## Success criteria

- Beats logistic regression on the same preprocessed features (proves the preprocessing is sound).
- Within ~0.01 AUC of LightGBM standalone — close enough to add real blend value.
- **OOF error correlation with LightGBM measurably lower than CatBoost's is.** This is the actual success criterion for this model. If it's 0.97 correlated with LightGBM, the work was wasted.

## Next

→ [model_5_extratrees_plan.md](model_5_extratrees_plan.md) (one more cheap diversity source) · [model_6_ensemble_plan.md](model_6_ensemble_plan.md) (where this model earns its keep)
