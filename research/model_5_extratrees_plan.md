# Model 5 — ExtraTrees (diversity model)

**Preprocessing need:** Light. Same as Model 1, plus one-hot or ordinal encoding — sklearn's `ExtraTreesClassifier` has **no native categorical support**. See [model_1_preprocessing_plan.md](model_1_preprocessing_plan.md).

**Priority:** low-medium. Cheap to run, small expected gain, but the ensemble is measurably more stable with a decorrelated member.

## Why include it

ExtraTrees differs from boosting in a way that produces genuinely different errors:

- **Random split thresholds.** Every split point is drawn uniformly at random from the observed range, not chosen greedily. This injects a lot of noise into each tree.
- **Full-depth growth** (with `min_samples_leaf` controlling it), versus boosting's shallow iterative refinement.

The result is a model that is *individually weaker* but *decorrelated* from the boosters — which is precisely the property the blend is buying. Extremely randomised trees also tend to be well-behaved on data with the non-monotonic structure we have, since a random threshold within the right region still isolates the right group.

**Expect it to lose to LightGBM by a meaningful margin** (0.005–0.015 AUC). That is fine and expected. Its job is to be different, not to be good.

## Setup

- **Categoricals:** one-hot the 4 columns (4→~10 columns total). Ordinal encoding is also acceptable here — ExtraTrees is less sensitive to a bad ordering than a neural net, since random splits don't assume monotonicity. One-hot is safer; use it.
- **Rating zeros:** **keep them as 0** — do *not* NaN-ify for this model. ExtraTrees handles NaN poorly (it cannot route missing values natively the way LightGBM does), and the `0`-inversion is exactly the kind of threshold structure a random-split tree finds anyway. Keeping 0 as a real level is both simpler and better here.

  This is a deliberate departure from the other tree plans, and the reason is specific to this model. Note it in the results log so the difference is traceable.
- **Missing:** 292 NaN in `Arrival Delay in Minutes`. sklearn trees **do not** accept NaN. Impute with the **training-fold median**, inside the fold. (Contrast: this is the one model in the set where the leakage guard from the MLP plan genuinely applies to a tree.)
- **`id`:** dropped.

## Validation

Same stratified 5-fold, **same fold assignment** as Models 1–4, seed 42. Save OOF.

No early stopping — `ExtraTreesClassifier` fits in one pass. `n_estimators` controls the budget instead: start at **500**, which on 700k rows runs in a couple of minutes with `n_jobs=-1`.

## Parameters

**Stage 1 — defaults sized for the data.**
```
n_estimators=500, max_depth=None, min_samples_split=2,
min_samples_leaf=1, max_features='sqrt', bootstrap=False,
oob_score=True, n_jobs=-1
```

**Stage 2 — `min_samples_leaf`.** The important one. `min_samples_leaf=1` on 700k rows gives enormous, noisy trees.
- 1 → 5 → 20 → 50
- Larger leaves reduce variance and usually improve OOF despite lowering train fit. This is the single parameter that decides whether this model is useful.

**Stage 3 — `max_features`.**
- `'sqrt'` (≈4 features per split) → `'log2'` → `0.3` → `0.5`
- More features per split lowers correlation between trees and usually helps here.

**Stage 4 — `max_depth`.** Leave `None` and control complexity via `min_samples_leaf`. Constraining depth directly is rarely the better lever with this model.

**OOB scoring:** `oob_score=True` gives a free held-out estimate per run — useful as a cheap sanity check against the CV number. They should agree closely.

## Class imbalance

44.36% — mild. Use `class_weight=None`. Adding `class_weight='balanced'` would push probabilities away from the true prior and hurt both AUC and log loss.

## Runtime note

With `n_jobs=-1` this is one of the fastest models here — likely the fastest 5-fold run in the set. If a run is taking minutes, `n_jobs` isn't taking effect.

## Known weaknesses to carry into Model 6

- **Will not beat the boosters standalone.** Do not mistake a competitive blend contribution for a strong model.
- Individual trees are noisy by design. If it underperforms badly at every setting, the honest move is to drop it rather than keep tuning — its marginal blend value may not justify the complexity.
- Correlated with the other tree models to a moderate degree. The blend weight will likely be small (0.05–0.15).

## ⚠️ MEASURED RESULT: blend weight is 0 (2026-10-01)

The prediction above is **wrong**, and the measurement is worth more than the
prediction. ExtraTrees scored 0.955556 AUC (vs LightGBM 0.958666) — close — but
its correlation with LightGBM is **0.99366 Pearson / 0.92373 Spearman**, far
higher than "moderate" assumed.

Blending it in makes things monotonically worse:

| Weight on ET | AUC | Log loss |
|---|---|---|
| **0.00** | **0.958666** | **0.227400** |
| 0.10 | 0.958617 | 0.227477 |
| 0.30 | 0.958182 | 0.228305 |

**Optimal weight is zero.** Despite deliberately different inductive biases,
both models learn the same ranking. On a clean 700k-row dataset with one
dominant structure, "weaker model of the same family" adds no independent
information.

**The success criterion below was met, and its prescribed action is to drop
this model from the blend.** Keep the notebook — it is correct and runs — but
do not spend Kaggle compute on it in the final ensemble.

## Success criteria

- **Blend contribution is positive.** Measure it: add ExtraTrees to the ensemble and check whether OOF improves. If it doesn't, drop the model and note it — that is a legitimate and useful result.
- OOF correlation with LightGBM recorded.
- Total runtime under ~15 minutes for a 5-fold run, so it's cheap enough to re-run whenever the blend is rebuilt.

## Next

→ [model_6_ensemble_plan.md](model_6_ensemble_plan.md) — this is where the plan set pays off.
