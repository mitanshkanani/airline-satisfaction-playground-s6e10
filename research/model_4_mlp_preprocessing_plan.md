# Model 4 — Preprocessing Plan (MLP) ⚠️ MANDATORY

**This is the most important preprocessing document in the repo.** An MLP fed the raw features of this dataset will perform *worse than logistic regression*. Every step below exists to prevent a specific, measured failure.

Read alongside [model_4_mlp_plan.md](model_4_mlp_plan.md).

---

## Why the MLP needs this and the trees don't

The tree models were designed for this data. The neural net was not. Four measured properties of this dataset break its assumptions:

| # | Property in the data | What an MLP assumes | Consequence of ignoring it |
|---|---|---|---|
| 1 | Ratings are **0–5**, and `0` means "no digital touchpoint" — 94.4% satisfied, not "worst" | Numeric input → monotone response | Learns the relationship **backwards** on the highest-signal feature |
| 2 | `Gate location` is **non-monotone**: 0.543 / 0.514 / 0.465 / 0.337 / 0.411 / 0.625 | Roughly monotone numeric input | Cannot represent the shape at all |
| 3 | `Flight Distance` 67–4983, `Age` 7–85 | Inputs on comparable scales | SGD stalls or diverges |
| 4 | `n_zero_digital` 0→4 maps 0.440→0.944 | Smooth linear response | Underfits the sharp transition |

Property 1 is the dangerous one. A single scaled numeric input for `Online boarding` forces the net to treat 0 and 5 as opposite ends of one axis — but 0 means *satisfied* and 5 means *satisfied*, with 1–3 in between meaning *unsatisfied*. No amount of hidden units fixes a bad input parameterisation as reliably as fixing the encoding.

---

## Leakage discipline — read this before writing code

**The single most likely way this plan fails.**

| Step | Learns from data? | Fit where |
|---|---|---|
| Label-free transforms (one-hot, binning, `n_zero_digital`) | No | **Once**, on train+test jointly — safe |
| Imputer statistics | Yes (from X) | **Inside each fold**, on the training fold only |
| `StandardScaler` statistics | Yes (from X) | **Inside each fold**, on the training fold only |
| Target encoding | Yes (from y) | **Inside each fold**, on the training fold only. Never on the full train set. |

**The failure mode is silent.** Fit the scaler on all 699,635 rows before splitting, and the validation log loss looks *better* than reality — validation data influenced the preprocessing. You would tune for days against a fabricated number.

**The guard:** build the preprocessing as a `sklearn` `Pipeline` and pass it to the CV loop as an unfitted object, so `fit` is called per fold. Never call `.fit()` on it yourself. A unit test should assert that the fold-0 training set's fitted imputer mean equals the mean of *that fold's rows only*.

---

## Step 1 — Drop `id`

Correlation 0.0001 (Finding 2). Pure noise. Keep aside only for writing submissions.

## Step 2 — Target → int

`True → 1`, `False → 0`. Assert positives = 0.44357 × 699,635.

## Step 3 — ⚠️ One-hot the 13 rating columns, with `0` as its own level

**The key step.** For each rating column, replace the integer with a one-hot over its **observed levels including 0** — e.g. `Online boarding` → 6 columns `ob_0, ob_1, ob_2, ob_3, ob_4, ob_5`.

Why: `0` stops being "worse than 1" and becomes its own learned state. The network can then represent "absent" and "rated 1" as different things — which is exactly the distinction that carries the 94.4% segment.

**Fix the level set from train and reuse it for test.** Levels are fixed at `[0,1,2,3,4,5]`, so this is easy — but assert the test set contains no unseen level. If it does, that is a schema problem to investigate, not to silently ignore.

**Do not NaN-ify here** (unlike the tree plans). The tree plans use `NaN` to say "not a real rating"; for the MLP, an explicit `ob_0` column says the same thing *and* gives the network direct access to the strongest segment indicator. Use one-hot for the MLP, NaN for the trees.

Result: 13 columns → 78. Plus 4 digital-zero flags, aggregates, and numerics.

## Step 4 — ⚠️ One-hot the 4 categoricals

`Gender`, `Customer Type`, `Type of Travel`, `Class`.

- `Gender` — one-hot. Ordinal encoding would impose a fabricated male/female ordering; the measured effect is ~1pp so it hardly matters, but it costs nothing to be correct.
- `Class` — one-hot rather than ordinal, even though Eco → Eco Plus → Business *is* ordered (0.168 → 0.242 → 0.725). One-hot lets the net fit a free weight per level, which captures the nonlinearity safely.
- `Customer Type`, `Type of Travel` — binary, one-hot is trivially equivalent to a single bit.

`Class × Type of Travel` is an explicit **cross feature** (6 one-hot columns). The measured cell spread is 0.095 → 0.732 — the largest categorical effect in the dataset, and giving it a direct parameterisation helps the first layer.

## Step 5 — Explicitly encode the three cliffs

**5a. `n_zero_digital`** (0–4) — one-hot, 5 columns. The single highest-signal engineered feature (0.440 → 0.944). One-hot rather than numeric so the net gets a free weight per level instead of a linear ramp.

**5b. `age_bucket`** — one-hot over `[0,18), [18,26), [26,36), [36,46), [46,56), [56,66), [66,∞)`, 7 columns. The >65 bucket collapses to 0.097; a linear age term would misrepresent this severely.

**5c. `distance_bucket`** — one-hot over `[0,500), [500,900), [900,1200), [1200,1500), [1500,2500), [2500,∞)`, 6 columns, split at the measured discontinuity.

Keep `Age` and `Flight Distance` as **numeric columns too** — one-hot the buckets *and* keep the continuous value, letting the net use both.

## Step 6 — Service aggregates

From [02_feature_engineering.md](02_feature_engineering.md), Group B. Compute **after** one-hot, or compute on the original scale and let the net use both forms:

- `mean_rating` (excluding zeros) — quartiles give 0.098 / 0.342 / 0.560 / 0.829
- `n_low` (ratings ≤ 2), `n_high` (ratings ≥ 4)
- `min_rating`, `max_rating`
- `mean_digital`, `mean_physical` — the two groups behave differently

## Step 7 — Numeric handling

- **Standardise** `Age`, `Flight Distance`, both delays, and the aggregates: `(x − μ) / σ` with **μ, σ from the training fold only**.
- **Delays:** strongly zero-inflated (90.8% and 91.5% are exactly 0). Add `delay_free` binary flags — a genuine 0-minute delay is a different state from a small one.
- `total_delay` = departure + arrival.

## Step 8 — Impute the 292 missing values

`Arrival Delay in Minutes` only, 0.04% of rows.

**Do not drop the rows** — 292 rows is nothing, but dropping them creates a train/serve mismatch with the test set, which also has 130 missing.

**Impute with the training-fold median**, computed inside the fold. Add a `arrival_delay_missing` indicator so the net knows the value was imputed rather than observed.

## Resulting feature count

| Group | Columns |
|---|---|
| 13 ratings × one-hot(6) | 78 |
| 4 categoricals (one-hot + cross) | ~12 |
| `n_zero_digital` (one-hot 5) + 4 zero flags | 9 |
| `age_bucket` (7) + `distance_bucket` (6) | 13 |
| 6 aggregates | 6 |
| 4 numerics + 3 delay flags + 1 missing flag | 8 |
| **Total** | **≈ 126** |

126 inputs for 700k rows is a healthy ratio — no overfitting risk from width alone. Regularisation comes from dropout and weight decay.

---

## Validation checklist

Run these as assertions before the first training run:

- [ ] No `NaN` or `inf` anywhere in the transformed matrix
- [ ] Every rating one-hot has exactly 6 levels, `[0..5]`, identical in train and test
- [ ] `n_zero_digital` distribution matches `{0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}`
- [ ] Row count unchanged: 699,635 / 299,844
- [ ] Scaled columns have mean ≈ 0 and std ≈ 1 **on the training fold**
- [ ] **Scaler refit per fold** — verified by asserting fold-0's scaler mean ≠ full-data mean
- [ ] Train/serve: transforming test with the fold's fitted pipeline reproduces predictions exactly

## The sanity check that catches most bugs

**Fit plain logistic regression on the preprocessed features before building any network.**

Expected: **~0.85 AUC** — well above a 0.5 baseline, far above the ~0.5 an MLP would produce on raw features with the inversion intact.

If the MLP does not beat logistic regression, the fault is in this preprocessing pipeline, not in the network. That single comparison will save hours.

---

## What this plan is protecting against

| Risk | Mitigation |
|---|---|
| Learning the `0`-inversion backwards | Step 3, one-hot with `0` as its own level |
| Missing the `Gate location` shape | Step 3, one-hot instead of numeric |
| Underfitting the age/distance cliffs | Step 5, explicit buckets |
| Ill-conditioned optimisation | Step 7, standardisation |
| **Silent validation leakage** | **Fold-scoped pipelines, verified by assertion** |
| Debugging blind | The logistic-regression benchmark above |
