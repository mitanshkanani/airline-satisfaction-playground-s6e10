# 00 — Dataset Analysis

All numbers below were measured directly from `data/train.csv` and `data/test.csv`. Nothing is assumed.

## Shape and schema

| | Rows | Cols |
|---|---|---|
| train | 699,635 | 23 (`id` + 21 features + `satisfaction`) |
| test | 299,844 | 22 (`id` + 21 features) |

**Target:** `satisfaction`, stored as bool-like. Balance: **44.36% True / 55.64% False**. Mildly imbalanced — not enough to need class weights.

**Feature groups:**

| Group | Columns | Notes |
|---|---|---|
| Ratings (13) | `Inflight wifi service`, `Departure/Arrival time convenient`, `Ease of Online booking`, `Gate location`, `Food and drink`, `Online boarding`, `Seat comfort`, `Inflight entertainment`, `On-board service`, `Leg room service`, `Baggage handling`, `Checkin service`, `Cleanliness` | **Integer 0–5, not 1–5** — see Finding 1 |
| Numeric (4) | `Age` (7–85, 75 unique), `Flight Distance` (67–4983, 3474 unique), `Departure Delay in Minutes` (0–489), `Arrival Delay in Minutes` (0–491) | Delays are heavily zero-inflated: 90.8% are exactly 0 |
| Categorical (4) | `Gender` (2), `Customer Type` (2), `Type of Travel` (2), `Class` (3) | Clean strings, no NaN, low cardinality |

**Missing data:** only `Arrival Delay in Minutes` — 292 train rows, 130 test rows. 0.04% of data. Impute, don't drop.

## Validation of the data itself

Three checks that rule out the usual competition traps:

1. **No duplicate rows.** All 699,635 train rows are unique on the 21 features (ignoring `id`); same for test. Combined train+test: 999,479 unique combos out of 999,479 rows.
2. **No label conflicts.** Zero feature-combinations carry both `True` and `False` in train — so random CV cannot leak.
3. **No `id` overlap** between train and test, and no duplicates within either.

## Finding 1 — The ratings are 0–5, and the `0` is a synthetic artifact ⚠️

The original Kaggle airline dataset rates these services **1–5**. Here every one of the 13 rating columns contains a `0`, which is *not* a valid rating.

Distribution is not uniform — e.g. `Inflight wifi service`:
`{0: 13,102, 1: 107,739, 2: 186,870, 3: 184,436, 4: 128,136, 5: 79,352}`

Only 6.4% of rows (44,721) contain any zero. The zeros are **not randomly sprinkled** — they concentrate in 4 specific columns:

| Column | % of multi-zero rows where this col is 0 |
|---|---|
| `Ease of Online booking` | 99.7% |
| `Inflight wifi service` | 92.5% |
| `Departure/Arrival time convenient` | 69.7% |
| `Online boarding` | 61.5% |
| *(all other 9)* | < 5% |

Count of zeros across those 4 digital columns, and the resulting label rate:

| Zeros in the 4 digital cols | Rows | Label rate (True) |
|---|---|---|
| 0 | 662,000 | 0.440 |
| 1 | 23,383 | 0.349 |
| 2 | 4,877 | 0.500 |
| 3 | 6,564 | **0.880** |
| 4 | 2,811 | **0.944** |

**Interpretation.** The 4 columns are all *pre-flight digital* touchpoints (booking, wifi, online check-in, scheduling). A row where all four are `0` is a passenger with **no digital footprint at all**. These rows are 98.5% business travel and only 17.3% loyal — a distinct, very well-treated segment that the model will otherwise misread as "rated everything 0 = miserable."

**Why this is dangerous.** Naively, `0` looks like the worst possible rating. But for these columns the relationship **inverts** — on `Online boarding`, `0` → 62% satisfied while `5` → 87.5%. A tree model *can* learn this, but only if the column is treated as **categorical/ordinal** rather than as a magnitude to be split monotonically. Neural nets, which assume numeric columns are ordered and roughly monotone, **will** get this wrong unless handled explicitly.

**Action:** encode the `0` as its own category (never as "worse than 1"), and build a `n_zero_digital` count feature. Details in [feature_engineering.md](feature_engineering.md).

## Finding 2 — `id` is pure noise; there is no leak

- corr(`id`, label) = **0.00012**
- Label rate is flat across id deciles: 0.4418, 0.4437, 0.4427, 0.4438, 0.4461, 0.4457, 0.4436, 0.4429, 0.4423, 0.4430

I specifically tested whether `id` maps back to the original 103,440-row Kaggle dataset (a common Playground leak). It does not — rows with `id < 103440` and `id >= 103440` are statistically identical (label rate 0.4417 vs 0.4439; identical `Class` proportions to 3 decimals). The data is synthetic, generated to match the original's marginals, not sampled from it.

**Action: drop `id` from all models.** Keep it only to write submissions.

## Finding 3 — Train and test are i.i.d. (no distribution shift)

Two-sample KS test on all 17 numeric columns, train vs test:

| Column | KS stat | p-value |
|---|---|---|
| Age | 0.0012 | 0.940 |
| Flight Distance | 0.0009 | 0.992 |
| Departure Delay | 0.0007 | 1.000 |
| Arrival Delay | 0.0004 | 1.000 |
| Inflight wifi service | 0.0007 | 1.000 |
| Online boarding | 0.0009 | 0.997 |
| Cleanliness | 0.0027 | 0.084 *(lowest)* |

Categorical proportions also match to ~0.1pp (e.g. `Class`: Business 0.4891/0.4890, Eco 0.4680/0.4676, Eco Plus 0.0429/0.0433). Numeric means agree to 2 decimal places.

**Consequence:** no adversarial validation, no domain adaptation, no reweighting needed. Stratified K-fold on train is an unbiased estimate of test performance. This is a relief — it means all effort goes into model quality, not shift-handling.

## Finding 4 — Signal concentration

Correlation of each feature with the target:

| Feature | corr | | Feature | corr |
|---|---|---|---|---|
| **Online boarding** | **+0.560** | | Leg room service | +0.330 |
| **Inflight entertainment** | **+0.431** | | Inflight wifi service | +0.291 |
| **Seat comfort** | **+0.402** | | Baggage handling | +0.258 |
| **Flight Distance** | **+0.370** | | Checkin service | +0.250 |
| **On-board service** | **+0.347** | | Food and drink | +0.218 |
| **Cleanliness** | +0.339 | | Age | +0.203 |
| | | | Gate location | +0.023 |
| | | | Departure Delay | −0.036 |
| | | | Dep/Arr time convenient | −0.049 |
| | | | Arrival Delay | −0.052 |

`Online boarding` alone is worth more than the next three combined. The near-zero columns (Gate location, delays) are still worth keeping — tree models find conditional effects that marginal correlation hides.

## Finding 5 — Two hard cliffs in the data

**Flight Distance has a sharp threshold near 1,200.**

| Bucket | Label rate |
|---|---|
| 500–700 | 0.294 |
| 900–1,100 | 0.279 |
| 1,100–1,200 | 0.281 |
| 1,200–1,300 | 0.319 |
| **1,300–1,500** | **0.472** ← jump |
| 1,500–2,000 | 0.623 |
| 2,000–2,500 | 0.702 |
| 3,000–4,000 | 0.798 |

Monotone within each side, but a discontinuity between them. Distance > 1,200 is also 88.9% business travel vs 59.4% below — so distance is partly a *proxy for travel type*, and the two interact:

| Distance quintile | Business travel | Personal travel |
|---|---|---|
| lowest | 0.449 | 0.101 |
| highest | 0.780 | 0.100 |

Personal travel stays ~0.10 at *every* distance. Distance only moves satisfaction for business travellers. **An interaction feature is required** — neither factor alone is sufficient.

**Age is non-monotone with a cliff above 65.**

| Age band | Label rate |
|---|---|
| ≤17 | 0.135 |
| 18–25 | 0.293 |
| 26–35 | 0.353 |
| 36–45 | 0.534 |
| **46–55** | **0.600** ← peak |
| 56–65 | 0.505 |
| **>65** | **0.097** ← collapse |

The >65 collapse is the most extreme single-cell effect in the dataset. It's compositional: 13,166 rows over 65, of which 82% are Eco class and 84% personal travel — the two lowest-satisfaction segments. A linear age term would actively hurt; trees capture this for free, linear models need explicit bins.

## Finding 6 — Satisfaction tracks *how many* services are bad

Count of ratings ≤ 2 per row:

| # low ratings | Rows | Label rate |
|---|---|---|
| 0 | 128,460 | 0.773 |
| 1 | 91,336 | 0.559 |
| 2 | 49,429 | 0.370 |
| 3 | 55,932 | 0.313 |
| 4 | 124,689 | 0.549 |
| 5 | 80,683 | 0.391 |
| 6 | 45,252 | 0.199 |
| 9 | 24,682 | 0.120 |
| 13 | 338 | 0.098 |

Near-perfectly monotone apart from a blip at 4. Mean rating alone is a strong single feature — bucketed by quartile on clean rows it gives 0.098 / 0.342 / 0.560 / 0.829. This is the "average service score" idea, and it's worth real points. (Per-row rating *std* correlates only −0.033 — inconsistency of ratings carries almost nothing. Skip it.)

## Categorical effects

| Feature | Label rate by level |
|---|---|
| `Class` | Business **0.725**, Eco Plus 0.242, Eco 0.168 |
| `Type of Travel` | Business travel **0.584**, Personal Travel 0.097 |
| `Customer Type` | Loyal 0.495, disloyal 0.201 |
| `Gender` | Male 0.449, Female 0.438 — **negligible** |

Class and travel type are the two strongest categoricals, and they interact strongly:

| | Business travel | Personal travel |
|---|---|---|
| **Class = Business** | **0.732** | 0.112 |
| Class = Eco | 0.260 | 0.097 |
| Class = Eco Plus | 0.346 | 0.095 |

Gender is worth ~1pp. Keep it (regularisation will handle it), but expect no gain and don't waste time on gender interactions.

## Non-monotonic features — a trap for neural nets

`Gate location` label rate by rating: `0→0.543, 1→0.514, 2→0.465, 3→0.337, 4→0.411, 5→0.625`

Non-monotone, and rating 0 is *better* than ratings 1–4. Same inversion as Finding 1. A linear layer cannot represent this without explicit help.

---

## What this means for modelling

1. **Trees are the natural fit.** Four non-monotonic features, two hard cliffs, a genuine interaction between distance and travel type, plus a categorical artifact in the ratings. Gradient boosting handles all of this without transformation.
2. **Neural nets need real preprocessing** — see [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md). The `0`-inversion, the age cliff, and the distance threshold are all things an MLP will get wrong by default.
3. **Feature engineering has genuine headroom** in three places: the digital-zeros artifact, the count-of-bad-ratings aggregate, and the distance×travel interaction.
4. **No leakage, no shift** — so the entire game is honest model quality plus blending. Expect leaderboard gains to be incremental and to come from the ensemble, not from a trick.
