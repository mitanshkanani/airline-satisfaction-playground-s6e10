# 02 — Feature Engineering

A shared library. Model plans 1–5 all consume the same features so that differences between them are attributable to the model, not to the inputs.

**Rule:** every transform here is label-free. Anything computed from `satisfaction` (target encoding, supervised binning) must be fit **inside** each CV fold — see [01_metric_and_validation.md](01_metric_and_validation.md).

## Group A — The digital-zeros artifact *(highest value)*

Motivated by Finding 1 in [00_dataset_analysis.md](00_dataset_analysis.md). The 4 pre-flight digital columns — `Ease of Online booking`, `Inflight wifi service`, `Departure/Arrival time convenient`, `Online boarding` — contain an invalid `0` meaning "no digital touchpoint", not "worst rating".

**A1. Isolate the zeros.** For all 13 rating columns, add a binary `has_zero` flag, and convert the raw column to `NaN` where it is 0. This forces every model to treat 0 as *missing* rather than as a low score. Expected: modest gain for trees (which could already find it), **large** gain for the MLP (which cannot).

**A2. Count feature.** `n_zero_digital` = number of the 4 digital columns that are 0 (0–4). This is the highest-signal single feature in the dataset: label rate 0.440 → 0.944 across its range. A tree finds this on its own, but stating it explicitly costs nothing and helps the linear-ish models.

**A3. `no_digital` flag.** `n_zero_digital == 4` → 2,811 train rows, 94.4% satisfied, 98.5% business travel. This segment is close to deterministic; a dedicated feature lets the model specialise instead of averaging it with the bulk.

**A4. Zero-presence bitmap.** Four binary flags (`wifi_absent`, `booking_absent`, `convenience_absent`, `boarding_absent`). Redundant with A2 individually, but it lets a linear model express the *conjunction* without an explicit product term.

**A5. Do not impute the zeros to 0 or to 1.** Setting 0 → 1 asserts "bad", which is exactly backwards for the all-zero segment. Set to NaN and let the imputer learn, or use the sentinel-preserving approach in the MLP preprocessing plan.

## Group B — Service-level aggregates

Motivated by Finding 6. The "count of bad services" relationship is the second strongest structure in the data.

**B1.** `mean_rating` — mean across all 13 rating columns, **zeros excluded** (use the NaN-ified columns from A1). Quartiles give 0.098 / 0.342 / 0.560 / 0.829.

**B2.** `n_low` — count of ratings ≤ 2. Monotone with the target across 0–13.

**B3.** `n_high` — count of ratings ≥ 4. The mirror of B2, sometimes more stable.

**B4.** `min_rating` / `max_rating` — worst and best single service. `max_rating` in particular: one excellent service can carry a passenger.

**B5.** `mean_digital` / `mean_physical` — separate means for the 4 digital columns and the 9 onboard-service columns. The two groups behave differently (see A), and the gap between them is itself informative.

**B6.** Skip rating *std*. Measured correlation is only −0.033. Near-zero signal, and it adds a correlated duplicate of B1.

## Group C — Distance, delay and travel interactions

Motivated by Finding 5.

**C1.** `is_long_haul` = `Flight Distance > 1200` — right at the measured discontinuity (0.281 → 0.472).

**C2.** `distance_bucket` — one-hot over `[0,500), [500,900), [900,1200), [1200,1500), [1500,2500), [2500,∞)`.

**C3.** `distance_x_business` — `Flight Distance × (Type of Travel == "Business travel")`. The decisive interaction: personal travel sits at ~0.10 at *every* distance, while business travel climbs 0.449 → 0.780. Neither factor alone reproduces this.

**C4.** `class_x_travel` — the 3×2 crosstab (Business/Eco/Eco Plus × Business/Personal). Cells range 0.095 to 0.732.

**C5.** `age_bucket` — one-hot over `[0,18), [18,26), [26,36), [36,46), [46,56), [56,66), [66,∞)`. The >65 bucket collapses to 0.097; a linear age term would misrepresent this badly.

**C6.** `total_delay` = departure + arrival delay.

**C7.** `delay_free` flags — `Departure Delay == 0` (90.8% of rows) and `Arrival Delay == 0` (91.5%). Zero-inflation is itself a signal: a genuine 0-minute delay is distinct from a small delay.

**C8.** `delay_x_class` — long delays hurt Business passengers more. Speculative but cheap to test.

## Group D — Frequency / encoding

**D1.** Ordinal encode the 4 categoricals as integers (`Eco`=0, `Eco Plus`=1, `Business`=2; `disloyal`=0, `Loyal`=1) **for linear models only**. Tree models should get native categoricals — ordinal encoding a nominal column costs trees accuracy.

**D2.** One-hot the 4 categoricals **for the MLP only**, to avoid imposing a false order on `Gender`.

**D3.** Do not encode `id` in any form. Measured correlation 0.0001; it is noise (Finding 2).

## Feature set per model

| Model | Features |
|---|---|
| LightGBM, CatBoost, XGBoost, ExtraTrees | Raw 21 + Group A (A1, A2) + Group B (B1, B2, B4) + Group C (C1, C3, C5) |
| MLP | All of the above + D2 one-hot + explicit binning per the preprocessing plan |
| Ensemble | Consumes stacked OOF from the above — see [model_6_ensemble_plan.md](model_6_ensemble_plan.md) |

## Validation of each feature

Do not ship a feature on faith. For each Group A/B/C candidate:

1. Fit the baseline model with and without it, same folds, same seed.
2. Require the gain to exceed **2× the fold std** (~0.001 accuracy) to be considered real.
3. Re-run with 2–3 seeds before concluding.
4. Record keep/drop and the measured delta in `results/experiments.csv` notes.

Features that fail this get dropped even if they seemed theoretically sound. On 700k rows with no leakage, most hand-built features will not survive this bar — the aggregates in Group B are the ones I expect to.
