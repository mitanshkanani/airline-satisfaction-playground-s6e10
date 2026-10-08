# Model 1 — Preprocessing Plan (LightGBM)

Short by design. LightGBM needs almost nothing done to it. The real preprocessing work in this repo is for the MLP ([model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md)).

## Steps

**1. Drop `id`.**
Measured correlation with the target: 0.0001. Pure noise (Finding 2). Keep the column aside only to write submissions.

**2. Encode the target as int.**
`satisfaction` arrives as bool-like values. Map `True → 1`, `False → 0`. Assert the result is `{0, 1}` and the positive rate is 0.4436.

**3. Rating zeros → NaN.** *(feature A1)*
In all 13 rating columns, replace `0` with `NaN`. The `0` is an invalid rating meaning "no digital touchpoint" — not a low score. See Finding 1.

Do this for LightGBM too, not just the MLP. Trees *can* learn the inversion unaided, but NaN-ifying it puts the useful split at depth 1 instead of forcing the model to search for it.

Guard: only 6.4% of rows contain any zero, so this affects a small slice. Confirm the row count with zeros (should be 44,721 in train) before and after, and make sure no `NaN` is introduced into columns that had none.

**4. Add `n_zero_digital`.** *(feature A2)*
Count of zeros across `Ease of Online booking`, `Inflight wifi service`, `Departure/Arrival time convenient`, `Online boarding`, taken **before** step 3 NaN-ifies them. Range 0–4; label rate 0.440 → 0.944.

**5. Categoricals → pandas `category`.**
`Gender`, `Customer Type`, `Type of Travel`, `Class`. Let LightGBM split them natively.

**Critical:** cast train and test to the *same* `CategoricalDtype` with identical category ordering. If they drift, LightGBM silently mis-maps codes and accuracy drops with no error raised. Build the dtype from `sorted(train[col].unique())` and pass it explicitly to `astype`.

**6. Leave the 292 NaN alone.**
`Arrival Delay in Minutes` only, 0.04% of rows. LightGBM routes missing values natively — imputation would be strictly worse. Set `use_missing=true` and move on.

**7. Numeric coercion.**
`pd.to_numeric(..., errors="coerce")` on the 4 numeric columns. A silent parse failure would otherwise crash or corrupt a run hours in.

## Sanity checks before training

| Check | Expected |
|---|---|
| Row count | 699,635 train / 299,844 test |
| Positive rate | 0.44357 |
| Rows containing a rating zero (train) | 44,721 |
| `n_zero_digital` distribution | `{0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}` |
| NaN count, train | 292 (Arrival Delay) + rating zeros from step 3 |
| Train/test column order | Identical |
| Categorical codes aligned | Same categories, same order |

Run these as assertions in the data-loading function so a schema change fails loudly on day 1 rather than producing a quietly wrong model on day 20.

## Explicitly not doing

- **No imputation** of the 292 missing delays — the imputer adds nothing over native NaN handling.
- **No scaling.** Trees are scale-invariant.
- **No ordinal encoding of categoricals** — that's an MLP requirement, and it *hurts* here.
- **No outlier removal.** Age 7 and Flight Distance 4983 are valid values within a plausible range.
- **No `id` features.** Nothing to extract.

## Leakage note

Steps 1–7 are all label-free and computed on train and test jointly, so there is nothing here that can leak. The one place leakage could enter is a future target-encoded feature — if one is added, the encoding must be fit on the training fold only, inside the CV loop.
