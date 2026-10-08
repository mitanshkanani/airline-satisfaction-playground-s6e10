# Notebook Interface Contract

All six notebooks must agree on these names. Model 6 globs
`/kaggle/working/oof_*.npy`, so a **duplicate save silently double-counts a
model's blend weight** — one already-built notebook made this mistake.

## Required outputs

| File | Shape | Written by |
|---|---|---|
| `/kaggle/working/submission.csv` | 299,844 × 2 `[id, satisfaction]` | Models 1–5 |
| `/kaggle/working/Model_<N>_submission.csv` | 299,844 × 2, identical bytes | Models 1–5 |
| `/kaggle/working/oof_<tag>.npy` | (699635,) float | Models 1–5 |
| `/kaggle/working/test_<tag>.npy` | (299844,) float | Models 1–5 |
| `/kaggle/working/y_train.npy` | (699635,) int8 | any one of them |
| `/kaggle/working/submission_ensemble.csv` | 299,844 × 2 | Model 6 |
| `/kaggle/working/blend_weights.json` | — | Model 6 |

**Why two submission filenames, not one.** Kaggle scores `submission.csv` and *nothing
else* — rename it and there is no submission. But when all six models write the same
name, the file is whichever model ran last, so the outputs cannot be compared. Each
model therefore writes both: `submission.csv` for Kaggle, and
`Model_<N>_submission.csv` as the durable, self-identifying copy. They are byte-identical.

`Model_<N>_submission.csv` deliberately does **not** match the `oof_*.npy` /
`test_*.npy` globs Model 6 uses, so adding it cannot inflate a blend weight.

## Where run outputs are kept locally

Each model folder holds one `kaggle submission <N>/` directory per committed Kaggle run:

```
Model 1/kaggle submission 1/
    Model_1_run_1.ipynb      <- the downloaded Kaggle notebook, outputs intact
    oof_lgb.npy  test_lgb.npy
    submission.csv  summary_lgbm.json
```

This is the evidence trail — the numbers in [BENCHMARKS.md](BENCHMARKS.md) should be
traceable to a folder like this, not to a chat message. `<N>` increments per run, so a
re-run never overwrites the run it is being compared against.

## Tags

Verified against the notebooks' actual `np.save` calls, not intended names.

| Model | `<tag>` | Files written |
|---|---|---|
| 1 | `lgb` | `oof_lgb.npy`, `test_lgb.npy` |
| 2 | `catboost` | `oof_catboost.npy`, `test_catboost.npy` |
| 3 | `xgboost` | `oof_xgboost.npy`, `test_xgboost.npy` |
| 4 | `mlp` | `oof_mlp.npy`, `test_mlp.npy` |
| 5 | `extratrees` | `oof_extratrees.npy`, `test_extratrees.npy` |

The tags are the full words, not abbreviations. That is fine — Model 6
discovers models by glob and correlates them by filename, so the exact
spelling is not load-bearing. What *is* load-bearing is that each tag is
**unique across notebooks**, which the table above now guarantees.

## Cross-model reads

| Reader | Reads | Written by |
|---|---|---|
| Model 4 | `/kaggle/working/oof_lgb.npy` | Model 1 |
| Model 6 | `oof_*.npy`, `test_*.npy` | all |

Model 4 loads LightGBM's OOF to measure how far the MLP lands from it — a
direct read of another model's output, so it is a **hard dependency**: Model 1
must run before Model 4. Model 4 handles the file being absent (it is optional
diagnostics, not a dependency for training), but the MLP's own `oof_mlp.npy`
is what Model 6 needs.

## Where the data actually mounts on Kaggle — CONFIRMED

Model 1's committed Kaggle run printed:

```
DATA_DIR: /kaggle/input/competitions/playground-series-s6e10
```

**Two levels** under `/kaggle/input`, not one. Any resolver that only tries
`/kaggle/input/<slug>/train.csv` will fail there. The safe pattern is an explicit
candidate list **plus** a recursive `glob("/kaggle/input/**/train.csv")` fallback that
prefers a path containing the competition slug, so an unrelated attached dataset cannot
shadow it.

| Model | Resolver status |
|---|---|
| 1 LightGBM | ✅ scans `/kaggle/input` and `/kaggle/input/*/*` — proven by the run |
| 2 CatBoost | ✅ `/kaggle/input` + recursive `**/train.csv` |
| 3 XGBoost | ✅ fixed 2026-10-01 — added the `competitions/` root and a recursive fallback; **the old code could not reach the confirmed path and would have died on load** |
| 4 MLP | ✅ fixed list + two-level `os.listdir` scan |
| 5 ExtraTrees | ✅ fixed list + recursive glob filtered on the slug |
| 6 Ensemble | ❌ hardcodes `/kaggle/input/airline-passenger-satisfaction`, else `../data`; never mentions `playground-series-s6e10`. **Will fail on Kaggle.** |

## Rules

1. **Exactly one save per tag.** Never write both `oof_xgb.npy` and
   `oof_model3_xgboost.npy` — Model 6 would find two matching files and give
   XGBoost double weight. If an alias is wanted for readability, it must not
   match the `oof_*.npy` glob.
2. **Save `float32`, not `float64`.** 5 × 700k × 4 bytes = 14MB total instead
   of 28MB. Precision loss is ~1e-7, far below the 0.0015 decision threshold.
3. **Lengths are assertions, not conventions.** 699635 for OOF, 299844 for test.
4. **Row order must match the fold assignment** — `StratifiedKFold(5,
   shuffle=True, random_state=42)` — identical in all six notebooks.
5. **`y_train.npy` may be written by more than one model** (identical content),
   but `oof_*.npy` and `test_*.npy` must not be duplicated.

## Sanity check for Model 6

```python
oof_files = sorted(glob.glob("/kaggle/working/oof_*.npy"))
assert len(oof_files) == len(set(oof_files)), "duplicate oof files"
assert len(oof_files) <= 5, f"expected at most 5 models, found {len(oof_files)}"
for f in oof_files:
    assert np.load(f).shape == (699635,), f"{f} wrong length"
```

The `len(oof_files) <= 5` check is the one that catches a double-save.

## Issues found during the build (2026-10-01)

Recorded so they are not re-introduced:

1. **Model 3 saved duplicate OOF files** — both `oof_xgboost.npy` and
   `oof_model3_xgboost.npy` (and the same for test), with a comment calling
   them "aliases so Model 6 can find these under either naming convention".
   A glob-based Model 6 matches **both** against `oof_*.npy` and would give
   XGBoost **double weight** in the blend — a silently wrong ensemble with no
   error raised. **Status: was NOT fixed despite this file saying so; actually
   removed 2026-10-01** from `Model 3/build_nb.py`, verified by enumerating the
   rebuilt notebook's `np.save` targets — it now writes exactly
   `oof_xgboost.npy`, `test_xgboost.npy`, `y_train.npy`, `fold_ids_model3.npy`.
2. **Notebook filenames are inconsistent** — Model 4 is `Model 4_MLP.ipynb`
   (space) while the others use `Model_N_Name.ipynb` (underscore). Harmless,
   but note it when typing paths.
3. **`MLP_DROP` broke on test.csv** — it included `satisfaction`, which does not
   exist in the test set, so `drop(columns=MLP_DROP)` raised `KeyError` there.
   Fixed with `mlp_matrix()`, which passes `errors="ignore"`. Verified: train
   and test both produce 128 matching columns, zero NaN, zero inf.
   (The Model 4 notebook sidesteps this via its own `FEATURES` filter, but the
   shared helper must be correct for future use.)

4. **Model 5 saved duplicate OOF files** — both `oof_extratrees.npy` and
   `oof_model5_extratrees.npy` (same for test), the identical bug Model 3 had.
   **Status: STILL PRESENT, not fixed** — re-checked 2026-10-01 against
   `Model 5/Model_5_ExtraTrees.ipynb` cell 28, whose `ARTIFACTS` dict writes all four
   names. The "FIXED" note here was wrong.
   **What actually closed it:** Model 6 cell 4 hashes every loaded OOF vector and drops
   byte-identical duplicates by *content*, not filename — and that guard was **tested
   against the real offending files**, where it detects `model5_extratrees == extratrees`
   and reduces the blend from 4 tags (ExtraTrees silently at 50% weight) to 3 (33.3%).
   Removing Model 5's duplicate saves is still the correct cleanup, but it is no longer a
   silent-wrong-ensemble risk.
5. **Model 1 wrote `oof_lgbm.npy`; Model 4 read `oof_lgb.npy`** — a tag
   mismatch that would have made Model 4's cross-model correlation step fail
   on Kaggle. **Status: FIXED.** Model 1 now writes `oof_lgb.npy` /
   `test_lgb.npy`; the tag table above was rewritten to match the notebooks.
   This was previously recorded as fixed while `Model_1_LightGBM.ipynb` still saved
   `oof_lgbm.npy`. It is now genuinely applied in `research/_build_m1.py`, and the
   full-scale run wrote `oof_lgb.npy` and `test_lgb.npy`, each 699,635 / 299,844
   float32. The old `lgbm` spelling survives only in `research/_build_m6.py`'s tag
   comment and Model 6's `lgb → lgbm` test-vector fallback, both harmless.

### A sixth issue, found 2026-10-01

**Model 2 does not write a submittable file.** Cell 18 of
`Model 2/Model_2_CatBoost.ipynb` writes `submission_model_2_catboost.csv`, while the
required-output table above says Models 1–5 write `submission.csv`. Models 1, 3, 4, 5 and
6 all comply; Model 2 alone would finish a Kaggle run with no file to submit. One-line fix
in `research/_build_model_2_nb.py`.

### Two more false alarms worth recording

An ad-hoc check using `ast.parse` after stripping `%`-prefixed lines reported
"15 syntax errors" in Model 4 and "1" in Model 1. **Both were wrong** — the
stripping regex broke multi-line implicit continuations. Compiling each cell's
source unmodified (exactly what Jupyter does) gives **0 errors across all 69
code cells in 5 notebooks**.

A `re.findall(r'oof_\w+\.npy')` scan reported a **duplicate `lgb` tag** and a
`model3_xgboost` tag. Both wrong. Model 1 *saves* `oof_lgb.npy` while Model 4
*reads* it — a naive scan cannot tell a write from a read, so it counts both.
And `model3_xgboost` appears only inside a `MY_BASENAMES` exclusion set, never
in an `np.save` call. The regex matched any mention, not just writes.

The reliable check is to anchor on the save call itself:

```python
import re
# match only filenames passed to np.save, not read or mentioned in comments
saved = set(re.findall(r'np\.save\([^,]*?[\'"](?:f?[\'"]\{WORK\}/)?(oof_[\w]*\.npy)', src))
```

Better still: derive the table above by reading each notebook's save cell
directly, once, by hand — as was done here.

Related: Model 4 cell 7 is exactly 2048 characters, which looked like
truncation. It is not — the cell ends cleanly and parses. Coincidence.
