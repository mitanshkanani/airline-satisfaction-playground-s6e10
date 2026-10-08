"""Generate Model 5 — ExtraTrees notebook for Kaggle S6E10.

Runtime facts measured locally (12 cores) that shape this notebook:
  - 500 trees on 699,635 rows x 46 feats, msl=1, mf='sqrt'  -> ~283 s
  - same but max_features=0.3                               -> ~718 s
  => a naive 12-config x 5-fold x 500-tree sweep is many hours.
     The notebook therefore budgets its own wall clock and auto-scales
     n_estimators instead of hardcoding 500.
  - sklearn raises "Out of bag estimation only available if bootstrap=True"
    when oob_score=True with bootstrap=False. Handled explicitly.
"""
import os
import nbformat as nbf

OUT = r"C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/Model 5/Model_5_ExtraTrees.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ----------------------------------------------------------------- 1. intro
md(r'''
# Model 5 — ExtraTrees (deliberate diversity model)

**Role in the project.** This model is *not* here to win on its own. The measured
LightGBM baseline is **OOF AUC 0.958954** — measured by executing
`Model_1_LightGBM.ipynb` on the real data and reproduced byte-identically on
Kaggle (`research/BENCHMARKS.md`).
ExtraTrees draws every split threshold uniformly at random instead of greedily,
and grows full-depth trees. That makes it individually weaker but **decorrelated**
from the boosters — which is exactly the property a blend pays for.

**Honest expectation: 0.944–0.954 OOF AUC.** It is expected to lose to LightGBM
by 0.005–0.015. That is the design, not a failure. Its success criterion is a
*positive blend contribution* in Model 6, not a leaderboard rank.

## Two deliberate departures from Models 1–3 (recorded so they stay traceable)

1. **`zero_mode='KEEP'` — rating `0`s are NOT nulled.** Models 1–3 use
   `zero_mode='nan'` so the boosters learn "no digital touchpoint" as a distinct
   branch. `ExtraTreesClassifier` **cannot route NaN values** (scikit-learn trees
   require finite input), and its random thresholds already isolate threshold
   structure inside the observed range. Keeping `0` as a genuine level is both
   simpler and better here. This is model-specific, not an inconsistency.

2. **`bootstrap` + OOB are decoupled.** `research/model_5_extratrees_plan.md`
   specifies `bootstrap=False` *and* `oob_score=True`. In scikit-learn those are
   mutually exclusive — verified:
   `ValueError: Out of bag estimation only available if bootstrap=True`.
   The **production model therefore uses `bootstrap=False`** (as planned), and a
   **separate** `bootstrap=True` run supplies the OOB sanity number. Folding OOB
   into the real fit would have silently changed the model.

## Leakage guards honoured here

- The 4 categoricals are one-hot (sklearn has **no** native categorical support).
- NaN imputation uses the **training-fold median, fitted inside the fold loop**.
  This is the one tree model in the set where that guard genuinely bites.
- `class_weight=None`. At 44.36% positive, reweighting wrecks calibration and
  log loss punishes calibration directly.
- Folds are `StratifiedKFold(5, shuffle=True, random_state=42)` — byte-identical
  to Models 1–4 so the OOF vectors are comparable in Model 6.

## Runtime policy — read this before judging the reported `n_estimators`

`n_estimators` is **not** hardcoded to 500. Measured on 12 cores: 500 trees on
699,635 rows costs ~283 s at `max_features='sqrt'` and ~718 s at `0.3`, so a
500-tree 5-fold run plus a sweep costs **~35 min**, and a 4-core Kaggle CPU is
slower still. The plan's "~15 minutes" target is **not reachable at 500 trees** —
that estimate was made before the cost was measured, and this notebook reports
the measured number rather than repeating the estimate.

The notebook calibrates cost-per-tree on the real fold and picks the largest
`n_estimators` that fits `EXTRA_BUDGET_S` (default 3000 s ≈ 50 min, which
comfortably affords the full 500). Lower the budget for a faster, slightly
weaker run; raise it to guarantee 500 trees:

```python
import os; os.environ["EXTRA_BUDGET_S"] = "2400"   # faster, weaker run
```
''')


# ----------------------------------------------------------------- 2. env
md(r'''
## 1. Environment, device detection and seeds
''')

code(r'''
import os, sys, time, json, glob, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)

# ---------------------------------------------------------------- seeds / folds
SEED          = 42          # identical across ALL six models, by requirement
N_SPLITS      = 5

# ------------------------------------------------------------ runtime budget
# Wall-clock target for the *whole* fit phase (sweep + calibration + 5-fold CV +
# the OOB sanity run). The notebook measures its own cost-per-tree and scales
# n_estimators to fit. Set EXTRA_BUDGET_S higher to spend more time for accuracy.
BUDGET_S      = float(os.environ.get("EXTRA_BUDGET_S", 3000))  # 50 min default
SWEEP_FRAC    = 0.30        # share of the budget spent choosing hyperparameters
CV_FRAC       = 0.62        # share spent on the real 5-fold run
# remainder is headroom for feature building + prediction + the OOB check

N_ESTIMATORS_MAX = 500      # the plan's ceiling; we may land below it
N_ESTIMATORS_MIN = 120      # below this the variance reduction is too weak

def jprint(*a):
    print(*a, flush=True)

t_start = time.perf_counter()
def elapsed():
    return time.perf_counter() - t_start

# ------------------------------------------------------------- device detection
# Required: must work on GPU AND fall back to CPU, and must never hard-fail if
# torch is absent. NOTE: scikit-learn's ExtraTreesClassifier is CPU-only by
# design -- it has no CUDA implementation and there is no GPU build to switch to.
# The detection below is therefore reported for the record (it also confirms which
# Kaggle accelerator is live), but the model deliberately runs on CPU with
# n_jobs=-1, which is where its parallelism lives.
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _torch_note = f"torch {torch.__version__}, cuda_available={torch.cuda.is_available()}"
except ImportError:
    DEVICE = "cpu"
    _torch_note = "torch not installed -- continuing on CPU"

try:
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
    from sklearn.impute import SimpleImputer
    _sk = sklearn.__version__
except ImportError as e:  # pragma: no cover
    raise SystemExit(f"scikit-learn is required and is missing: {e}")

import multiprocessing
N_CPUS = multiprocessing.cpu_count()

jprint(f"scikit-learn      : {_sk}")
jprint(f"device            : {DEVICE}   ({_torch_note})")
jprint(f"logical CPUs      : {N_CPUS}")
jprint(f"numpy / pandas    : {np.__version__} / {pd.__version__}")
jprint(f"SEED={SEED}  N_SPLITS={N_SPLITS}  BUDGET_S={BUDGET_S:.0f}")
jprint("ExtraTrees is CPU-bound by design (n_jobs=-1); the GPU path is not used.")
''')


# ----------------------------------------------------------------- 3. loading
md(r'''
## 2. Data loading — robust, never a bare `FileNotFoundError`

Tries the documented competition path first, then a list of known Kaggle input
roots, then a recursive glob. If nothing matches it prints **what is actually in
`/kaggle/input`** so the problem is visible instead of silent.
''')

code(r'''
COMP_NAME = "playground-series-s6e10"

CANDIDATE_ROOTS = [
    f"/kaggle/input/competitions-data/{COMP_NAME}",   # documented path
    f"/kaggle/input/{COMP_NAME}",                    # dataset-style mount
    "/kaggle/input/playground-series-s6e10",
    "/kaggle/input/s6e10",
    "/kaggle/input",
]

def _show_kaggle_input():
    p = "/kaggle/input"
    jprint("\n" + "=" * 70)
    jprint(f"Could not locate {COMP_NAME}/train.csv. Listing {p} so you can see it:")
    jprint("=" * 70)
    if not os.path.isdir(p):
        jprint(f"  {p} does not exist -> this notebook is not running on Kaggle.")
        return
    for entry in sorted(os.listdir(p)):
        sub = os.path.join(p, entry)
        try:
            kids = sorted(os.listdir(sub))[:12] if os.path.isdir(sub) else ["<file>"]
        except Exception:
            kids = ["<unreadable>"]
        jprint(f"  {entry}/  ->  {kids}")
    jprint("=" * 70)
    jprint("Attach the competition as an input dataset, or fix CANDIDATE_ROOTS.")

def find_data_dir():
    for root in CANDIDATE_ROOTS:
        if os.path.isfile(os.path.join(root, "train.csv")):
            return root
    # last resort: recursive search under /kaggle/input
    for hit in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        d = os.path.dirname(hit)
        if COMP_NAME in d:
            return d
    _show_kaggle_input()
    raise SystemExit("train.csv not found -- see the listing above.")

DATA_DIR = find_data_dir()
jprint(f"data dir: {DATA_DIR}")

train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
jprint(f"train {train.shape}   test {test.shape}")
jprint(f"train columns: {list(train.columns)}")
''')


# ----------------------------------------------------------------- 4. validation
md(r'''
## 3. Validation cell — shape, target, and the measured constants

Asserted against the values in `research/00_dataset_analysis.md`. A silently wrong
notebook is the worst outcome, so this runs **before** any modelling and every
number is cross-checked rather than assumed.
''')

code(r'''
TARGET = "satisfaction"
ID_COL = "id"

EXPECT_TRAIN_ROWS = 699_635
EXPECT_TEST_ROWS  = 299_844
EXPECT_POS_RATE   = 0.443573      # 0.44357272006117476, matches sample_submission

RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness",
]
# The 4 pre-flight digital touchpoints -- the only columns where the invalid
# rating 0 concentrates (99.7% / 92.5% / 69.7% / 61.5%).
DIGITAL_COLS = [
    "Ease of Online booking", "Inflight wifi service",
    "Departure/Arrival time convenient", "Online boarding",
]
PHYSICAL_COLS = [c for c in RATING_COLS if c not in DIGITAL_COLS]
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = ["Age", "Flight Distance", "Departure Delay in Minutes",
        "Arrival Delay in Minutes"]

# ------------------------------------------------------------------ assertions
assert len(train) == EXPECT_TRAIN_ROWS, f"train rows {len(train)} != {EXPECT_TRAIN_ROWS}"
assert len(test)  == EXPECT_TEST_ROWS,  f"test rows  {len(test)}  != {EXPECT_TEST_ROWS}"
assert TARGET in train.columns, "target column missing"
assert ID_COL in train.columns and ID_COL in test.columns, "id column missing"
assert train.shape[1] == 23 and test.shape[1] == 22, \
    f"unexpected column counts {train.shape[1]} / {test.shape[1]}"

# ratings must be 0-5 (NOT 1-5) -- the 0 is the synthetic artifact of Finding 1
for c in RATING_COLS:
    lo, hi = train[c].min(), train[c].max()
    assert 0 <= lo and hi <= 5, f"{c} out of the expected 0-5 range: [{lo}, {hi}]"
assert (train[RATING_COLS] == 0).any().any(), "expected rating zeros to be present"

# no duplicate ids, no train/test id overlap (Finding 2)
assert train[ID_COL].is_unique and test[ID_COL].is_unique, "duplicate ids"
assert not set(train[ID_COL]) & set(test[ID_COL]), "train/test id overlap"

# NaN budget: ONLY the delay column is allowed to carry missing values
nan_cols = {c: int(n) for c, n in train.isna().sum().items() if n > 0}
assert set(nan_cols) == {"Arrival Delay in Minutes"}, \
    f"unexpected NaN columns in raw train: {nan_cols}"
jprint(f"[ok] raw train NaN: {nan_cols}")
jprint(f"[ok] rating range  : [{min(train[c].min() for c in RATING_COLS)}, "
       f"{max(train[c].max() for c in RATING_COLS)}]  (0-5, zero is the artifact)")

# the strong structure from Finding 1: all-4-digital-zero rows are 94.4% satisfied
_nzd = (train[DIGITAL_COLS] == 0).sum(axis=1)
_raw_sat = train[TARGET].astype(str).str.lower().map({"true": 1, "false": 0})
_nzd_dist = _nzd.value_counts().sort_index().to_dict()
_rate_all4 = float(_raw_sat[_nzd == 4].mean()) if (_nzd == 4).any() else float("nan")
jprint(f"[info] n_zero_digital distribution: {_nzd_dist}")
jprint(f"[info] label rate where all 4 digital cols are 0: {_rate_all4:.4f} "
       f"(base rate {EXPECT_POS_RATE:.4f})")
assert _nzd_dist.get(0, 0) + sum(v for k, v in _nzd_dist.items() if k > 0) == len(train)
''')


# ----------------------------------------------------------------- 5. target
md(r'''
## 4. Target normalisation

`satisfaction` arrives as bool or as the strings `"True"` / `"False"` depending on
the pandas version. Both are mapped to `int8`; the positive rate is asserted at
0.443573.
''')

code(r'''
def normalise_target(s):
    """VERIFIED copy of research/_shared_features.py::normalise_target."""
    if s.dtype == bool:
        return s.astype("int8")
    return (s.astype(str).str.strip().str.lower()
             .map({"true": 1, "false": 0}).astype("int8"))

y = normalise_target(train[TARGET]).values
assert y.dtype == np.int8, y.dtype
assert set(np.unique(y)) <= {0, 1}, "target is not binary"

pos_rate = float(y.mean())
jprint(f"target dtype   : {y.dtype}")
jprint(f"positive rate  : {pos_rate:.15f}   (sample_submission ships exactly this)")
assert abs(pos_rate - 0.443573) < 1e-5, f"positive rate {pos_rate} != 0.443573"
assert pos_rate > 0.40 and pos_rate < 0.50, "positive rate outside the expected band"

# class_weight=None is deliberate: 44% positive is mild, and reweighting would
# push probabilities away from the true prior -- log loss punishes that directly.
CLASS_WEIGHT = None
jprint("class_weight   : None (reweighting would break calibration)")
''')


# ----------------------------------------------------------------- 6. features
md(r'''
## 5. Feature engineering — embedded **exactly** from `research/_shared_features.py`

Reproduced verbatim (with `zero_mode='KEEP'`) so that this model's OOF vector
stays comparable with Models 1–4 in the ensemble. No new features are invented
here: a feature that exists in one model and not another would make the blend
weights meaningless.

**`zero_mode='KEEP'` is the deliberate departure for this model** (see the header).
Consequence to be aware of: because `mean_digital` masks zeros *by construction*,
the `KEEP` path still yields NaN in **four** columns, not one —

| column | train NaN | cause |
|---|---|---|
| `Arrival Delay in Minutes` | 292 | genuinely missing in the source |
| `total_delay` | 292 | derived from the above |
| `delay_x_class` | 292 | derived from the above |
| `mean_digital` | 2,811 | mean of an empty set (all 4 digital cols are 0) |

All four are imputed with the **training-fold median inside the fold loop**.
''')

code(r'''
def add_features(df, zero_mode="nan"):
    """VERIFIED copy of research/_shared_features.py::add_features.

    zero_mode:
      'nan'   -> rating 0 becomes NaN (LightGBM / CatBoost / XGBoost).
      'keep'  -> leave 0 as a genuine level. USED HERE (ExtraTrees): sklearn
                 trees cannot route NaN values, and random split thresholds
                 already find threshold structure inside the observed range.
    """
    df = df.copy()

    # --- Group A: the digital-zeros artifact -------------------------
    # computed BEFORE any 0 is nulled out
    zero_mask = (df[RATING_COLS] == 0)
    df["n_zero_digital"] = (df[DIGITAL_COLS] == 0).sum(axis=1).astype("int8")
    df["n_zero_total"] = zero_mask.sum(axis=1).astype("int8")
    df["no_digital"] = (df["n_zero_digital"] == 4).astype("int8")
    for c in DIGITAL_COLS:
        df["absent_" + c.split()[0].lower()] = (df[c] == 0).astype("int8")

    if zero_mode == "nan":
        df[RATING_COLS] = df[RATING_COLS].mask(zero_mask)

    # --- Group B: service aggregates ---------------------------------
    # computed on the 0-as-missing view regardless of zero_mode, so the
    # aggregates mean the same thing for every model
    r = df[RATING_COLS].mask(zero_mask)
    df["mean_rating"] = r.mean(axis=1)
    df["n_low"] = (r <= 2).sum(axis=1).astype("int8")
    df["n_high"] = (r >= 4).sum(axis=1).astype("int8")
    df["min_rating"] = r.min(axis=1)
    df["max_rating"] = r.max(axis=1)
    df["mean_digital"] = df[DIGITAL_COLS].mask(
        df[DIGITAL_COLS] == 0).mean(axis=1)
    df["mean_physical"] = df[PHYSICAL_COLS].mean(axis=1)

    # --- Group C: distance / delay / interaction ----------------------
    df["is_long_haul"] = (df["Flight Distance"] > 1200).astype("int8")
    df["is_business_travel"] = (df["Type of Travel"] == "Business travel").astype("int8")
    df["is_business_class"] = (df["Class"] == "Business").astype("int8")
    # the decisive interaction: personal travel is flat at ~0.10 across ALL
    # distances, business travel climbs 0.449 -> 0.780
    df["dist_x_business"] = df["Flight Distance"] * df["is_business_travel"]
    df["age_sq"] = df["Age"] ** 2
    df["age_65p"] = (df["Age"] > 65).astype("int8")

    df["total_delay"] = (df["Departure Delay in Minutes"]
                         + df["Arrival Delay in Minutes"])
    # 90.8% / 91.5% of delays are exactly 0; a true 0 is a distinct state
    df["dep_delay_free"] = (df["Departure Delay in Minutes"] == 0).astype("int8")
    df["arr_delay_free"] = (df["Arrival Delay in Minutes"] == 0).astype("int8")
    df["delay_x_class"] = df["total_delay"] * df["is_business_class"]

    return df


jprint("building features (zero_mode='KEEP') ...")
t0 = time.perf_counter()
train_f = add_features(train.drop(columns=[TARGET]), zero_mode="KEEP")
test_f  = add_features(test,                            zero_mode="KEEP")
jprint(f"  done in {time.perf_counter() - t0:.1f}s   "
       f"train_f {train_f.shape}  test_f {test_f.shape}")

# Concat before one-hot so train and test provably share identical columns.
both = pd.concat([train_f, test_f], axis=0, ignore_index=True)
n_train_rows = len(train_f)

# `id` is the only column dropped here. The categoricals are KEPT at this stage
# because get_dummies consumes them -- dropping them first would silently remove
# Gender / Customer Type / Type of Travel / Class from the feature matrix.
DROP = [ID_COL]
base_feats = [c for c in both.columns if c not in DROP]
assert all(c in base_feats for c in CATS), \
    f"categoricals missing before one-hot: {[c for c in CATS if c not in base_feats]}"
jprint(f"feature columns before one-hot: {len(base_feats)}")

# sklearn has NO native categorical support -> one-hot. drop_first=True gives
# k-1 columns per categorical (2+2+2+3 -> 5 extra), keeping the matrix small.
t0 = time.perf_counter()
X_all = pd.get_dummies(both[base_feats], columns=CATS,
                       drop_first=True, dtype=np.float32)
X_all = X_all.astype(np.float32)
jprint(f"one-hot + cast   : {time.perf_counter() - t0:.1f}s   -> {X_all.shape}")
del both, train_f, test_f

X_train_all = X_all.iloc[:n_train_rows]
X_test      = X_all.iloc[n_train_rows:].reset_index(drop=True)
del X_all

FEATURE_NAMES = list(X_train_all.columns)
jprint(f"final matrix     : train {X_train_all.shape}  test {X_test.shape}")
jprint(f"memory (float32) : {(X_train_all.memory_usage(deep=True).sum()
                             + X_test.memory_usage(deep=True).sum()) / 1e6:.0f} MB")
assert not any(c in FEATURE_NAMES for c in [TARGET]), "target leaked into features"
assert ID_COL not in FEATURE_NAMES, "id must not be a feature (corr with target 0.0001)"
assert not any(c in FEATURE_NAMES for c in CATS), \
    "raw categorical columns should be consumed by the one-hot"
# drop_first=True -> (2-1)+(2-1)+(2-1)+(3-1) = 5 extra columns.
_oh = [c for c in FEATURE_NAMES if c not in base_feats]
assert len(_oh) == 5, f"expected exactly 5 one-hot columns, got {len(_oh)}: {_oh}"
assert X_train_all.shape[1] == len(FEATURE_NAMES)
assert all(np.issubdtype(dt, np.floating) for dt in X_train_all.dtypes), \
    f"non-float dtypes remain: {set(map(str, X_train_all.dtypes))}"
jprint(f"[ok] one-hot columns ({len(_oh)}): {_oh}")
''')

md(r'''
### NaN inventory before imputation (this is what the fold-median imputer must cover)
''')

code(r'''
nan_before = {c: int(n) for c, n in X_train_all.isna().sum().items() if n > 0}
nan_test  = {c: int(n) for c, n in X_test.isna().sum().items() if n > 0}
jprint(f"train NaN columns ({len(nan_before)}): {nan_before}")
jprint(f"test  NaN columns ({len(nan_test)}): {nan_test}")

# These four are exactly the four documented in section 5.
assert set(nan_before) == {"Arrival Delay in Minutes", "mean_digital",
                           "total_delay", "delay_x_class"}, \
    f"unexpected NaN columns: {sorted(nan_before)}"
assert nan_before["Arrival Delay in Minutes"] == 292, nan_before
assert nan_before["mean_digital"] == 2_811, nan_before
assert nan_before["total_delay"] == nan_before["delay_x_class"] == 292

jprint("\n[ok] NaN inventory matches the research notes exactly.")
jprint("[note] These are imputed with the TRAINING-FOLD median inside the fold")
jprint("       loop -- never a global median, which would leak fold statistics.")
''')


# ----------------------------------------------------------------- 7. folds
md(r'''
## 6. Fold assignment — identical across all six models

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Model 6 blends these
OOF vectors; if any model used different folds the fitted blend weights would be
meaningless. A fingerprint of the split is printed so a reviewer can confirm the
assignment matches the other notebooks.
''')

code(r'''
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# Materialise the split once so the exact same object drives the sweep, the CV
# loop, and the OOB sanity run.
FOLDS = list(skf.split(np.zeros(len(y)), y))
_sizes = [len(va) for _, va in FOLDS]
_rates = [float(y[va].mean()) for _, va in FOLDS]
# Cheap per-fold fingerprint: a checksum over the validation indices, so a
# reviewer can confirm this split matches the other notebooks without printing
# 140k numbers. Uses element-wise ops -> a single int at the end.
def _fingerprint(va):
    return int(np.sum(va.astype(np.int64) + 1) % 1000003)
_fps = [_fingerprint(va) for _, va in FOLDS]

jprint("fold | train rows | valid rows | pos rate | fingerprint")
for k, (tr_i, va_i) in enumerate(FOLDS):
    jprint(f"  {k}  |  {len(tr_i):>9,} |  {len(va_i):>9,}  |  "
           f"{_rates[k]:.6f}  |  {_fps[k]}")

assert sum(_sizes) == len(y), "folds must partition the training set"
assert max(_sizes) - min(_sizes) <= 1, "stratified folds must be near-equal"
# every row predicted exactly once
_all_va = np.concatenate([va for _, va in FOLDS])
assert len(np.unique(_all_va)) == len(y), "OOF rows are not a partition"
jprint("\n[ok] folds partition all rows exactly once; stratification preserved "
       f"(pos rate spread {max(_rates) - min(_rates):.2e}).")
''')


# ----------------------------------------------------------------- 8. helper
md(r'''
## 7. Fit / predict helper with **in-fold** median imputation

The imputer is fitted on `Xtr` only and then applied to `Xva` and `Xtest`.
This is the genuine leakage vector flagged for this model: a global median would
carry fold-1 statistics into fold-0's validation score.
''')

code(r'''
def fit_predict(Xtr, ytr, Xva, Xtest, params, seed=SEED, want_oob=False):
    """Fit ExtraTrees on (Xtr, ytr); return (proba on Xva, proba on Xtest).

    The median imputer is fitted INSIDE this call, on Xtr alone.
    `want_oob` flips bootstrap=True so sklearn permits oob_score; the caller
    must treat the returned OOB number as a diagnostic for that variant only.
    """
    imp = SimpleImputer(strategy="median")          # fitted on Xtr ONLY
    Xtr_i = imp.fit_transform(Xtr)
    Xva_i = imp.transform(Xva) if Xva is not None else None
    Xte_i = imp.transform(Xtest) if Xtest is not None else None

    p = dict(params)
    if want_oob:
        p["bootstrap"] = True                       # sklearn requires it for OOB
        p["oob_score"] = True

    clf = ExtraTreesClassifier(
        n_jobs=-1,
        random_state=seed,
        class_weight=CLASS_WEIGHT,
        **p,
    )
    t0 = time.perf_counter()
    clf.fit(Xtr_i, ytr)
    fit_s = time.perf_counter() - t0

    p_va = clf.predict_proba(Xva_i)[:, 1] if Xva is not None else None
    t1 = time.perf_counter()
    p_te = clf.predict_proba(Xte_i)[:, 1] if Xtest is not None else None
    pred_s = time.perf_counter() - t1

    oob = None
    if want_oob and hasattr(clf, "oob_score_"):
        # oob_decision_function_[:, 1] is the out-of-bag positive-class vote
        oob = clf.oob_decision_function_[:, 1]

    return p_va, p_te, oob, fit_s, pred_s

jprint("[ok] fit_predict() ready -- imputer fitted on Xtr only, per call.")
''')


# ----------------------------------------------------------------- 9. sweep
md(r'''
## 8. Hyperparameter sweep — budgeted, because a full sweep is not affordable

Measured on 12 cores: **500 trees on 699,635 rows costs ~283 s** at
`max_features='sqrt'` and **~718 s** at `0.3`. The full grid
(4 `min_samples_leaf` × 3 `max_features` × 5 folds × 500 trees) is therefore
**many hours**, not minutes.

The sweep instead runs on a **stratified subsample with an independent holdout**
and a reduced `n_estimators`, in **two stages**:

- **Stage A** sweeps `min_samples_leaf` ∈ {1, 5, 20, 50} at the cheapest
  `max_features='sqrt'`. This is the axis the plan calls decisive, so it is
  always covered in full.
- **Stage B** sweeps `max_features` ∈ {'sqrt', 0.3, 0.5} at the Stage-A winner.

Staging matters: a single nested loop that runs out of budget mid-way reports
whichever cell it reached, which answers a question nobody asked. If Stage B is
cut short the notebook keeps `'sqrt'` — the plan's Stage-1 default, a safe
fallback rather than a wrong answer. Then §9 calibrates real per-tree cost on the
actual fold and picks `n_estimators` to fit the remaining budget.

**`min_samples_leaf` is the parameter that decides whether this model is useful**
— 1 → 5 → 20 → 50. Larger leaves cut variance and usually improve OOF despite a
worse training fit. `max_features` follows the plan: `'sqrt'` → `0.3` → `0.5`.
''')

code(r'''
MSL_GRID = [1, 5, 20, 50]
MF_GRID  = ["sqrt", 0.3, 0.5]
SWEEP_SUBSAMPLE = 150_000      # rows used to RANK configs
SWEEP_EST        = 100         # trees during ranking only
SWEEP_HOLDOUT    = 0.15

sweep_budget = BUDGET_S * SWEEP_FRAC
jprint(f"sweep budget: {sweep_budget:.0f}s on a {SWEEP_SUBSAMPLE:,}-row subsample, "
       f"{SWEEP_EST} trees, {SWEEP_HOLDOUT:.0%} holdout")

# Stratified subsample + INDEPENDENT holdout, so the sweep score is not an OOF
# score and cannot contaminate the real CV in section 9.
sss = StratifiedShuffleSplit(n_splits=1, test_size=SWEEP_HOLDOUT,
                             random_state=SEED)
sub_rel, hold_rel = next(sss.split(np.zeros(len(y)), y))
_sub_idx = sub_rel[:SWEEP_SUBSAMPLE]

X_sub_raw  = X_train_all.iloc[_sub_idx]
y_sub      = y[_sub_idx]
X_hold_raw = X_train_all.iloc[hold_rel]
y_hold     = y[hold_rel]
jprint(f"  sweep train {X_sub_raw.shape}  sweep holdout {X_hold_raw.shape}")

sweep_rows = []
t_sweep0 = time.perf_counter()
_sweep_over = [False]

def _try_cfg(msl, mf, tag):
    """Score one config on the sweep holdout. Records it; respects the budget."""
    if time.perf_counter() - t_sweep0 > sweep_budget:
        _sweep_over[0] = True
        return None
    params = {"n_estimators": SWEEP_EST, "min_samples_leaf": msl,
              "max_features": mf, "min_samples_split": 2,
              "max_depth": None, "bootstrap": False}
    p_hold, _, _, fit_s, pred_s = fit_predict(
        X_sub_raw, y_sub, X_hold_raw, None, params)
    auc = roc_auc_score(y_hold, p_hold)
    sweep_rows.append({"stage": tag, "min_samples_leaf": msl,
                       "max_features": mf, "holdout_auc": auc, "fit_s": fit_s})
    jprint(f"  [{tag}] msl={msl:<3} max_features={str(mf):<6} "
           f"holdout AUC={auc:.6f}  fit={fit_s:5.1f}s  predict={pred_s:4.1f}s")
    return auc

# ---- Stage A: min_samples_leaf, the axis the plan calls decisive -----------
# Run at the cheapest max_features ('sqrt') so this axis is always fully
# covered even on a tight budget. A sweep that dies partway through a nested
# loop would otherwise report a winner from whichever cell it happened to reach
# first -- an answer to a question nobody asked.
jprint(f"\n--- Stage A: min_samples_leaf at max_features='sqrt' ---")
_auc_by_msl = {}
for msl in MSL_GRID:
    a = _try_cfg(msl, "sqrt", "A")
    if a is not None:
        _auc_by_msl[msl] = a
    if _sweep_over[0]:
        break

if not _auc_by_msl:
    raise SystemExit("Sweep Stage A produced no rows -- raise EXTRA_BUDGET_S.")

BEST_MSL_A = max(_auc_by_msl, key=_auc_by_msl.get)
jprint(f"[stage A] best min_samples_leaf = {BEST_MSL_A} "
       f"(AUC {_auc_by_msl[BEST_MSL_A]:.6f})")

# ---- Stage B: max_features, at the Stage-A winner -------------------------
# Second is deliberate: if the budget runs out here we simply keep 'sqrt',
# which is the plan's Stage-1 default -- a safe fallback, not a wrong answer.
jprint(f"\n--- Stage B: max_features at min_samples_leaf={BEST_MSL_A} ---")
_auc_by_mf = {"sqrt": _auc_by_msl[BEST_MSL_A]}
for mf in MF_GRID:
    if mf == "sqrt":
        continue
    a = _try_cfg(BEST_MSL_A, mf, "B")
    if a is not None:
        _auc_by_mf[mf] = a
    if _sweep_over[0]:
        jprint("[budget] Stage B cut short -- falling back to max_features='sqrt'.")
        break

sweep_df = pd.DataFrame(sweep_rows).sort_values("holdout_auc", ascending=False)
jprint("\n--- sweep ranking (holdout AUC, subsample) ---")
jprint(sweep_df.to_string(index=False))

BEST_MSL = max(_auc_by_msl, key=_auc_by_msl.get)
BEST_MF = max(_auc_by_mf, key=_auc_by_mf.get)
_n_msl_done = len(_auc_by_msl)
if _n_msl_done < len(MSL_GRID):
    jprint(f"\n[warn] only {_n_msl_done}/{len(MSL_GRID)} min_samples_leaf levels "
           f"were measured (msl={sorted(_auc_by_msl)}). The winner is the best of "
           f"those tried, NOT a proven optimum over the full grid. Raise "
           f"EXTRA_BUDGET_S to complete the sweep.")
else:
    jprint("\n[ok] all min_samples_leaf levels measured.")
jprint(f"[selected] min_samples_leaf={BEST_MSL} (Stage A, "
       f"{_n_msl_done}/{len(MSL_GRID)} levels)  max_features={BEST_MF} (Stage B)")
jprint(f"[budget]   sweep used {time.perf_counter() - t_sweep0:.0f}s "
       f"of {sweep_budget:.0f}s")
''')


# ----------------------------------------------------------------- 10. calibrate
md(r'''
## 9. Calibrate `n_estimators` against the real fold, then run 5-fold CV

A short timed fit on the **actual** fold-0 training rows gives a genuine
cost-per-tree figure, so `n_estimators` is chosen to fit the remaining budget
rather than being hardcoded to 500. If the machine is fast the full 500 is used;
on a 4-core Kaggle CPU it lands lower, which is the honest trade.

`n_estimators` is also the *variance-reduction* lever for ExtraTrees, so fewer
trees costs a little accuracy — the reason the budget is a named, tunable knob
(`EXTRA_BUDGET_S`) rather than a hidden compromise.
''')

code(r'''
FINAL_PARAMS_BASE = {
    "min_samples_leaf": BEST_MSL,
    "max_features": BEST_MF,
    "min_samples_split": 2,
    "max_depth": None,          # plan: leave None, control complexity via msl
    "bootstrap": False,         # production model, per plan
}

# --- timed probe on the real fold-0 training split -------------------------
probe_tr = FOLDS[0][0]
PROBE_EST = 30
p_probe, _, _, probe_fit_s, _ = fit_predict(
    X_train_all.iloc[probe_tr], y[probe_tr], None, None,
    dict(FINAL_PARAMS_BASE, n_estimators=PROBE_EST))
cost_per_tree_fold = probe_fit_s / PROBE_EST
jprint(f"probe: {PROBE_EST} trees on {len(probe_tr):,} rows -> {probe_fit_s:.1f}s "
       f"=> {cost_per_tree_fold:.3f} s/tree/fold")
jprint(f"        ({N_CPUS} logical CPUs; a 4-core Kaggle CPU will be slower)")

# --- choose n_estimators ---------------------------------------------------
cv_budget      = BUDGET_S * CV_FRAC
n_folds        = N_SPLITS
PRED_FACTOR    = 0.25     # predict_proba cost as a fraction of fit cost
TEST_EXTRA     = 1.6     # test set (300k) is larger than a valid fold (140k)
per_fit_unit   = cv_budget / (n_folds + 1.0)     # +1 for the OOB sanity run
per_tree_all   = cost_per_tree_fold * (1 + PRED_FACTOR * (n_folds + TEST_EXTRA) / (n_folds + 1))
affordable_n   = int(per_fit_unit / per_tree_all)
SAFETY         = 1.15    # timings are not perfectly linear in n_estimators

ladder = [500, 450, 400, 350, 300, 250, 200, 150, 120]
N_EST = next((n for n in ladder if n * SAFETY <= affordable_n), 0)

if N_EST == 0:
    N_EST = N_ESTIMATORS_MIN
    jprint(f"[warn] even {N_EST} trees exceeds the budget "
           f"(affordable={affordable_n}); running the floor. Raise EXTRA_BUDGET_S.")
else:
    jprint(f"budget allows ~{affordable_n} trees -> using n_estimators={N_EST}"
           + ("" if N_EST == N_ESTIMATORS_MAX else
              f"  (cap {N_ESTIMATORS_MAX} not affordable at this budget)"))

FINAL_PARAMS = dict(FINAL_PARAMS_BASE, n_estimators=N_EST)
jprint(f"final params: {FINAL_PARAMS}")
''')


# ----------------------------------------------------------------- 11. CV
md(r'''
## 10. 5-fold cross-validation — the real OOF vector

Each fold: fit on 4/5, predict the held-out fifth (OOF) and the test set
(fold-averaged). The imputer is refitted per fold. Per-fold AUC is printed
alongside the mean because fold σ is the error bar — the measured reference for
this repo is σ ≈ 0.0007, so **a gain under 0.0015 is noise**.
''')

code(r'''
# Initialized to NaN, NOT zero. The assertion below reads "a fold did not
# complete", but with a zero-filled array an unfilled row is 0.0 and not NaN, so
# that assert could never fire -- a guard that cannot fail is decoration. NaN
# makes a skipped fold loud. (A genuine 0.0 prediction is still possible here:
# ExtraTrees with min_samples_leaf=1 puts whole pure leaves at exactly 0.0, and
# those come from p_va, not from this initialisation, so they are unaffected.)
oof    = np.full(len(y), np.nan, dtype=np.float64)
test_pred_folds = np.full((N_SPLITS, len(X_test)), np.nan, dtype=np.float64)

fold_auc, fold_ll, fold_acc, fold_secs = [], [], [], []
t_cv = time.perf_counter()

for k, (tr_i, va_i) in enumerate(FOLDS):
    jprint(f"\n--- fold {k} ---  train {len(tr_i):,}  valid {len(va_i):,}")
    p_va, p_te, _, fit_s, pred_s = fit_predict(
        X_train_all.iloc[tr_i], y[tr_i],
        X_train_all.iloc[va_i], X_test,
        FINAL_PARAMS)

    oof[va_i] = p_va
    test_pred_folds[k] = p_te

    a = roc_auc_score(y[va_i], p_va)
    l = log_loss(y[va_i], np.clip(p_va, 1e-7, 1 - 1e-7))
    c = accuracy_score(y[va_i], (p_va >= 0.5))
    fold_auc.append(a); fold_ll.append(l); fold_acc.append(c); fold_secs.append(fit_s)
    jprint(f"  AUC {a:.6f}   logloss {l:.6f}   acc {c:.6f}   "
           f"fit {fit_s:.0f}s  predict {pred_s:.0f}s")

    if time.perf_counter() - t_cv > cv_budget * 1.5:
        # Silent truncation here would hand Model 6 an OOF vector that is wrong
        # for the un-run folds -- exactly the failure the whole repo is guarding
        # against. Fail loudly and refuse to write the artifacts instead.
        raise RuntimeError(
            f"CV exceeded 1.5x its budget after fold {k} "
            f"({time.perf_counter() - t_cv:.0f}s > {cv_budget * 1.5:.0f}s). "
            f"Raise EXTRA_BUDGET_S, or accept fewer n_estimators. Refusing to "
            f"write a partial OOF vector -- Model 6 would blend it silently."
        )

test_pred = test_pred_folds.mean(axis=0)

assert not np.isnan(oof).any(), (
    f"OOF has {int(np.isnan(oof).sum()):,} unfilled rows -- a fold did not "
    f"complete. Refusing to write a partial vector: Model 6 globs oof_*.npy and "
    f"would blend this silently.")
assert np.isfinite(test_pred).all(), "test predictions contain NaN/inf"
jprint(f"\n[ok] CV complete in {time.perf_counter() - t_cv:.0f}s "
       f"(total elapsed {elapsed():.0f}s)")

fold_summary = pd.DataFrame({
    "fold": range(N_SPLITS), "auc": fold_auc, "logloss": fold_ll,
    "acc": fold_acc, "fit_seconds": fold_secs,
})
jprint("\n" + fold_summary.to_string(index=False))
''')


# ----------------------------------------------------------------- 12. metrics
md(r'''
## 11. Headline metrics — **both** candidate metrics, plus accuracy

The official metric for S6E10 is **ROC AUC**, confirmed 2026-10-01 from the
competition's Evaluation tab (tag `Roc Auc Score`): *"Submissions are evaluated on area
under the ROC curve between the predicted probability and the observed target."*
`log_loss` and accuracy are still reported because log loss is the sharper per-fold
diagnostic, but only the ranking scores.

`sample_submission.csv` ships the constant 0.44357272006117476 — the exact train prior —
which is what ruled out accuracy before the page could be read: a flat prior ranks as a
tie and scores 0.5 AUC.

**Measured context for this model:** ExtraTrees came in at 0.9937 Pearson correlation
with LightGBM and an optimal blend weight of **0.00** — every non-zero weight made both
metrics worse. It is kept because `oof_extratrees.npy` lets Model 6 *report* that
redundancy rather than assume it, not because it is expected to add anything.
''')

code(r'''
OOF_AUC  = float(roc_auc_score(y, oof))
OOF_LL   = float(log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7)))
OOF_ACC  = float(accuracy_score(y, (oof >= 0.5)))
AUC_SD   = float(np.std(fold_auc, ddof=1))

jprint("=" * 62)
jprint("MODEL 5 — ExtraTrees   out-of-fold results (5-fold, seed 42)")
jprint("=" * 62)
jprint(f"  OOF ROC AUC     : {OOF_AUC:.6f}   (fold sd {AUC_SD:.6f})")
jprint(f"  OOF log loss    : {OOF_LL:.6f}")
jprint(f"  OOF accuracy    : {OOF_ACC:.6f}   (threshold 0.5)")
jprint(f"  OOF mean pred   : {oof.mean():.6f}   (prior {y.mean():.6f})")
jprint(f"  n_estimators    : {N_EST}")
jprint(f"  min_samples_leaf: {BEST_MSL}   max_features: {BEST_MF}")
jprint("=" * 62)

# Calibration sanity: if the metric turns out to be log loss, a well-behaved
# model should not be wildly over- or under-confident.
bins = np.linspace(0, 1, 11)
bin_idx = np.clip(np.digitize(oof, bins) - 1, 0, 9)
jprint("\ncalibration (predicted decile -> observed rate, count):")
for b in range(10):
    m = bin_idx == b
    if m.sum():
        jprint(f"  [{bins[b]:.1f},{bins[b+1]:.1f})  n={m.sum():>7,}  "
               f"pred {oof[m].mean():.4f}  actual {y[m].mean():.4f}")

jprint("\nREFERENCE — measured LightGBM baseline (research/model_6_ensemble_plan.md):")
jprint("  AUC 0.958954 | logloss 0.226485 | acc 0.926459 | fold sd 0.000689")
jprint(f"  ExtraTrees gap: {OOF_AUC - 0.958954:+.6f} AUC")
jprint("  A deficit of 0.005-0.015 is EXPECTED and is the point of this model:")
jprint("  it buys decorrelation for Model 6, not standalone accuracy.")
jprint(f"  Decision bar: a change under {2 * max(AUC_SD, 1e-4):.4f} AUC is noise.")
''')


# ----------------------------------------------------------------- 13. oob
md(r'''
## 12. OOB sanity check

A **separate** `bootstrap=True` run, because `oob_score=True` with
`bootstrap=False` raises in scikit-learn:

> `ValueError: Out of bag estimation only available if bootstrap=True`

Running the production model with `bootstrap=True` just to get the OOB number
would silently change the model (bootstrap changes the fit), so the diagnostic
gets its own fit on fold 0's training rows. It is a *sanity check only* — the
authoritative number is the §11 CV.
''')

code(r'''
t_oob = time.perf_counter()
_, _, oob_vec, oob_fit_s, _ = fit_predict(
    X_train_all.iloc[probe_tr], y[probe_tr], None, None,
    FINAL_PARAMS, want_oob=True)

jprint(f"OOB run: bootstrap=True, n_estimators={N_EST}, "
       f"fit {oob_fit_s:.0f}s")
assert oob_vec is not None, "OOB vector missing"

mask = ~np.isnan(oob_vec)          # rows never left out of their own bootstrap
oob_auc = roc_auc_score(y[probe_tr][mask], oob_vec[mask])
oob_ll  = log_loss(y[probe_tr][mask], np.clip(oob_vec[mask], 1e-7, 1 - 1e-7))
jprint(f"  in-bag-sample coverage : {mask.mean():.4f}")
jprint(f"  OOB AUC                : {oob_auc:.6f}")
jprint(f"  OOB log loss           : {oob_ll:.6f}")
jprint(f"  fold-0 CV AUC          : {fold_auc[0]:.6f}")
jprint(f"  difference             : {oob_auc - fold_auc[0]:+.6f}")
jprint("\nThe two use different estimators (bootstrap changes the fit) and")
jprint("different held-out sets, so they should land close but need not match.")
jprint(f"[budget] OOB check used {time.perf_counter() - t_oob:.0f}s")
''')


# ----------------------------------------------------------------- 14. artifacts
md(r'''
## 13. Artifacts — OOF vector, test vector, submission

Saved to `/kaggle/working/`. The OOF vector is what Model 6 consumes; it must
come from the **same fold assignment and row order** as Models 1–4, which §6
guarantees.
''')

code(r'''
WORKING = "/kaggle/working"
os.makedirs(WORKING, exist_ok=True)

# EXACTLY one OOF vector and one test vector. This dict previously also wrote
# oof_model5_extratrees.npy and test_model5_extratrees.npy as "aliases", and
# because Model 6 discovers members by globbing oof_*.npy, it matched BOTH and
# handed ExtraTrees double blend weight -- silently, with no error raised.
# Model 6 now de-duplicates by content hash as a backstop, but the rule is one
# file per tag. See research/INTERFACE.md rule 1.
ARTIFACTS = {
    "oof_extratrees.npy":            oof.astype(np.float32),
    "test_extratrees.npy":           test_pred.astype(np.float32),
    "y_train.npy":                   y.astype(np.int8),
}
for name, arr in ARTIFACTS.items():
    path = os.path.join(WORKING, name)
    np.save(path, arr)
    jprint(f"  saved {name:<28} {arr.shape} {arr.dtype}")

# ------------------------------------------------------------- submission CSV
sub = pd.DataFrame({
    ID_COL: test[ID_COL].values,
    TARGET: np.clip(test_pred, 1e-7, 1 - 1e-7),   # PROBABILITY, not a label
})
assert len(sub) == EXPECT_TEST_ROWS
assert sub[ID_COL].is_unique, "submission ids must be unique"
assert sub[TARGET].between(0, 1).all(), "satisfaction must be a probability"
assert not sub[TARGET].isna().any(), "submission contains NaN"

SUB_PATH = os.path.join(WORKING, "submission.csv")
sub.to_csv(SUB_PATH, index=False)
# Same bytes under a name that says which model made it. Kaggle scores
# submission.csv and nothing else; this copy is for comparing the six locally.
sub.to_csv(os.path.join(WORKING, "Model_5_submission.csv"), index=False)
jprint(f"\n  saved submission.csv        {sub.shape}")
jprint(sub.head(3).to_string(index=False))
jprint(f"\n  mean submitted probability : {sub[TARGET].mean():.6f}  "
       f"(train prior {y.mean():.6f})")

run_meta = {
    "model": "ExtraTreesClassifier",
    "seed": SEED, "n_splits": N_SPLITS,
    "zero_mode": "KEEP",
    "n_estimators": int(N_EST),
    "min_samples_leaf": int(BEST_MSL),
    "max_features": BEST_MF if isinstance(BEST_MF, str) else float(BEST_MF),
    "class_weight": None,
    "oof_auc": round(OOF_AUC, 6), "oof_logloss": round(OOF_LL, 6),
    "oof_accuracy": round(OOF_ACC, 6), "fold_auc_sd": round(AUC_SD, 6),
    "oob_auc_fold0": round(float(oob_auc), 6),
    "budget_seconds": BUDGET_S,
    "cpus": N_CPUS, "device": DEVICE,
    "total_seconds": round(elapsed(), 1),
    "lgbm_baseline_auc": 0.958954,
}
with open(os.path.join(WORKING, "model5_extratrees_meta.json"), "w") as f:
    json.dump(run_meta, f, indent=2)
jprint("  saved model5_extratrees_meta.json")
''')


# ----------------------------------------------------------------- 15. ensemble
md(r'''
## 14. Handoff to Model 6 — decorrelation check

Model 5 earns its place only if the blend improves. This block correlates the OOF
vector against any other model's OOF file already present in `/kaggle/working/`
and runs a one-line blend test. It is **optional** — it skips cleanly when the
other models have not been run yet, so this notebook stands alone.
''')

code(r'''
def _find_oof():
    """Locate other models' OOF vectors, if they have been run."""
    found = {}
    if os.path.isdir(WORKING):
        for f in sorted(os.listdir(WORKING)):
            if not f.endswith(".npy"):
                continue
            if f.startswith("oof_") and "extratrees" not in f:
                found[f] = os.path.join(WORKING, f)
    return found

others = _find_oof()
if not others:
    jprint("[info] no other OOF vectors in /kaggle/working yet -- skipping the")
    jprint("       decorrelation check. Run Models 1-4 first, then re-run this cell.")
else:
    jprint(f"{'model':<34} {'AUC':>9} {'corr w/ ET':>12} {'blend AUC':>11}")
    jprint("-" * 70)
    for name, path in others.items():
        try:
            v = np.load(path).ravel()
        except Exception as e:
            jprint(f"{name:<34} could not load: {e}")
            continue
        if len(v) != len(y):
            jprint(f"{name:<34} length {len(v)} != {len(y)} -- FOLD MISMATCH, skipped")
            continue
        a_other = roc_auc_score(y, v)
        c = float(np.corrcoef(oof, v)[0, 1])
        # equal-weight probability blend, evaluated honestly on the OOF matrix
        b = 0.5 * oof + 0.5 * v
        jprint(f"{name:<34} {a_other:>9.6f} {c:>12.4f} "
               f"{roc_auc_score(y, b):>11.6f}")

    jprint("\nAn equal-weight blend is a diagnostic, NOT the submission --")
    jprint("Model 6 fits proper non-negative weights on the OOF matrix.")

jprint(f"\nExtraTrees vs LightGBM baseline gap: {OOF_AUC - 0.958954:+.6f} AUC")
jprint("Expected: modest negative. Positive blend contribution is the real test.")
''')


# ----------------------------------------------------------------- 16. summary
md(r'''
## 15. Summary

*Filled from the measured run above.*

''')

code(r'''
jprint("=" * 70)
jprint("MODEL 5 — ExtraTrees  |  FINAL SUMMARY")
jprint("=" * 70)
jprint(f"  OOF ROC AUC   : {OOF_AUC:.6f}  +/- {AUC_SD:.6f} (fold sd)")
jprint(f"  OOF log loss  : {OOF_LL:.6f}")
jprint(f"  OOF accuracy  : {OOF_ACC:.6f}")
jprint(f"  vs LightGBM   : {OOF_AUC - 0.958954:+.6f}  (baseline 0.958954)")
jprint("-" * 70)
jprint(f"  n_estimators  : {N_EST}   (affordable at {BUDGET_S:.0f}s budget on "
       f"{N_CPUS} CPUs)")
jprint(f"  min_samples_leaf {BEST_MSL}, max_features {BEST_MF}")
jprint(f"  zero_mode     : KEEP  (sklearn trees cannot route NaN)")
jprint(f"  class_weight  : None")
jprint(f"  runtime       : {elapsed():.0f}s total")
jprint("-" * 70)
jprint("  VERDICT: this model is expected to LOSE to LightGBM standalone.")
jprint("  Its job is decorrelation. Keep it only if Model 6's blend improves;")
jprint("  if the blend gain is under 2x fold sd, drop it -- that is a valid result.")
jprint("=" * 70)
''')


nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.0"},
}
nbformat_version = nbf.validate(nb)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"WROTE {OUT}")
print(f"nbformat version {nbformat_version}")
print(f"cells: {len(nb.cells)} "
      f"({sum(c.cell_type == 'markdown' for c in nb.cells)} md, "
      f"{sum(c.cell_type == 'code' for c in nb.cells)} code)")