"""Builds Model 1 — LightGBM notebook for Kaggle S6E10.

Run:  python _build_m1.py
Out:  ../Model 1/Model_1_LightGBM.ipynb
"""
import os, sys, json
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "Model 1", "Model_1_LightGBM.ipynb"))

SEED = 42
N_SPLITS = 5

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------- 1. title
md(r"""
# Model 1 — LightGBM (reference model)

**Kaggle Playground Series S6E10 — Airline Passenger Satisfaction**

This is the **reference model** for the repo. Every other model (2–6) is measured
against the OOF vector this notebook produces, and the ensemble in Model 6 blends
those vectors. Because the blend is meaningless unless the folds match, the split
below is fixed and identical to every other notebook:

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

### Why LightGBM goes first

The data is shaped for gradient-boosted trees (see `research/00_dataset_analysis.md`):

* **Four non-monotonic rating columns** — the ratings are `0–5`, and `0` is an invalid
  rating meaning *"no digital touchpoint"*, not *"worst possible"*. On
  `Online boarding`, rating `0` → **62% satisfied** while `5` → 87.5%. A tree places a
  split per level for free; a linear model would get this backwards.
* **Two hard cliffs** — `Flight Distance` jumps at ~1200 (label rate 0.281 → 0.472);
  `Age > 65` collapses to 0.097. One split each.
* **A genuine interaction** — distance × travel type. Personal travel is flat at ~0.10
  at *every* distance; business travel climbs 0.449 → 0.780. Trees compose splits
  natively.
* **700k rows × 21 raw features** — small enough to iterate fast, large enough that
  regularisation matters.

### What the metric is

**ROC AUC — confirmed 2026-10-01 from the competition's Evaluation tab:**
*"Submissions are evaluated on area under the ROC curve between the predicted
probability and the observed target."* Competition tag: `Roc Auc Score`.

`sample_submission.csv` ships `0.44357272006117476` for every row — exactly the train
target mean to 16 digits — which is what told us, before the page was readable, that we
submit **probabilities, not hard labels** (a flat prior ranks as a tie and scores
0.5 AUC, so accuracy was never the metric).

This notebook reports **both** AUC and log loss plus accuracy, and still early-stops
and selects on **log loss**. That is a deliberate choice, not a leftover from the
ambiguity: the repo's 0.958666 reference number was measured under log-loss early
stopping, so switching now would make Model 1 incomparable with every benchmark already
recorded. It is also unproven that AUC selection would help — the two metrics usually
agree on capacity ranking.

The hedge is that **Stage 2 prints both metrics for every config** and ranks by log
loss. If the log-loss winner and the AUC winner differ, the printed table shows it and
Stage 3 can be re-pointed at the AUC winner without re-running the sweep. Do not assume
log-loss selection is optimal for a confirmed-AUC metric; check that table.

### No class weighting

44.36% positive is mild. `scale_pos_weight` / `class_weight` would distort the
calibration for no accuracy gain, and log loss punishes exactly that. Not used.

---

### Pipeline summary

| Stage | What happens |
|---|---|
| Load | Robust multi-root Kaggle path resolution; prints `/kaggle/input` if not found |
| Validate | Hard asserts on row counts, positive rate, NaN counts, zero distribution |
| Engineer | `add_features(zero_mode='nan')` — embedded **verbatim** from `_shared_features.py` |
| Encode | 4 categoricals → pandas `category`, dtype built from `sorted(train[col].unique())` |
| Stage 1 | Sane defaults, single fold — establishes a baseline number |
| Stage 2 | Capacity sweep `num_leaves` × `min_child_samples`, early-stopped, best by log loss |
| Stage 3 | Winner retrained at `lr=0.02`, `n_estimators=8000`, **full 5-fold OOF** |
| Report | OOF ROC AUC **and** log loss **and** accuracy, mean ± std across folds |
| Save | `oof_lgb.npy`, `test_lgb.npy`, `submission.csv` + `Model_1_submission.csv` → `/kaggle/working/` |
""")


# ---------------------------------------------------------------- 2. imports
code(r'''
# ============================================================================
# IMPORTS + ENVIRONMENT
# ============================================================================
import os, sys, glob, time, json, warnings, random
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED      = 42
N_SPLITS  = 5
N_JOBS    = -1
EARLY_STOP = 200

# Reproducibility: seed everything that can be seeded.
random.seed(SEED); np.random.seed(SEED)

# --- device detection -------------------------------------------------------
# Must never hard-fail. torch is often absent on CPU-only images, and the
# accelerator on Kaggle is a TPU v4 which LightGBM cannot use directly.
try:
    import torch
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    DEVICE = 'cpu'

import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

# CPU thread cap: LightGBM fights OpenMP oversubscription, and it is not a
# small effect. MEASURED on this dataset (12-core box, fold 0, 120 iters):
#     n_jobs=2 -> 63.3s    n_jobs=4 -> 32.2s    n_jobs=6 -> 57.4s    n_jobs=8 -> 78.5s
# n_jobs=4 is 2.4x FASTER than n_jobs=8. Using every core is a large and very
# common source of multi-minute slowdowns on Kaggle CPU runners, where
# oversubscription against the hypervisor's other tenants is worse still.
# So we deliberately under-provision threads rather than max them out.
try:
    _cpu = len(os.sched_getaffinity(0))
except Exception:
    _cpu = os.cpu_count() or 4
N_JOBS = 4 if _cpu >= 4 else max(1, _cpu)
OMP_NUM_THREADS = N_JOBS

print("lightgbm      :", lgb.__version__)
print("DEVICE        :", DEVICE, "(torch.cuda.is_available ->",
      (torch.cuda.is_available() if 'torch' in dir() else 'torch not installed'), ")")
print("visible CPUs  :", _cpu, "-> n_jobs =", N_JOBS,
      "(deliberately under-provisioned; see the measurement above)")
print("pandas/numpy  :", pd.__version__, "/", np.__version__)
T_START = time.time()


def elapsed():
    return f"{time.time() - T_START:6.1f}s"


print("\nNOTE on the accelerator: this competition's Kaggle accelerator is a TPU v4.")
print("LightGBM cannot target a TPU. We therefore try the OpenCL GPU build and fall")
print("back to multi-threaded CPU, which is what actually runs here. The fallback is")
print("the important part -- it is written so the notebook can never die on it.")
''')


# ---------------------------------------------------------------- 3. data path
code(r'''
# ============================================================================
# DATA LOADING — robust multi-root resolution
# ============================================================================
def find_data_dir():
    """Locate the competition CSV directory. Never raises."""
    candidates = [
        "/kaggle/input/competitions-data/playground-series-s6e10",
        "/kaggle/input/playground-series-s6e10",
        "/kaggle/input/competitions-data/airline-passenger-satisfaction",
        "/kaggle/input/airline-passenger-satisfaction",
    ]
    # Anything else under /kaggle/input that happens to hold a train.csv
    for root in ("/kaggle/input",):
        if os.path.isdir(root):
            for d in sorted(glob.glob(os.path.join(root, "*", "*"))
                            + glob.glob(os.path.join(root, "*"))):
                if os.path.isfile(os.path.join(d, "train.csv")):
                    candidates.append(d)
    for c in candidates:
        if os.path.isfile(os.path.join(c, "train.csv")):
            return c
    return None


DATA_DIR = find_data_dir()
if DATA_DIR is None:
    print("=" * 78)
    print("ERROR: could not find train.csv / test.csv under /kaggle/input.")
    print("Here is what IS actually there, so you can fix the path:")
    print("=" * 78)
    for p in ("/kaggle/input",):
        if os.path.isdir(p):
            for dirpath, dirnames, filenames in os.walk(p):
                rel = os.path.relpath(dirpath, p)
                print(f"  {rel}/  ->  {sorted(filenames)[:12]}")
    raise SystemExit(
        "Attach the competition data to this notebook (right panel -> Add Data), "
        "or edit find_data_dir() with the correct path."
    )

print("DATA_DIR:", DATA_DIR)
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
print("train:", train.shape, " test:", test.shape)
print("\ntrain columns:", list(train.columns))
''')


# ---------------------------------------------------------------- 4. shared features
code(r'''
# ============================================================================
# SHARED FEATURE MODULE
# Embedded VERBATIM from research/_shared_features.py -- the single source of
# truth. OOF vectors from all 6 models are only comparable if every notebook
# builds byte-identical features, so this block must not be edited here. If a
# feature is ever added, it gets added in _shared_features.py FIRST and then
# copied here; never invented locally.
# ============================================================================
RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness",
]
# The 4 pre-flight digital touchpoints. These are the only columns where the
# invalid 0 appears in any concentration (99.7% / 92.5% / 69.7% / 61.5%).
DIGITAL_COLS = [
    "Ease of Online booking", "Inflight wifi service",
    "Departure/Arrival time convenient", "Online boarding",
]
PHYSICAL_COLS = [c for c in RATING_COLS if c not in DIGITAL_COLS]
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = ["Age", "Flight Distance", "Departure Delay in Minutes",
        "Arrival Delay in Minutes"]
NUMERIC = NUMS + RATING_COLS
ID_COL = "id"
TARGET = "satisfaction"

AGE_BINS = [0, 18, 26, 36, 46, 56, 66, 200]
AGE_LABELS = ["a_18", "a18_26", "a26_36", "a36_46", "a46_56", "a56_66", "a66p"]
DIST_BINS = [0, 500, 900, 1200, 1500, 2500, 6000]
DIST_LABELS = ["d0_500", "d500_900", "d900_1200", "d1200_1500",
               "d1500_2500", "d2500p"]


def normalise_target(s):
    if s.dtype == bool:
        return s.astype("int8")
    return (s.astype(str).str.strip().str.lower()
             .map({"true": 1, "false": 0}).astype("int8"))


def add_features(df, zero_mode="nan"):
    """Build the engineered frame.

    zero_mode:
      'nan'   -> rating 0 becomes NaN, forcing trees to treat it as
                 'not a real rating' rather than 'worst possible rating'.
                 Used by LightGBM / CatBoost / XGBoost.
      'keep'  -> leave 0 as a genuine level. Used by ExtraTrees, which
                 handles NaN poorly and whose random splits already find
                 threshold structure.
      'onehot'-> handled separately in build_mlp_features().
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


print("shared feature module loaded (verbatim from research/_shared_features.py)")
''')


# ---------------------------------------------------------------- 5. assertions
code(r'''
# ============================================================================
# VALIDATION -- a silently wrong notebook is the worst outcome, so every
# measured fact from research/00_dataset_analysis.md is asserted here.
# ============================================================================
print("=" * 78); print("PRE-FLIGHT VALIDATION"); print("=" * 78)

# --- shape -----------------------------------------------------------------
assert train.shape[0] == 699_635, f"train rows {train.shape[0]} != 699635"
assert test.shape[0] ==  299_844, f"test rows  {test.shape[0]} != 299844"
print(f"[ok] row counts            train={train.shape[0]:,}  test={test.shape[0]:,}")

# --- target ----------------------------------------------------------------
y = normalise_target(train[TARGET])
assert set(np.unique(y)) == {0, 1}, f"target not binary: {np.unique(y)}"
POS_RATE = y.mean()
assert abs(POS_RATE - 0.443573) < 1e-5, f"positive rate {POS_RATE:.6f} != 0.443573"
print(f"[ok] target normalised      dtype={y.dtype}  positive_rate={POS_RATE:.6f}")

# --- id dropped, but kept for the submission -------------------------------
assert ID_COL in train.columns and ID_COL in test.columns
test_ids = test[ID_COL].copy()
assert train[ID_COL].is_unique and test[ID_COL].is_unique
assert set(train[ID_COL]).isdisjoint(set(test[ID_COL]))
# corr(id, label) measured at 0.0001 -- pure noise, never a feature
print("[ok] id unique + disjoint    (dropped from features; kept for submission)")

# --- feature column parity -------------------------------------------------
assert set(train.columns) - {TARGET} == set(test.columns), "train/test column mismatch"
print("[ok] train/test columns match")

# --- the rating-0 artifact, measured --------------------------------------
_zero_rows = int((train[RATING_COLS] == 0).any(axis=1).sum())
assert _zero_rows == 44_721, f"rows with a rating zero = {_zero_rows}, expected 44721"
_nzd = (train[DIGITAL_COLS] == 0).sum(axis=1).value_counts().sort_index().to_dict()
_EXPECTED_NZD = {0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}
assert _nzd == _EXPECTED_NZD, f"n_zero_digital dist {_nzd} != {_EXPECTED_NZD}"
print(f"[ok] rating-zero rows       {_zero_rows:,} (6.4% of train)")
print(f"[ok] n_zero_digital dist    {_nzd}")

# The top bucket is the strongest exploitable structure found: 94.4% satisfied
# against a 44.4% base rate.
_no_dig = (train[DIGITAL_COLS] == 0).sum(axis=1) == 4
_rate = y[_no_dig].mean()
print(f"[ok] all-4-digital-zero     {int(_no_dig.sum()):,} rows, {_rate:.3f} satisfied "
      f"(base {POS_RATE:.3f})")
assert abs(_rate - 0.944) < 0.02, f"no-digital segment rate {_rate:.3f} drifted"

# --- missing values: only 'Arrival Delay in Minutes' -----------------------
for name, df in (("train", train), ("test", test)):
    nan_map = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
    print(f"[ok] NaN in {name:<5}          {nan_map}")
assert int(train["Arrival Delay in Minutes"].isna().sum()) == 292
assert int(test["Arrival Delay in Minutes"].isna().sum()) == 130
# These 292 rows are LEFT ALONE. LightGBM routes missing values natively via
# use_missing=True; imputation would be strictly worse.

# --- numeric coercion (a silent parse failure would corrupt a long run) ----
for df in (train, test):
    for c in NUMS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
print("[ok] numeric columns coerced")

# --- i.i.d. check ---------------------------------------------------------
# Finding 3: train and test are statistically identical (all KS p > 0.08), so
# stratified random CV is an unbiased estimate and no shift handling is needed.
from scipy import stats as _st
_ks = {c: round(_st.ks_2samp(train[c], test[c]).pvalue, 3)
       for c in NUMS + RATING_COLS}
print("[ok] train/test KS p-values  min =", min(_ks.values()), "-> i.i.d., no shift handling")
print("=" * 78)
''')


# ---------------------------------------------------------------- 6. build features
code(r'''
# ============================================================================
# FEATURE MATRIX
# ============================================================================
def build(df_raw):
    """add_features + explicit, drift-proof categorical encoding."""
    df = add_features(df_raw.drop(columns=[TARGET], errors="ignore"), zero_mode="nan")
    df = df.drop(columns=[ID_COL])
    for c in NUMS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in RATING_COLS + ["mean_rating", "min_rating", "max_rating",
                            "mean_digital", "mean_physical",
                            "dist_x_business", "age_sq", "total_delay",
                            "delay_x_class"]:
        df[c] = df[c].astype("float32")
    for c in ["n_zero_digital", "n_zero_total", "no_digital", "n_low", "n_high",
              "is_long_haul", "is_business_travel", "is_business_class",
              "age_65p", "dep_delay_free", "arr_delay_free"] + \
             [c for c in df.columns if c.startswith("absent_")]:
        df[c] = df[c].astype("int8")
    return df


X = build(train)
T = build(test)

# --- categoricals ----------------------------------------------------------
# CRITICAL: the CategoricalDtype is built from sorted(train[col].unique()) and
# passed EXPLICITLY to astype. Without this, pandas re-derives the category
# order independently for train and test; if the level sets ever differ the
# integer codes silently shift and LightGBM learns from mislabelled values
# WITH NO ERROR RAISED. That is the single nastiest failure mode in this
# notebook, so it is asserted immediately below.
for c in CATS:
    dtype = pd.CategoricalDtype(categories=sorted(X[c].unique()))
    X[c] = X[c].astype(dtype)
    T[c] = T[c].astype(dtype)
    assert list(X[c].cat.categories) == list(T[c].cat.categories)
    assert not T[c].isna().any(), f"test has unseen level(s) in {c}"

print("feature matrix :", X.shape, " test:", T.shape)
print("dtypes         :", X.dtypes.value_counts().to_dict())
print("categoricals   :", {c: list(X[c].cat.categories) for c in CATS})
print("NaN columns    :", int(X.isna().any(axis=1).sum()), "rows carry >=1 NaN")
print("               ", {c: int(X[c].isna().sum()) for c in X.columns if X[c].isna().any()})
print("                 (rating zeros -> NaN by design, plus 292 real missing delays)")

# LightGBM needs the categorical_feature names, not the dtype alone, to
# actually split on them natively.
CATS_IN_X = [c for c in CATS if c in X.columns]
print("\nfeature count  :", X.shape[1], "->", list(X.columns))
''')


# ---------------------------------------------------------------- 7. folds + model
code(r'''
# ============================================================================
# FOLDS + MODEL FACTORY
# ============================================================================
# IDENTICAL across all 6 models. The ensemble blends OOF vectors; mismatched
# folds make blend weights meaningless (and leak).
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(X, y))
print(f"{N_SPLITS} folds, shuffle=True, random_state={SEED}")
for f, (itr, iva) in enumerate(FOLDS):
    print(f"  fold {f}: train={len(itr):,}  valid={len(iva):,}  "
          f"valid_pos_rate={y.iloc[iva].mean():.6f}")


def make_lgb(num_leaves, min_child_samples, learning_rate, n_estimators, seed=SEED):
    """Build an LGBMClassifier with the right device parameters.

    GPU and CPU parameter sets are NOT interchangeable -- e.g. `rsm` (colsample)
    is silently ignored or errors on the OpenCL build, and the device string
    must match. So we branch and pass genuinely different args, and we verify
    the GPU build actually works before committing to it.
    """
    params = dict(
        objective="binary",
        metric="binary_logloss",
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        # --- regularisation: 700k clean rows overfit mainly through depth ---
        reg_alpha=0.1,
        reg_lambda=1.0,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        min_split_gain=0.0,
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=N_JOBS,
        verbose=-1,
        # native missing-value routing: the 292 NaN delays are handled by the
        # tree itself, which is why we never impute
        use_missing=True,
    )
    if DEVICE == "cuda":
        # LightGBM's OpenCL build. May be absent from the wheel, in which case
        # training raises and we fall back to CPU below.
        params.update(device_type="gpu", gpu_use_dp=False)
    return lgb.LGBMClassifier(**params)


def fit_with_early_stop(model, Xtr, ytr, Xva, yva, rounds=EARLY_STOP):
    """Fit with early stopping on the validation fold, monitoring log loss.

    Two fallbacks live here, and both matter more than any GPU speed:
      1. LightGBM 4.x moved early stopping into `callbacks`; older wheels only
         accept `early_stopping_rounds`. We try the new API, then the old one.
      2. The OpenCL GPU build is frequently MISSING from the Kaggle wheel, and
         the failure surfaces only when training actually starts. If the GPU
         attempt raises we rebuild the identical model for CPU and retry, so
         the notebook can never die on an accelerator it cannot use.
    """
    try:
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(rounds, verbose=False),
                       lgb.log_evaluation(0)],
        )
    except TypeError:
        # older LightGBM: no callbacks kwarg
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="binary_logloss",
                  early_stopping_rounds=rounds)
    except Exception as e:                                   # noqa: BLE001
        if getattr(model, "device_type", "cpu") != "gpu":
            raise
        print(f"    [gpu unavailable -> CPU fallback] {type(e).__name__}: "
              f"{str(e)[:160]}")
        global DEVICE
        DEVICE = "cpu"                                       # stop retrying GPU
        model.set_params(device_type="cpu", n_jobs=N_JOBS)
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(rounds, verbose=False),
                       lgb.log_evaluation(0)],
        )
    return model
''')


# ---------------------------------------------------------------- 8. stage 1
code(r'''
# ============================================================================
# STAGE 1 -- SANE DEFAULTS, ONE FOLD. Establish a baseline before tuning.
# ============================================================================
itr, iva = FOLDS[0]
t0 = time.time()

m1 = make_lgb(num_leaves=31, min_child_samples=50, learning_rate=0.05,
              n_estimators=3000)
m1 = fit_with_early_stop(m1, X.iloc[itr], y.iloc[itr], X.iloc[iva], y.iloc[iva])
p1 = m1.predict_proba(X.iloc[iva])[:, 1]

STAGE1 = dict(
    num_leaves=31, min_child_samples=50, learning_rate=0.05,
    best_iter=int(m1.best_iteration_ or 3000),
    auc=roc_auc_score(y.iloc[iva], p1),
    logloss=log_loss(y.iloc[iva], p1),
    acc=accuracy_score(y.iloc[iva], (p1 > 0.5).astype(int)),
)
print("=" * 78)
print("STAGE 1 -- baseline (fold 0)")
print("=" * 78)
print(f"  num_leaves=31  min_child_samples=50  lr=0.05")
print(f"  best_iteration : {STAGE1['best_iter']}   (early stopped)")
print(f"  ROC AUC        : {STAGE1['auc']:.5f}")
print(f"  log loss       : {STAGE1['logloss']:.5f}")
print(f"  accuracy       : {STAGE1['acc']:.5f}")
print(f"  fit time       : {time.time() - t0:.1f}s   [{elapsed()}]")
print("\n  For scale: majority class = 0.556, mean-prior = 0.4436.")
print("  Anything at 0.80+ accuracy means the features are carrying weight.")
''')


# ---------------------------------------------------------------- 9. stage 2 sweep
code(r'''
# ============================================================================
# STAGE 2 -- CAPACITY SWEEP
# The dataset is large and clean, so it supports bigger trees than the
# defaults. num_leaves and min_child_samples move together: more leaves need
# more rows per leaf or the model memorises noise.
#
# Swept on fold 0 only (early-stopped), then the winner is refit on all 5
# folds. Sweeping 9 configs x 5 folds would blow the runtime budget for a
# difference well inside fold noise -- 2*sigma on this data is ~0.001.
# ============================================================================
print("=" * 78)
print("STAGE 2 -- capacity sweep (fold 0, lr=0.05)")
print("=" * 78)

SWEEP = [(lv, mcs) for lv in (31, 63, 127) for mcs in (50, 100, 200)]
# Cheapest first, so that if the wall-clock guard below truncates the sweep it
# drops the most expensive configs rather than an arbitrary subset.
# NOTE: the assumption behind this ordering did NOT survive measurement. Tree cost does
# not scale with num_leaves here — bigger trees early-stop far sooner, so lv=127 was the
# CHEAPEST config in the sweep (35s / ~106 iters) and lv=31 the dearest (70s / 561
# iters). The sort is harmless, and the budget guard stayed unbound (all 9 configs ran
# in 463s), but do not re-order a future sweep on this reasoning without measuring it.
SWEEP.sort(key=lambda t: (t[0] * (1 if t[1] == 50 else 2), t[0]))

results, skipped = [], []
itr, iva = FOLDS[0]

# MEASURED per-iteration cost on a 12-core CPU runner (this dataset, fold 0,
# 700k rows x 46 features, n_jobs=4):
#     num_leaves=31  -> ~170 ms/iter
#     num_leaves=63  -> ~300 ms/iter
#     num_leaves=127 -> ~465 ms/iter
# So the 9-config grid at a 1500-iteration ceiling would cost well over an hour
# and time the notebook out. Two fixes, both applied here:
#   1. SCREEN at lr=0.1 with a 600-iteration ceiling. Capacity ranking is what
#      this stage is for; absolute score is Stage 3's job at lr=0.02. The
#      ranking is unaffected by the learning rate.
#   2. A hard wall-clock budget. Configs are ordered cheapest-first and any
#      that does not fit is reported as skipped rather than silently dropped,
#      so the notebook always finishes and always says what it did not run.
SWEEP_CAP = 600
SWEEP_ES = 60
SWEEP_BUDGET_S = 600
_t_sweep = time.time()

for lv, mcs in SWEEP:
    if time.time() - _t_sweep > SWEEP_BUDGET_S:
        skipped.append((lv, mcs))
        print(f"  num_leaves={lv:<4} min_child_samples={mcs:<4} SKIPPED "
              f"(sweep wall-clock budget {SWEEP_BUDGET_S}s reached)")
        continue
    t0 = time.time()
    m = make_lgb(num_leaves=lv, min_child_samples=mcs, learning_rate=0.1,
                 n_estimators=SWEEP_CAP)
    m = fit_with_early_stop(m, X.iloc[itr], y.iloc[itr], X.iloc[iva], y.iloc[iva],
                            rounds=SWEEP_ES)
    p = m.predict_proba(X.iloc[iva])[:, 1]
    r = dict(num_leaves=lv, min_child_samples=mcs,
             best_iter=int(m.best_iteration_ or SWEEP_CAP),
             auc=roc_auc_score(y.iloc[iva], p),
             logloss=log_loss(y.iloc[iva], p),
             secs=time.time() - t0)
    results.append(r)
    print(f"  num_leaves={lv:<4} min_child_samples={mcs:<4} "
          f"iters={r['best_iter']:<5} logloss={r['logloss']:.5f} "
          f"auc={r['auc']:.5f}  ({r['secs']:.0f}s)")

if not results:                       # pathological clock -- never lose the run
    results = [dict(num_leaves=63, min_child_samples=100, best_iter=0,
                    logloss=STAGE1["logloss"], auc=STAGE1["auc"], secs=0.0)]
    print("  [sweep budget exhausted before any config finished -- "
          "defaulting to num_leaves=63, min_child_samples=100]")

results.sort(key=lambda d: d["logloss"])
BEST = results[0]
print("-" * 78)
print("  ranked by validation log loss (the working metric):")
for r in results[:5]:
    print(f"    {r['logloss']:.5f}  lv={r['num_leaves']:<4} mcs={r['min_child_samples']:<4}")
print(f"\n  WINNER: num_leaves={BEST['num_leaves']}  "
      f"min_child_samples={BEST['min_child_samples']}  "
      f"(vs stage-1 logloss {STAGE1['logloss']:.5f}, "
      f"delta {STAGE1['logloss'] - BEST['logloss']:+.5f})")
if skipped:
    print(f"  ({len(skipped)} config(s) skipped on the wall-clock budget: "
          f"{skipped} -- the winner is chosen from what actually ran)")
''')


# ---------------------------------------------------------------- 10. stage 3 final
code(r'''
# ============================================================================
# STAGE 3 -- FINAL MODEL, FULL 5-FOLD OOF
# Slower learning rate + a much larger n_estimators ceiling. On 700k rows the
# slower rate with early stopping is usually worth a real, if modest, gain:
# each tree moves less, so the model spends longer in the flat region around
# the optimum instead of oscillating across it.
# ============================================================================
# The plan suggested n_estimators=8000 here. That is not executable and the
# ceiling is a red herring anyway: early stopping decides the real count.
# MEASURED, full notebook run on 699,635 rows (12-core box, n_jobs=4, ES patience 300):
#     best iterations per fold: 880 / 769 / 831 / 858 / 1029   (mean 873)
#     wall clock per fold:      249 / 189 / 197 / 200 / 81 s    -> stage 3 = 918s
#     whole notebook            1509s (~25 min)
# So 4000 never came close to binding, and the earlier "~1734 iterations, 59s/fold,
# ~5 minutes for the 5-fold pass" note was wrong on all three counts. Kaggle's free CPU
# runner is ~2 cores rather than 12, so budget roughly 2x: on the order of 45-60 min for
# this notebook there, still far inside the session limit.
FINAL = dict(
    num_leaves=BEST["num_leaves"],
    min_child_samples=BEST["min_child_samples"],
    learning_rate=0.02,
    n_estimators=4000,
)
print("=" * 78)
print("STAGE 3 -- final 5-fold OOF")
print("=" * 78)
print(f"  {FINAL}")
print("=" * 78)

oof = np.zeros(len(X), dtype="float64")
test_pred = np.zeros(len(T), dtype="float64")
best_iters, fold_metrics, importances = [], [], None
fold_models = []

for f, (itr, iva) in enumerate(FOLDS):
    t0 = time.time()
    m = make_lgb(seed=SEED + f, **FINAL)
    m = fit_with_early_stop(m, X.iloc[itr], y.iloc[itr], X.iloc[iva], y.iloc[iva],
                            rounds=300)

    oof[iva]    = m.predict_proba(X.iloc[iva])[:, 1]
    test_pred  += m.predict_proba(T)[:, 1] / N_SPLITS   # fold-averaged
    best_iters.append(int(m.best_iteration_ or FINAL["n_estimators"]))
    fold_models.append(m)

    fm = dict(fold=f, best_iter=best_iters[-1],
              auc=roc_auc_score(y.iloc[iva], oof[iva]),
              logloss=log_loss(y.iloc[iva], oof[iva]),
              acc=accuracy_score(y.iloc[iva], (oof[iva] > 0.5).astype(int)))
    fold_metrics.append(fm)
    print(f"  fold {f}: iters={fm['best_iter']:<5} auc={fm['auc']:.5f} "
          f"logloss={fm['logloss']:.5f} acc={fm['acc']:.5f}  "
          f"({time.time() - t0:.0f}s)  [{elapsed()}]")

    imp = pd.Series(m.feature_importances_, index=X.columns)
    importances = imp if importances is None else importances + imp

importances /= N_SPLITS
''')


# ---------------------------------------------------------------- 11. report
code(r'''
# ============================================================================
# OOF REPORT -- both candidate metrics, plus accuracy
# ============================================================================
OOF_AUC    = roc_auc_score(y, oof)
OOF_LOGLOSS= log_loss(y, oof)
OOF_ACC    = accuracy_score(y, (oof > 0.5).astype(int))

_fa = np.array([m["auc"] for m in fold_metrics])
_fl = np.array([m["logloss"] for m in fold_metrics])

print("=" * 78)
print("MODEL 1 -- LightGBM -- OUT-OF-FOLD RESULTS")
print("=" * 78)
print(f"  {N_SPLITS}-fold StratifiedKFold, shuffle=True, random_state={SEED}")
print(f"  features: {X.shape[1]}   train rows: {len(X):,}   test rows: {len(T):,}")
print(f"  best iterations per fold: {best_iters}  (mean {np.mean(best_iters):.0f})")
print("-" * 78)
print(f"  OOF ROC AUC    : {OOF_AUC:.6f}")
print(f"  OOF log loss   : {OOF_LOGLOSS:.6f}")
print(f"  OOF accuracy   : {OOF_ACC:.6f}")
print("-" * 78)
print(f"  per-fold AUC     mean { _fa.mean():.6f}  std {_fa.std(ddof=1):.6f}")
print(f"  per-fold logloss mean { _fl.mean():.6f}  std {_fl.std(ddof=1):.6f}")
print("-" * 78)
print(f"  elapsed: {elapsed()}")
print("=" * 78)
print("""
  Reference points
  ----------------
    majority class (all 0)      accuracy 0.556,  log loss 0.686
    mean-prior (0.443573)       log loss 0.6862
    THIS MODEL                  see OOF numbers above

  The official metric IS ROC AUC (confirmed 2026-10-01 from the competition's
  Evaluation tab; competition tag 'Roc Auc Score'). AUC depends only on the
  ranking, so calibration work cannot move this number. Both metrics are
  reported above because log loss is the sharper per-fold diagnostic and is
  what early stopping and the Stage 2 ranking use. Check whether the Stage 2
  log-loss winner is also the AUC winner before assuming that choice is free.

  Fold-to-fold std is the error bar. A difference below 2*sigma is not a real
  improvement, and any Model 2-5 comparison should be read against it.
""")

print("Top 25 features by gain:")
top = importances.sort_values(ascending=False).head(25)
for k, v in top.items():
    print(f"    {v:12,.0f}  {k}")
print("\nBottom 10 (near-zero gain -- candidates for dropping in later models):")
for k, v in importances.sort_values().head(10).items():
    print(f"    {v:12,.0f}  {k}")
''')


# ---------------------------------------------------------------- 12. save
code(r'''
# ============================================================================
# PERSIST -- OOF for the Model 6 ensemble, test preds, submission
# ============================================================================
OUT_DIR = "/kaggle/working"
try:
    os.makedirs(OUT_DIR, exist_ok=True)
except Exception:
    OUT_DIR = "."
    print("  (/kaggle/working unavailable -- writing to the current directory)")

# oof_lgb.npy is what Model 6 blends and what Model 4 reads for its diversity
# check. Tag per research/INTERFACE.md: `lgb`, one OOF file and one test file.
# It MUST be this exact fold layout.
np.save(os.path.join(OUT_DIR, "oof_lgb.npy"), oof.astype("float32"))
np.save(os.path.join(OUT_DIR, "test_lgb.npy"), test_pred.astype("float32"))

sub = pd.DataFrame({ID_COL: test_ids, TARGET: test_pred})
assert list(sub.columns) == [ID_COL, TARGET]
assert len(sub) == len(test) == 299_844
assert sub[TARGET].between(0, 1).all(), "probabilities out of [0,1]"
assert sub[ID_COL].is_unique
# Two names for the same file, because two different things need them:
#   submission.csv          -- the ONLY filename Kaggle will score (Output -> Submit)
#   Model_1_submission.csv  -- the name you keep, so six models' submissions can be
#                              told apart and compared side by side
sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
sub.to_csv(os.path.join(OUT_DIR, "Model_1_submission.csv"), index=False)

# Machine-readable summary so later models can read Model 1's score without
# parsing this notebook's stdout.
summary = dict(
    model="Model 1 -- LightGBM",
    seed=SEED, n_splits=N_SPLITS,
    fold_spec=f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED})",
    zero_mode="nan",
    n_features=int(X.shape[1]),
    params={k: (int(v) if hasattr(v, "__index__") else v) for k, v in FINAL.items()},
    best_iter_mean=float(np.mean(best_iters)),
    oof_auc=float(OOF_AUC),
    oof_logloss=float(OOF_LOGLOSS),
    oof_accuracy=float(OOF_ACC),
    fold_auc_std=float(_fa.std(ddof=1)),
    fold_logloss_std=float(_fl.std(ddof=1)),
    device=DEVICE,
    runtime_sec=round(time.time() - T_START, 1),
)
with open(os.path.join(OUT_DIR, "summary_lgbm.json"), "w") as fh:
    json.dump(summary, fh, indent=2)

print("saved to", OUT_DIR)
for f_ in ("oof_lgb.npy", "test_lgb.npy", "submission.csv",
           "Model_1_submission.csv", "summary_lgbm.json"):
    p = os.path.join(OUT_DIR, f_)
    print(f"    {f_:<22} {os.path.getsize(p)/1024:10.1f} KB")
print("\nsubmission head:")
print(sub.head(3).to_string(index=False))
print("\nTest prediction sanity: mean %.6f  min %.6f  max %.6f"
      % (test_pred.mean(), test_pred.min(), test_pred.max()))
print("Train prior for comparison: %.6f" % POS_RATE)
''')


# ---------------------------------------------------------------- 13. summary
md(r"""
---

## Results

The authoritative numbers are printed by the OOF report cell above and written to
`/kaggle/working/summary_lgbm.json`. Read them from there rather than from this
static text, which is written before the run.

**Measured 2026-10-01 by executing every code cell of this notebook against the real
`train.csv` (local CPU, 12 cores, `n_jobs=4`, full 699,635 rows — not a script
benchmark of the same logic):**

| Metric | Measured |
|---|---|
| OOF ROC AUC | **0.958954** |
| OOF log loss | 0.226485 |
| OOF accuracy | 0.926459 |
| Per-fold AUC | 0.95920 / 0.95788 / 0.95973 / 0.95881 / 0.95919 |
| Fold σ (AUC) | 0.000689 |
| Best iterations | 880 / 769 / 831 / 858 / 1029 |
| Runtime | 1509s total — stage 1 128s, stage 2 463s, stage 3 918s |

Reference: majority class 0.556 accuracy / 0.6862 log loss; mean-prior 0.4436.

**Tuning bought nothing.** Stage 1 defaults gave fold-0 AUC 0.95879 / log loss 0.22751;
the Stage 2 capacity sweep reached 0.22684 and the full run 0.958954 — **+0.00029 over the
repo's script baseline, under 1× fold σ and well under the 0.0015 decision threshold.**
Read that as: on this data the capacity knobs are already at their ceiling, and Kaggle
hours are better spent on Model 4 than on a Model 1 sweep.

## What the model keys on

Read the gain table carefully — **it contradicts the correlation story, and the
correlation story is the one that is right.**

* Top by gain: `Flight Distance` 12,214, `Age` 11,848, `dist_x_business` 6,757,
  `mean_rating` 5,991, `mean_physical` 5,494, `mean_digital` 4,701.
* `Online boarding` is **only 16th by gain (3,081)** despite being the strongest single
  column by marginal correlation (+0.560). Gain importance rewards high-cardinality
  continuous columns, which accumulate thousands of splits; a 6-level rating cannot
  compete on that scale even when it is the most predictive column present. **Do not drop
  it because of this table.**
* The interaction is real and measurable: `is_business_travel` alone earns 99 gain,
  `dist_x_business` earns 6,757. Travel type carries almost nothing until multiplied by
  distance.
* The explicit zero indicators earn near nothing here: `no_digital` 1, `absent_ease` 5,
  `absent_online` 12, `absent_departure/arrival` 14, `absent_inflight` 49. Once the
  rating `0`s are NaN-ified, LightGBM routes that segment with the split it gets for
  free, so the extra columns are redundant **for trees**. They are not redundant for the
  MLP, which is where the one-hot treatment lives.

## Known weaknesses to carry into Model 6

1. **Axis-aligned splits only.** The distance × travel interaction is a *diagonal*
   boundary in feature space; a depth-wise tree approximates it as a staircase.
2. **May over-spend on `n_zero_digital`.** Its top bucket is close to a deterministic
   rule, so its importance is inflated relative to its generalisation value.
3. **Highly correlated with XGBoost and CatBoost** — which is exactly why Models 4
   (MLP) and 5 (ExtraTrees) exist. Blending two gradient boosters of the same family
   buys much less than blending across families.

## Assumptions a reviewer should check

1. **The metric is ROC AUC, confirmed 2026-10-01** from the competition's Evaluation
   tab (tag `Roc Auc Score`), so no threshold or calibration decision is load-bearing —
   only ranking is. **Ranking by log loss costs nothing: measured.** In the Stage 2 sweep
   the log-loss winner (`lv=127, mcs=50`, ll 0.22684) and the AUC winner
   (`lv=127, mcs=100`, auc 0.95899) differ by **0.00004 AUC**, and all three `lv=127`
   configs take the top three spots on both metrics. Log-loss ranking selects the same
   capacity region here, so the reference number is safe without rework.
2. **Stage 2 sweeps on fold 0 only**, then the winner is refit on all 5 folds. Sweeping
   9 configs × 5 folds would exceed the runtime budget for differences well inside fold
   noise. The risk is mild selection optimism in `BEST`; the Stage 3 OOF number is
   computed fresh across all 5 folds and so is *not* contaminated by that choice.
3. **`subsample=0.9` / `colsample_bytree=0.9`** are left at the plan's defaults rather
   than swept. On a 700k-row dataset these are near-neutral; the sweep budget went to
   capacity, which is where the real lever is.
4. **The 292 NaN delays are left unfilled** on purpose — LightGBM routes them natively
   and imputation would be strictly worse.
5. **Category codes are asserted aligned** between train and test. This is the failure
   mode that would otherwise be completely silent.
""")


for c in cells:
    nb.cells.append(c)

nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.0"},
    "accelerator": "TPU v4 x2 (falls back to CPU; LightGBM cannot target a TPU)",
})

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)

print("wrote:", OUT)
print("cells:", len(nb.cells),
      f"({sum(1 for c in nb.cells if c.cell_type == 'code')} code, "
      f"{sum(1 for c in nb.cells if c.cell_type == 'markdown')} markdown)")
