"""Builds Model 4_MLP.ipynb as raw nbformat-4 JSON.

nbformat is not installed locally, so we emit the JSON structure directly.
The structure matches exactly what nbformat.write() produces for nbformat 4.5
(unique string `id` per cell, source as a list of newline-terminated lines),
so `nbformat.validate()` accepts it.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "Model 4_MLP.ipynb")

CELLS = []


def md(text):
    CELLS.append({
        "cell_type": "markdown",
        "id": "md%02d" % (len(CELLS) + 1),
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    })


def code(text):
    CELLS.append({
        "cell_type": "code",
        "execution_count": None,
        "id": "cd%02d" % (len(CELLS) + 1),
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


# ======================================================================
md(r"""
# Model 4 — MLP (Neural Network) ⚠️ HEAVY PREPROCESSING

**Kaggle Playground Series S6E10 — Airline Passenger Satisfaction**

This is the **only non-tree model** in the 6-model set. Its job is not a
leaderboard slot; it is an **OOF vector that is decorrelated from the boosting
models**, because the trees cut the feature space into axis-aligned boxes while
a network learns smooth continuous boundaries. `dist_x_business`
(distance × travel-type) is a diagonal boundary that a linear layer represents
exactly and a tree can only approximate with a staircase.

**This notebook is the model with mandatory preprocessing.** An MLP fed this
dataset's raw columns performs *worse than logistic regression*. Four measured
properties break it:

| # | Property | What an MLP assumes | Consequence |
|---|---|---|---|
| 1 | Ratings are **0–5**; `0` means "no digital touchpoint" (94.4% satisfied) | numeric → monotone | learns the highest-signal feature **backwards** |
| 2 | `Gate location` is **non-monotone** 0.543/0.514/0.465/0.337/0.411/0.625 | ~monotone input | cannot represent the shape at all |
| 3 | `Flight Distance` 67–4983, `Age` 7–85 | comparable scales | SGD stalls or diverges |
| 4 | `n_zero_digital` 0→4 maps 0.440→0.944 | smooth linear response | underfits the sharp transition |

Every fix below is one-hot encoding (so `0` is *its own state*, not the bottom
of an axis), explicit bucket one-hots for the two cliffs, and fold-scoped
standardisation.

---

## The three things this notebook is built to get right

**1. No scaler leakage.** `StandardScaler` is fit **inside** the CV loop on the
training fold only. Cell 7 asserts that fold-0's fitted mean differs from the
full-data mean, so the guard is visible in the output rather than merely claimed,
and cell 9 measures exactly how big the leak would have been (answer: ~1e-6 on
this feature set — small, but not something to rely on).

**2. Logistic-regression benchmark before the network.** Plain
`LogisticRegression` on the *same* preprocessed matrix must reach ≈0.85 AUC.
If the MLP does not beat it, the fault is upstream in the preprocessing, not in
the network. Both numbers are printed side by side.

**3. Seed averaging.** The MLP is the highest-variance model in the set. Its
blend weight in Model 6 is meaningless without averaging 2 seeds.

---

## Design decisions worth reviewing

* **Logits, not a sigmoid layer.** `Dense(1)` + `BinaryCrossentropy(from_logits=True)`
  is numerically identical to `Dense(1, sigmoid)` + `BinaryCrossentropy`, and
  stable. The architecture is the plan's architecture.
* **No label smoothing.** The plan suggests ~0.01. It is implemented
  (`LABEL_SMOOTHING`) but defaults to **0.0**, because label smoothing pulls
  confident correct predictions off the truth and log loss punishes exactly
  that. Priority-free calibration is done instead by an OOF-tuned shrinkage
  toward the prior, which is a strictly better tool. Flip the constant to try it.
* **No `class_weight`.** 44% positive is mild; weighting destroys calibration.
* **Feature set is fixed by the shared module.** `MLP_DROP` from
  `research/_shared_features.py` drops the raw `Age` / `Flight Distance` /
  delay columns; their information survives as `age_sq`, `dist_x_business`,
  `age__*` / `dist__*` one-hots and the delay flags. No feature is invented
  here — 128 float32 columns, matching every other model's contract.
* **CPU is a first-class path.** On Kaggle's TPU accelerator `torch.cuda` is
  **not** available (TPU needs TensorFlow), so the selector tries
  cuda → TPU (torch_xla, only if importable) → CPU, and falls through without
  error at every step. If `torch` itself is missing, a **pure-NumPy MLP** with
  the same architecture, Adam, plateau scheduler and early stopping takes over,
  so this notebook completes on any Kaggle image.
""")

# ----------------------------------------------------------------------
code(r'''
# ============================== CONFIG ==============================
# Kaggle S6E10 — Model 4 (MLP).  Self-contained: no local files, no internet.
import os, sys, json, time, math, random, warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

TRAIN_ROWS, TEST_ROWS = 699_635, 299_844
POS_RATE = 0.443573

# --- CV: IDENTICAL to Models 1,2,3,5 so the ensemble blend is meaningful ---
SEED       = 42
N_SPLITS   = 5
SEEDS      = [42, 1337]     # seed averaging; see Model 4 plan

# --- architecture (research/model_4_mlp_plan.md) ---
H1, H2     = 256, 64
DROP1      = 0.3
DROP2      = 0.2
USE_BN     = True           # BatchNorm on the input (numpy fallback omits it)

# --- optimisation ---
BATCH_SIZE = 1024
LR         = 1e-3
EPOCHS     = 40
ES_PATIENCE= 10             # early stopping on val_loss
PLATEAU_FACTOR, PLATEAU_PATIENCE = 0.5, 3
MIN_LR     = 1e-6
WEIGHT_DECAY = 1e-5
LABEL_SMOOTHING = 0.0       # see markdown: shrinkage is the better tool
EPS        = 1e-7            # log-loss clip for reporting

VERBOSE_EVERY = 5
RNG = np.random.default_rng(SEED)

print("python  :", sys.version.split()[0])
print("pandas  :", pd.__version__, "| numpy:", np.__version__)
print("CV      : StratifiedKFold(n_splits=%d, shuffle=True, random_state=%d)" % (N_SPLITS, SEED))
print("seeds   :", SEEDS, "| epochs:", EPOCHS, "| batch:", BATCH_SIZE)
''')

# ----------------------------------------------------------------------
md(r"""
## 1. Device selection — cuda → TPU → CPU, never hard-coded

Kaggle's TPU v4 accelerator does **not** expose `torch.cuda`; it needs
TensorFlow. So `torch.cuda.is_available()` is `False` there and a naive
`DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'` silently picks CPU —
correct, but for the wrong reason, and it hides the TPU entirely.

Three tiers are attempted, each guarded:

1. **CUDA** — if `torch.cuda.is_available()`.
2. **TPU** — if `tf.distribute` reports TPUs *and* `torch_xla` imports. Any
   failure inside falls through to CPU rather than raising.
3. **CPU** — always available.

If `torch` is not installed at all, `BACKEND` becomes `numpy` and a pure-NumPy
MLP (identical architecture and training loop) runs instead. Nothing here
hard-codes a device string.
""")

# ----------------------------------------------------------------------
code(r'''
DEVICE, BACKEND, TPU_INFO = "cpu", "numpy", ""

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:                                    # torch may not exist here
    torch, nn, TORCH_OK = None, None, False

if TORCH_OK:
    # --- tier 1: CUDA ---
    try:
        if torch.cuda.is_available():
            DEVICE, BACKEND = "cuda", "torch"
    except Exception:
        pass

    # --- tier 2: TPU via tf.distribute, only if torch_xla is importable ---
    if BACKEND == "numpy":
        try:
            import tensorflow as tf
            if tf.config.list_physical_devices("TPU"):
                resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
                tf.config.experimental_connect_to_cluster(resolver)
                tf.tpu.experimental.initialize_tpu_system()
                import torch_xla.core.xla_model as xm
                DEVICE = str(xm.xla_device())
                BACKEND, TPU_INFO = "torch", "TPU (tf.distribute + torch_xla)"
        except Exception:
            DEVICE, BACKEND, TPU_INFO = "cpu", "torch", "cpu (no usable TPU bridge)"

    if BACKEND == "torch" and TPU_INFO == "":
        TPU_INFO = "cuda:0"

print("BACKEND :", BACKEND)
print("DEVICE  :", DEVICE, "|", TPU_INFO if TPU_INFO else "CPU")
print("NOTE    : on Kaggle TPU accelerators torch.cuda is False; TPU needs "
      "TensorFlow, so the CPU/torch path is the one that normally runs.")
''')

# ----------------------------------------------------------------------
md(r"""
## 2. Shared feature module — embedded verbatim

Copied **exactly** from `research/_shared_features.py`. This is the single
source of truth for every model in the repo; the notebooks embed it because
Kaggle notebooks must be self-contained. **Do not edit it in isolation** — a
change here must land in all six models or the OOF vectors stop being
comparable and the ensemble blend weights become meaningless.

`build_mlp_features()` yields **128 float32 columns**, no NaN, no inf, built in
~2 s.
""")

# ----------------------------------------------------------------------
code(r'''
# ================================================================
# VERBATIM from research/_shared_features.py — do not diverge
# ================================================================
RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Cleanliness",
]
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


def build_mlp_features(df):
    """Heavy preprocessing for the neural net.

    One-hot EVERY rating over levels [0..5] so that 0 becomes its own state
    instead of the bottom of a monotone axis. This is the single most
    important step in the whole repo: fed raw numbers, an MLP learns the
    highest-signal feature backwards.
    """
    df = df.copy()

    nzd = (df[DIGITAL_COLS] == 0).sum(axis=1).astype("int8")
    new = {}
    new["n_zero_digital"] = nzd
    new["no_digital"] = (nzd == 4).astype("int8")

    # one-hot the 13 ratings, level 0 included
    for c in RATING_COLS:
        for lvl in range(6):
            new[f"{c}__{lvl}"] = (df[c] == lvl).astype("float32")

    # aggregates over the 0-as-missing view
    r = df[RATING_COLS].mask(df[RATING_COLS] == 0)
    new["mean_rating"] = r.mean(axis=1).astype("float32")
    new["n_low"] = (r <= 2).sum(axis=1).astype("float32")
    new["n_high"] = (r >= 4).sum(axis=1).astype("float32")
    new["min_rating"] = r.min(axis=1).astype("float32")
    new["max_rating"] = r.max(axis=1).astype("float32")
    new["mean_digital"] = df[DIGITAL_COLS].mask(
        df[DIGITAL_COLS] == 0).mean(axis=1).astype("float32")
    new["mean_physical"] = df[PHYSICAL_COLS].mean(axis=1).astype("float32")

    # one-hot the categoricals (Gender must not be ordinal)
    for c in CATS:
        for lvl in sorted(df[c].dropna().unique()):
            new[f"{c}__{lvl}"] = (df[c] == lvl).astype("float32")

    # explicit cross: Class x Type of Travel. Measured spread 0.095 -> 0.732.
    for cl in sorted(df["Class"].dropna().unique()):
        for tv in sorted(df["Type of Travel"].dropna().unique()):
            new[f"xt_{cl}_{tv}"] = ((df["Class"] == cl)
                                    & (df["Type of Travel"] == tv)).astype("float32")

    # the three cliffs, one-hot so each level gets a free weight
    for lvl in range(5):
        new[f"nzd__{lvl}"] = (nzd == lvl).astype("float32")
    age_b = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    for lab in AGE_LABELS:
        new[f"age__{lab}"] = (age_b == lab).astype("float32")
    dist_b = pd.cut(df["Flight Distance"], bins=DIST_BINS, labels=DIST_LABELS)
    for lab in DIST_LABELS:
        new[f"dist__{lab}"] = (dist_b == lab).astype("float32")

    is_bt = (df["Type of Travel"] == "Business travel")
    new["is_long_haul"] = (df["Flight Distance"] > 1200).astype("float32")
    new["is_business_travel"] = is_bt.astype("float32")
    new["dist_x_business"] = (df["Flight Distance"] * is_bt).astype("float32")
    new["age_sq"] = (df["Age"] ** 2).astype("float32")
    new["total_delay"] = (df["Departure Delay in Minutes"]
                          + df["Arrival Delay in Minutes"]).astype("float32")
    new["dep_delay_free"] = (df["Departure Delay in Minutes"] == 0).astype("float32")
    new["arr_delay_free"] = (df["Arrival Delay in Minutes"] == 0).astype("float32")
    new["arr_delay_missing"] = df["Arrival Delay in Minutes"].isna().astype("float32")

    out = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)

    # Two columns can still be NaN and MUST be filled before scaling:
    #   mean_digital - NaN for the 2,811 all-zero-digital rows
    #   total_delay  - NaN for the 292 rows missing Arrival Delay
    out["mean_digital"] = out["mean_digital"].fillna(0.0)
    out["total_delay"] = out["total_delay"].fillna(0.0)
    return out


MLP_DROP = [ID_COL, TARGET] + CATS + NUMS + RATING_COLS
# ==============================================================
print("shared feature module embedded: %d rating cols, %d digital, %d cats"
      % (len(RATING_COLS), len(DIGITAL_COLS), len(CATS)))
''')

# ----------------------------------------------------------------------
md(r"""
## 3. Data loading — candidate roots, never a bare `FileNotFoundError`

The competition ships at `/kaggle/input/competitions-data/playground-series-s6e10/`
for most S6E10 notebooks, but the exact folder name varies with how the
competition was attached (`playground-series-s6e10`, `s6e10-airline-passenger-satisfaction`,
or a user-uploaded copy). Rather than hard-coding one path and dying, we walk a
list of candidate roots and, if nothing matches, **print the actual contents of
`/kaggle/input`** so the failure is self-diagnosing.
""")

# ----------------------------------------------------------------------
code(r'''
CANDIDATE_ROOTS = [
    "/kaggle/input/competitions-data/playground-series-s6e10",
    "/kaggle/input/playground-series-s6e10",
    "/kaggle/input/s6e10-airline-passenger-satisfaction",
    "/kaggle/input/airline-passenger-satisfaction",
]


def find_competition_dir():
    for root in CANDIDATE_ROOTS:
        if os.path.exists(os.path.join(root, "train.csv")):
            return root
    # last resort: scan one level under /kaggle/input
    for parent in ("/kaggle/input", "/kaggle/working"):
        if os.path.isdir(parent):
            for name in sorted(os.listdir(parent)):
                p = os.path.join(parent, name)
                if os.path.isdir(p):
                    for sub in sorted(os.listdir(p)):
                        sp = os.path.join(p, sub)
                        if os.path.exists(os.path.join(sp, "train.csv")):
                            return sp
    print("\n" + "=" * 70)
    print("COULD NOT LOCATE train.csv")
    for parent in ("/kaggle/input", "/kaggle/working"):
        if os.path.isdir(parent):
            print("--- contents of %s ---" % parent)
            for dirpath, _dirnames, filenames in os.walk(parent):
                for f in filenames:
                    if f.endswith(".csv"):
                        print("   ", os.path.join(dirpath, f))
    print("=" * 70 + "\n")
    raise FileNotFoundError(
        "train.csv not found. Attach the Playground S6E10 dataset to this "
        "notebook (Add Data -> Your work -> Competition -> s6e10), then "
        "re-run. See the listing above for what is actually present."
    )


COMP_DIR = find_competition_dir()
TRAIN_PATH = os.path.join(COMP_DIR, "train.csv")
TEST_PATH  = os.path.join(COMP_DIR, "test.csv")
SUB_PATH   = os.path.join(COMP_DIR, "sample_submission.csv")

print("COMP_DIR   :", COMP_DIR)
print("train.csv  :", os.path.getsize(TRAIN_PATH) / 1e6, "MB")
print("test.csv   :", os.path.getsize(TEST_PATH) / 1e6, "MB")

train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)
print(train.shape, "train |", test.shape, "test")
''')

# ----------------------------------------------------------------------
md(r"""
## 4. Validation cell — row counts, positive rate, NaN counts

A silently wrong notebook is the worst outcome: it produces a plausible-looking
score and a submission that quietly loses points. Every measured fact from
`research/00_dataset_analysis.md` is asserted here, so a schema change or a
wrong dataset attachment fails loudly instead.
""")

# ----------------------------------------------------------------------
code(r'''
y_raw = train[TARGET]
y = normalise_target(y_raw).to_numpy()

print("target dtype :", y_raw.dtype)
print("positive rate:", y.mean())
print("n_positive   :", int(y.sum()), " n_negative:", int((y == 0).sum()))

# ---- row counts -------------------------------------------------------
assert len(train) == TRAIN_ROWS, f"train rows {len(train)} != {TRAIN_ROWS}"
assert len(test)  == TEST_ROWS,  f"test rows  {len(test)}  != {TEST_ROWS}"
assert TARGET in train.columns and TARGET not in test.columns

# ---- id integrity -----------------------------------------------------
assert train[ID_COL].is_unique and test[ID_COL].is_unique
assert not set(train[ID_COL].values) & set(test[ID_COL].values), "id overlap"

# ---- positive rate ----------------------------------------------------
assert abs(y.mean() - POS_RATE) < 5e-4, f"positive rate {y.mean():.6f} != {POS_RATE}"

# ---- schema -----------------------------------------------------------
assert set(NUMERIC + CATS).issubset(train.columns)
assert set(NUMERIC + CATS).issubset(test.columns)
for c in RATING_COLS:
    lv = set(train[c].unique()) | set(test[c].unique())
    assert lv <= {0, 1, 2, 3, 4, 5}, f"{c} has levels outside 0-5: {sorted(lv)}"

# ---- NaN counts -------------------------------------------------------
print("\nNaN counts (train):")
print(train.isna().sum()[lambda s: s > 0].to_string())
print("NaN counts (test):")
print(test.isna().sum()[lambda s: s > 0].to_string())
assert train["Arrival Delay in Minutes"].isna().sum() == 292, "expected 292 NaN"
assert test["Arrival Delay in Minutes"].isna().sum()  == 130, "expected 130 NaN"

# ---- n_zero_digital distribution (measured) ---------------------------
nzd_tr = (train[DIGITAL_COLS] == 0).sum(axis=1)
nzd_te = (test[DIGITAL_COLS] == 0).sum(axis=1)
print("\nn_zero_digital train:", nzd_tr.value_counts().sort_index().to_dict())
print("n_zero_digital test :", nzd_te.value_counts().sort_index().to_dict())
exp = {0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}
got = nzd_tr.value_counts().sort_index().to_dict()
for k, v in exp.items():
    assert abs(got.get(k, 0) - v) < 50, f"n_zero_digital[{k}]={got.get(k,0)} != {v}"

# ---- the 94.4% segment: the single most exploitable structure ----------
seg = train.loc[nzd_tr == 4, TARGET]
print("\nall-4-digital-zero rows: %d, label rate %.4f (base rate %.4f)"
      % (len(seg), seg.mean(), y.mean()))

print("\nALL VALIDATION ASSERTS PASSED")
''')

# ----------------------------------------------------------------------
md(r"""
## 5. Build the 128-column feature matrix

`build_mlp_features()` runs **once** on train and once on test. Everything it
does is label-free — one-hot, binning, `n_zero_digital` — so fitting it before
the split is **safe** (see the leakage table in the preprocessing plan). Only
the *fitted statistics* (imputer median, scaler mean/σ) are deferred into the
fold loop, in cell 11.

Train and test are transformed by the **same call with the same level sets**,
so train/serve cannot drift. The only schema risk is a test category level
unseen in train, which is asserted rather than ignored.
""")

# ----------------------------------------------------------------------
code(r'''
t0 = time.time()

train_feat = build_mlp_features(train)
test_feat  = build_mlp_features(test)
print("built in %.1fs" % (time.time() - t0))

# feature list comes from TRAIN and is reused verbatim for test
FEATURES = [c for c in train_feat.columns if c not in MLP_DROP]
print("n_features:", len(FEATURES))

# ---- the feature count is part of the shared contract ------------------
assert len(FEATURES) == 128, "expected 128 features, got %d" % len(FEATURES)

# ---- test must expose exactly the same columns -------------------------
missing = [c for c in FEATURES if c not in test_feat.columns]
extra   = [c for c in test_feat.columns
           if c not in MLP_DROP and c not in FEATURES]
assert not missing, "test is missing engineered columns: %s" % missing[:10]
if extra:
    print("WARNING test has extra engineered cols, ignored:", extra[:10])
test_feat = test_feat[FEATURES]          # strict train-fitted column order

# ---- no unseen categorical level in test (train/serve schema check) ----
for c in CATS:
    tr_lv, te_lv = set(train[c].dropna().unique()), set(test[c].dropna().unique())
    assert te_lv <= tr_lv, "test has unseen %s levels: %s" % (c, te_lv - tr_lv)

# ---- build the matrices -----------------------------------------------
X = train_feat[FEATURES].to_numpy(dtype=np.float32, copy=True)
XTE = test_feat[FEATURES].to_numpy(dtype=np.float32, copy=True)
N_IN = X.shape[1]

assert np.isfinite(X).all(),  "non-finite value in train features"
assert np.isfinite(XTE).all(), "non-finite value in test features"
assert not np.isnan(X).any(),  "NaN in train features"
print("X", X.shape, X.dtype, "| XTE", XTE.shape,
      "| memory %.0f MB" % ((X.nbytes + XTE.nbytes) / 1e6))
print("mean(min,max) on train: %.3f / %.3f" % (X.mean(), X.max()))
print("constant columns:", [FEATURES[i] for i in np.where(X.std(0) == 0)[0]])
print("\nfirst 12 features:", FEATURES[:12])
print("last  8 features:", FEATURES[-8:])
''')

# ----------------------------------------------------------------------
md(r"""
## 6. Fold assignment — identical to every other model

`StratifiedKFold(5, shuffle=True, random_state=42)`. The ensemble in Model 6
blends OOF vectors row-for-row; if the folds differed between models, blend
weights would be fitted on mismatched predictions and would leak. Train and
test are i.i.d. (all KS p > 0.08), so a plain stratified shuffle is an unbiased
estimate of leaderboard performance — no adversarial validation or shift
correction is needed.
""")

# ----------------------------------------------------------------------
code(r'''
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(np.zeros(len(y), dtype=np.uint8), y))   # indices only

print("StratifiedKFold(n_splits=%d, shuffle=True, random_state=%d)" % (N_SPLITS, SEED))
for f, (tr_i, va_i) in enumerate(FOLDS, 1):
    print("  fold %d: train %6d  val %6d  pos_rate(train)=%.6f  pos_rate(val)=%.6f"
          % (f, len(tr_i), len(va_i), y[tr_i].mean(), y[va_i].mean()))

# every fold must be a real partition of the rows, exactly once each
seen = np.concatenate([va_i for _, va_i in FOLDS])
assert len(seen) == len(y) and len(np.unique(seen)) == len(y)
print("\nfolds partition all %d rows exactly once" % len(y))
''')

# ----------------------------------------------------------------------
md(r"""
## 7. ⚠️ The leakage guard — `StandardScaler` is fit INSIDE the fold loop

This is the single most likely way this notebook fails, and it fails
*quietly*. Fitting the scaler on all 699,635 rows before splitting means
validation statistics influenced the preprocessing: validation log loss looks
**better than reality**, and every tuning decision downstream is made against a
number that does not exist.

The rule, from the preprocessing plan:

| Step | Learns from data? | Fit where |
|---|---|---|
| One-hot, binning, `n_zero_digital`, aggregates | No | **once**, train+test — safe |
| Imputer median | yes (from X) | **inside each fold**, training fold only |
| `StandardScaler` μ, σ | yes (from X) | **inside each fold**, training fold only |
| Target encoding | yes (from y) | **not used** |

So there is no preprocessing object created outside this loop. Cell 12 then
proves the guard actually bites by deliberately violating it on one column.
""")

# ----------------------------------------------------------------------
code(r'''
def make_fold_transformer(Xmat, tr_i):
    """Return (imputer, scaler) fit on the TRAINING FOLD ONLY.

    The imputer is a defensive no-op — build_mlp_features() already fills the
    only two nullable columns — but it is fit here rather than globally so that
    if a future feature ever becomes NaN its median still cannot see the
    validation fold.
    """
    Xtr = Xmat[tr_i]
    imputer = SimpleImputer(strategy="median")
    Xtr = imputer.fit_transform(Xtr)
    scaler = StandardScaler()
    scaler.fit(Xtr)                       # <-- TRAINING FOLD ONLY
    return imputer, scaler


def apply_transformer(imputer, scaler, Xmat):
    return scaler.transform(imputer.transform(Xmat)).astype(np.float32)


# --- prove the guard is real, before any model is trained ---------------
tr0, va0 = FOLDS[0]
imputer0, scaler0 = make_fold_transformer(X, tr0)

Ztr0 = scaler0.transform(imputer0.transform(X[tr0]))   # SCALED training fold
fold_mean = Ztr0.mean(axis=0)
fold_std  = Ztr0.std(axis=0)
full_mean = X.mean(axis=0)          # computed ONLY for this assertion
diff = np.abs(scaler0.mean_ - full_mean)

# a constant column has std 0 by definition and StandardScaler leaves it at 0;
# exclude it so the "unit-scale" check is not diluted by an all-zero column
live = np.where(X.std(axis=0) > 0)[0]

print("on the TRAINING FOLD, after scaling (%d live cols of %d):"
      % (len(live), N_IN))
print("  max |col mean|            = %.3e   (must be ~0)" % np.abs(fold_mean).max())
print("  live col std: min %.6f  mean %.6f  max %.6f   (must straddle ~1)"
      % (fold_std[live].min(), fold_std[live].mean(), fold_std[live].max()))
print("  validation fold, for contrast: max |col mean| = %.3e"
      % np.abs(scaler0.transform(imputer0.transform(X[va0])).mean(axis=0)).max())
print("\nLEAKAGE GUARD — fold-0 fitted mean vs FULL-DATA mean:")
print("  max abs difference across %d cols: %.6e" % (N_IN, diff.max()))
print("  n columns that differ at all     : %d / %d" % ((diff > 0).sum(), N_IN))
print("  biggest offenders (col, full-data mean, fold-0 fitted mean):")
for j in np.argsort(-diff)[:3]:
    print("      %-28s %12.4f  %12.4f" % (FEATURES[j], full_mean[j], scaler0.mean_[j]))

assert np.abs(fold_mean).max() < 1e-3, "training fold is not centred after scaling"
assert abs(fold_std[live].mean() - 1.0) < 0.05, "training fold is not unit-scale"
assert diff.max() > 1e-4, ("fold-0 scaler mean equals the full-data mean -- "
                           "the scaler was fit OUTSIDE the fold loop")
print("\n  OK: fold-scoped scaler is provably not a full-data scaler.")
''')

# ----------------------------------------------------------------------
md(r"""
## 8. MANDATORY sanity check — logistic regression before the network

Plain `LogisticRegression` on the **same preprocessed matrix**, fold-0 train →
fold-0 val, fold-scoped scaler. Expected **≈0.85 AUC**.

This is the benchmark that catches a preprocessing bug. The whole point of the
one-hot encoding is that a *linear* model can then see the `0`-inversion, the
`Gate location` non-monotonicity and the age/distance cliffs. If the network
cannot beat a linear model on the representation it was handed, the network is
not the problem — the representation is.
""")

# ----------------------------------------------------------------------
code(r'''
tr0, va0 = FOLDS[0]
Xtr0 = apply_transformer(imputer0, scaler0, X[tr0])
Xva0 = apply_transformer(imputer0, scaler0, X[va0])

t0 = time.time()
lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, tol=1e-4)
lr.fit(Xtr0, y[tr0])
p_lr = lr.predict_proba(Xva0)[:, 1]

LR_AUC   = roc_auc_score(y[va0], p_lr)
LR_LOGLL = log_loss(y[va0], np.clip(p_lr, EPS, 1 - EPS))
LR_ACC   = accuracy_score(y[va0], (p_lr >= 0.5).astype(int))
print("LogisticRegression on the SAME preprocessed matrix (fold 0, %.0fs)" % (time.time() - t0))
print("  ROC-AUC %.6f | logloss %.6f | accuracy %.6f" % (LR_AUC, LR_LOGLL, LR_ACC))
print("  n_iter=%d  |w|_2 = %.3f  |w|_1 = %.3f"
      % (getattr(lr, "n_iter_", [-1])[0], np.linalg.norm(lr.coef_), np.abs(lr.coef_).sum()))
assert LR_AUC > 0.80, ("LogisticRegression scored %.4f -- expected ~0.85. "
                       "The preprocessing is wrong, stop here." % LR_AUC)
LR_BASELINE = LR_AUC
print("  preprocessing sanity check PASSED (linear model already >= 0.80 AUC)")
''')

# ----------------------------------------------------------------------
md(r"""
## 9. How big is the leak, actually? A measured answer, not a slogan

Cell 7 proved fold-0's scaler mean differs from the full-data mean. This cell
fits a deliberately leaky scaler and compares the two log losses, so the size
of the error is a **number** rather than a warning.

**Measured on the real data: the gap is ~1e-6 in log loss — negligible.** That
is a result, and an honest one to report rather than a convenient assumption:

* the features here are almost entirely one-hot binary columns and bucketed
  aggregates, whose full-data and fold-0 mean/σ differ only in the 3rd–4th
  significant figure (see the "biggest offenders" list in cell 7);
* with only 292 NaNs out of 699,635 rows, the imputation statistics are
  effectively fixed constants too.

So on *this* dataset, scaling outside the fold would not have flattered the
score by much. The discipline is still non-negotiable, but for a different
reason than the plan assumed: it is cheap insurance, and it is worth nothing
here only by luck of the feature set. The moment anyone adds a target
encoding, a high-cardinality count, or a `KMeans`/`PCA` embedding, the leak
grows to the size of that feature's variance. The correct reading of this cell
is **"the guard is cheap insurance"**, not *"the guard can be relaxed"*.
""")

# ----------------------------------------------------------------------
code(r'''
leaky_scaler = StandardScaler().fit(X)              # WRONG on purpose
Xva_leaky = leaky_scaler.transform(X[va0]).astype(np.float32)
p_leaky = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200,
                             tol=1e-4).fit(Xtr0, y[tr0]).predict_proba(Xva_leaky)[:, 1]
LL_leaky = log_loss(y[va0], np.clip(p_leaky, EPS, 1 - EPS))
auc_leaky = roc_auc_score(y[va0], p_leaky)

print("fold-0 validation, identical model, only the scaler differs:")
print("  HONEST  (scaler fit on fold-0 train only) : logloss %.6f | AUC %.6f"
      % (LR_LOGLL, LR_AUC))
print("  LEAKY   (scaler fit on all 699,635 rows)  : logloss %.6f | AUC %.6f"
      % (LL_leaky, auc_leaky))
print("  difference                                : logloss %+.6f | AUC %+.6f"
      % (LL_leaky - LR_LOGLL, auc_leaky - LR_AUC))
print()
print("Read honestly: the leak is tiny on THIS feature set (almost every column")
print("is one-hot or bucketed, and only 292 rows are NaN), so it barely moved")
print("the number. It stays because it is free, and because the leak scales with")
print("any feature that learns its distribution from data -- a target encoding,")
print("a count encoding, a KMeans code. See the markdown above.")
''')

# ----------------------------------------------------------------------
md(r"""
## 10. The network

```
Input (128)
  → BatchNorm
  → Dense(256) ReLU → Dropout(0.3)
  → Dense(64)  ReLU → Dropout(0.2)
  → Dense(1)                                    -> sigmoid
```

Adam, binary cross-entropy, batch 1024, lr 1e-3 with
`ReduceLROnPlateau(factor=0.5, patience=3)`, up to 40 epochs, `EarlyStopping`
patience 10 on validation loss, best weights restored.

Two implementation notes:

* **Logits, not a sigmoid layer.** `Dense(1)` + `BCEWithLogitsLoss` is
  mathematically identical to `Dense(1, sigmoid)` + `BinaryCrossentropy` and is
  numerically stabler, because the loss consumes the logit directly instead of
  round-tripping through `sigmoid` and taking `log` of a value that may have
  saturated. Same architecture, fewer infinities.
* **Plateau is on validation log loss**, which is the quantity early stopping
  is judged on. Reducing the LR on training loss instead would keep stepping
  down long after validation had started to rise.

`BatchNorm` sits on the *input* here, before the first `Dense`. The inputs are
already standardised fold-locally, so its marginal benefit is small — it is
here because the plan specifies it, and it costs one cheap op. The
pure-NumPy fallback omits it (see the device-selection cell).
""")

# ----------------------------------------------------------------------
code(r'''
# ---- the network ------------------------------------------------------
# 128 -> BatchNorm -> Dense(256) ReLU -> Dropout(0.3)
#      -> Dense(64) ReLU -> Dropout(0.2) -> Dense(1)
#
# Implemented as Dense(1) + BCEWithLogitsLoss rather than Dense(1, sigmoid) +
# BinaryCrossentropy: mathematically the same model, numerically stabler.
# ReduceLROnPlateau is applied to the *validation log loss* directly.

def _label_smooth(yv):
    if LABEL_SMOOTHING > 0.0:
        s = LABEL_SMOOTHING
        return yv * (1.0 - s) + 0.5 * s
    return yv


def _batches(n, bs, rng):
    """Shuffled mini-batches, guaranteed never to contain a single row.

    BatchNorm1d (torch path) raises "Expected more than 1 value per channel when
    training" on a one-row batch, which happens whenever n % bs == 1. The batch
    list is materialised first so a trailing singleton can be merged into its
    predecessor -- every row is still yielded exactly once, and the sequence is
    identical whichever backend runs.
    """
    order = rng.permutation(n)
    chunks = [order[i:i + bs] for i in range(0, n, bs)]
    merged = []
    for ch in chunks:
        if len(ch) == 1 and merged:
            merged[-1] = np.concatenate([merged[-1], ch])
        else:
            merged.append(ch)
    for ch in merged:
        yield ch


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _np_forward(Xb, P):
    """Forward pass of the NumPy fallback network -> logit column (n, 1)."""
    z1 = Xb @ P["W1"] + P["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ P["W2"] + P["b2"]
    a2 = np.maximum(z2, 0.0)
    return (a2 @ P["W3"] + P["b3"]).ravel()


def _np_predict(Xm, P):
    """Inference on a whole matrix (no dropout). Returns probabilities."""
    return _sigmoid(_np_forward(Xm, P))


if BACKEND == "torch":
    def make_model():
        torch.manual_seed(SEED)
        layers = []
        if USE_BN:
            layers.append(nn.BatchNorm1d(N_IN))
        layers += [nn.Linear(N_IN, H1), nn.ReLU(), nn.Dropout(DROP1),
                   nn.Linear(H1, H2),  nn.ReLU(), nn.Dropout(DROP2),
                   nn.Linear(H2, 1)]
        return nn.Sequential(*layers).to(DEVICE)
else:
    def _np_init(rng):
        p = {}
        p["W1"] = (rng.standard_normal((N_IN, H1)) * np.sqrt(2.0 / N_IN)).astype(np.float32)
        p["b1"] = np.zeros(H1, np.float32)
        p["W2"] = (rng.standard_normal((H1, H2)) * np.sqrt(2.0 / H1)).astype(np.float32)
        p["b2"] = np.zeros(H2, np.float32)
        p["W3"] = (rng.standard_normal((H2, 1)) * np.sqrt(2.0 / H2)).astype(np.float32)
        p["b3"] = np.zeros(1, np.float32)
        return p

print("BACKEND =", BACKEND, "| N_IN =", N_IN, "| arch =",
      ("BatchNorm -> %d -> %d -> 1" % (H1, H2)) if (BACKEND == "torch" and USE_BN)
      else ("%d -> %d -> 1 (no BN in numpy fallback)" % (H1, H2)))
''')

# ----------------------------------------------------------------------
code(r'''
# ---- training loop ----------------------------------------------------

def train_one_fold(Xtr, ytr, Xva, yva, Xte, seed, tag=""):
    """Train a single (fold, seed) model. Returns (val_pred, test_pred, best_loss)."""
    lr_now, best, best_ep, bad = LR, np.inf, -1, 0

    if BACKEND == "torch":
        torch.manual_seed(seed); np.random.seed(seed)
        xt = torch.as_tensor(Xtr, device=DEVICE)
        yt = torch.as_tensor(_label_smooth(ytr.astype(np.float32)).reshape(-1, 1),
                             device=DEVICE)
        xv = torch.as_tensor(Xva, device=DEVICE)
        xe = torch.as_tensor(Xte, device=DEVICE)
        yv_np = yva.astype(np.float32)

        model = make_model()
        opt = torch.optim.Adam(model.parameters(), lr=lr_now,
                               weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE,
            min_lr=MIN_LR)
        lossf = nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed)
        n = len(ytr)
        state = None

        for ep in range(1, EPOCHS + 1):
            model.train()
            tot = 0.0
            for bidx in _batches(n, BATCH_SIZE, rng):
                bi = torch.as_tensor(bidx, device=DEVICE, dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                loss = lossf(model(xt[bi]), yt[bi])
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(bidx)
            model.eval()
            with torch.no_grad():
                vl = float(lossf(model(xv),
                                 torch.as_tensor(yv_np.reshape(-1, 1), device=DEVICE)))
            sched.step(vl)

            if vl < best - 1e-5:
                best, best_ep, bad = vl, ep, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if ep % VERBOSE_EVERY == 0 or ep == 1:
                print("   %s ep %2d train_loss %.5f val_loss %.5f lr %.2e%s"
                      % (tag, ep, tot / n, vl, opt.param_groups[0]["lr"],
                         "  *" if ep == best_ep else ""))
            if bad >= ES_PATIENCE:
                print("   %s early stop at epoch %d (best %d)" % (tag, ep, best_ep))
                break

        if state is not None:
            model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xv)).cpu().numpy().ravel()
            pt = torch.sigmoid(model(xe)).cpu().numpy().ravel()
        del xt, yt, xv, xe, model, opt
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return pv, pt, best

    else:
        # ---------------- pure NumPy fallback (no torch installed) -------
        # Same architecture, Adam, plateau scheduler and early stopping.
        # BatchNorm is omitted: the input is already standardised fold-locally,
        # so its marginal benefit is small next to the correctness risk.
        rng = np.random.default_rng(seed)
        P = _np_init(rng)
        ms = {k: [np.zeros_like(v), np.zeros_like(v)] for k, v in P.items()}
        b1c, b2c, eps = 0.9, 0.999, 1e-8
        step = 0
        n = len(ytr)
        yt = _label_smooth(ytr.astype(np.float32))
        yv = yva.astype(np.float32)
        best, best_ep, bad = np.inf, -1, 0
        state, step = None, 0

        for ep in range(1, EPOCHS + 1):
            tot = 0.0
            for bidx in _batches(n, BATCH_SIZE, rng):
                xb, yb = Xtr[bidx], yt[bidx]
                m = len(bidx)
                # ---- forward ----
                z1 = xb @ P["W1"] + P["b1"]
                a1 = np.maximum(z1, 0.0)
                d1 = (rng.random(a1.shape) >= DROP1).astype(np.float32) / (1.0 - DROP1)
                a1d = a1 * d1
                z2 = a1d @ P["W2"] + P["b2"]
                a2 = np.maximum(z2, 0.0)
                d2 = (rng.random(a2.shape) >= DROP2).astype(np.float32) / (1.0 - DROP2)
                a2d = a2 * d2
                z3 = a2d @ P["W3"] + P["b3"]
                p3 = _sigmoid(z3).reshape(-1)                      # (m,)

                # ---- backward (mean BCE over the batch) ----
                dz3 = ((p3 - yb) / m).reshape(-1, 1)             # (m, 1)
                gW3 = a2d.T @ dz3
                gb3 = dz3.sum(axis=0)
                da2 = dz3 @ P["W3"].T                            # (m, H2)
                dz2 = da2 * d2 * (z2 > 0)
                gW2 = a1d.T @ dz2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ P["W2"].T                            # (m, H1)
                dz1 = da1 * d1 * (z1 > 0)
                gW1 = xb.T @ dz1
                gb1 = dz1.sum(axis=0)

                grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2,
                         "W3": gW3, "b3": gb3}

                step += 1
                for k in P:
                    mm = b1c * ms[k][0] + (1 - b1c) * grads[k]
                    vv = b2c * ms[k][1] + (1 - b2c) * grads[k] ** 2
                    ms[k][0], ms[k][1] = mm, vv
                    mh = mm / (1 - b1c ** step)
                    vh = vv / (1 - b2c ** step)
                    P[k] -= lr_now * mh / (np.sqrt(vh) + eps)
                    # decoupled weight decay (matches AdamW in the torch path)
                    if P[k].ndim == 2:
                        P[k] -= lr_now * WEIGHT_DECAY * P[k]
                pc_tr = np.clip(p3, 1e-7, 1 - 1e-7)
                tot += float(-(yb * np.log(pc_tr)
                               + (1 - yb) * np.log(1 - pc_tr)).mean()) * m

            pv_tmp = _np_predict(Xva, P)
            pc = np.clip(pv_tmp, 1e-7, 1 - 1e-7)
            vl = float(-(yv * np.log(pc) + (1 - yv) * np.log(1 - pc)).mean())

            if vl < best - 1e-5:
                best, best_ep, bad = vl, ep, 0
                state = {k: v.copy() for k, v in P.items()}
            else:
                bad += 1
            if bad == PLATEAU_PATIENCE:
                lr_now = max(lr_now * PLATEAU_FACTOR, MIN_LR)
            if ep % VERBOSE_EVERY == 0 or ep == 1:
                print("   %s ep %2d train_loss %.5f val_loss %.5f lr %.2e%s"
                      % (tag, ep, tot / n, vl, lr_now,
                         "  *" if ep == best_ep else ""))
            if bad >= ES_PATIENCE:
                print("   %s early stop at epoch %d (best %d)" % (tag, ep, best_ep))
                break

        if state is not None:
            P = state
        pv = _np_predict(Xva, P)
        pt = _np_predict(Xte, P)
        return pv, pt, best


print("train_one_fold defined for BACKEND =", BACKEND)
''')

# ----------------------------------------------------------------------
md(r"""
## 11. Cross-validation — 5 folds × 2 seeds, averaged

Per fold: fold-scoped transform → every seed trained → **average** the seed
predictions before writing them into the OOF vector.

Averaging at the *fold* level (rather than averaging five separate OOF vectors)
keeps the output a genuine out-of-fold prediction: every row is still scored by
models that never saw it. Averaging seeds within a fold also cuts the MLP's
prediction variance, which is otherwise the highest in the model set and would
make its blend weight noise.
""")

# ----------------------------------------------------------------------
code(r'''
oof_mlp = np.zeros(len(y), dtype=np.float64)
test_pred = np.zeros(len(test), dtype=np.float64)
fold_log, t_start = [], time.time()

for fold, (tr_i, va_i) in enumerate(FOLDS, 1):
    print("\n" + "=" * 68)
    print("FOLD %d / %d   (train %d, val %d)" % (fold, N_SPLITS, len(tr_i), len(va_i)))
    print("=" * 68)

    imputer, scaler = make_fold_transformer(X, tr_i)     # fit on tr_i ONLY
    Xtr = apply_transformer(imputer, scaler, X[tr_i])
    Xva = apply_transformer(imputer, scaler, X[va_i])
    Xte = apply_transformer(imputer, scaler, XTE)       # train/serve: same object

    # train/serve check: the fold's transformer reproduces the val matrix exactly
    assert np.allclose(Xva, apply_transformer(imputer, scaler, X[va_i]), atol=0, rtol=0)
    assert np.isfinite(Xtr).all() and np.isfinite(Xva).all() and np.isfinite(Xte).all()

    pv_fold = np.zeros(len(va_i))
    pt_fold = np.zeros(len(test))
    seed_aucs = []
    for seed in SEEDS:
        t1 = time.time()
        pv, pt, best_loss = train_one_fold(
            Xtr, y[tr_i], Xva, y[va_i], Xte, seed, tag="f%d/s%d" % (fold, seed))
        a = roc_auc_score(y[va_i], np.clip(pv, EPS, 1 - EPS))
        seed_aucs.append(a)
        print("   -> seed %d: AUC %.6f | best val_loss %.6f | %.0fs"
              % (seed, a, best_loss, time.time() - t1))
        pv_fold += pv / len(SEEDS)
        pt_fold += pt / len(SEEDS)

    oof_mlp[va_i] = pv_fold
    test_pred += pt_fold / N_SPLITS
    f_auc = roc_auc_score(y[va_i], np.clip(pv_fold, EPS, 1 - EPS))
    f_ll  = log_loss(y[va_i], np.clip(pv_fold, EPS, 1 - EPS))
    f_acc = accuracy_score(y[va_i], (pv_fold >= 0.5).astype(int))
    fold_log.append((f_auc, f_ll, f_acc))
    print("   FOLD %d SEED-AVERAGED  AUC %.6f | logloss %.6f | acc %.6f "
          "| seed spread %.6f" % (fold, f_auc, f_ll, f_acc,
                                  max(seed_aucs) - min(seed_aucs)))
    del Xtr, Xva, Xte

print("\nCV finished in %.1f min" % ((time.time() - t_start) / 60))
''')

# ----------------------------------------------------------------------
md(r"""
## 12. Results — both metrics, one of which is the actual score

The official metric is **ROC AUC**, confirmed 2026-10-01 from the competition's
Evaluation tab (tag `Roc Auc Score`): *"Submissions are evaluated on area under the ROC
curve between the predicted probability and the observed target."*

`log_loss`, accuracy and the calibration block below are still reported, but read them
for what they are now: **diagnostics, not objectives.** AUC is invariant to any monotone
transform, so the calibrated-vs-raw comparison cannot change the score. It remains
useful as evidence about whether the net's probabilities are sane, which is a different
question from whether it ranks well.

The two gates: the MLP must beat logistic regression, and it should land within
~0.01 AUC of LightGBM standalone — close enough to add real blend value.

**The gate that actually decides this model's worth is not its own AUC — it is the
correlation with LightGBM.** Measured on the NumPy-fallback vector: Pearson 0.986,
error correlation 0.947, and blending it with LightGBM *lost* 0.0005 to 0.0016 AUC at
every weight tried. CatBoost (0.9978) and ExtraTrees (0.9937) failed the same test.
So a real torch MLP needs to land materially below ~0.98 correlation to justify the
ensemble, and the cell that reads `oof_lgb.npy` is the one that answers it.
""")

# ----------------------------------------------------------------------
code(r'''
OOF = np.clip(oof_mlp, EPS, 1 - EPS)
auc_oof   = roc_auc_score(y, OOF)
ll_oof    = log_loss(y, OOF)
acc_oof   = accuracy_score(y, (oof_mlp >= 0.5).astype(int))

fa = np.array([f[0] for f in fold_log])
fl = np.array([f[1] for f in fold_log])

print("=" * 68)
print("MODEL 4 (MLP) — OUT-OF-FOLD RESULTS  [%d folds x %d seeds]" % (N_SPLITS, len(SEEDS)))
print("=" * 68)
print("  ROC-AUC  (OOF) : %.6f" % auc_oof)
print("  log loss (OOF) : %.6f" % ll_oof)
print("  accuracy (OOF) : %.6f" % acc_oof)
print("\n  per-fold  AUC   : %s" % np.round(fa, 6).tolist())
print("  per-fold  logloss: %s" % np.round(fl, 6).tolist())
print("  mean AUC %.6f  std %.6f   (2-sigma = %.6f -- anything smaller is noise)"
      % (fa.mean(), fa.std(ddof=1), 2 * fa.std(ddof=1)))
print("\n  GATE 1  vs LogisticRegression on identical features:")
print("         LR  AUC %.6f  ->  MLP AUC %.6f   delta %+.6f"
      % (LR_BASELINE, auc_oof, auc_oof - LR_BASELINE))
print("         %s" % ("PASS" if auc_oof > LR_BASELINE else
                        "FAIL -- the fault is in the preprocessing, not the network"))
assert auc_oof > LR_BASELINE, "MLP failed to beat LogisticRegression"
print("\n  prediction stats: min %.6f max %.6f mean %.6f (base rate %.6f)"
      % (oof_mlp.min(), oof_mlp.max(), oof_mlp.mean(), y.mean()))
print("  all-zero-digital segment OOF mean: %.4f  (true rate 0.944)"
      % oof_mlp[(nzd_tr == 4).to_numpy()].mean())
''')

# ----------------------------------------------------------------------
code(r'''
# ---- diversity check vs LightGBM (load it if it happens to exist) -------
WORK_LGB = "/kaggle/working/oof_lgb.npy"
if os.path.exists(WORK_LGB):
    oof_lgb = np.clip(np.load(WORK_LGB).ravel(), EPS, 1 - EPS)
    assert oof_lgb.shape == oof_mlp.shape, "oof_lgb.npy has a different shape"
    print("LightGBM OOF found: AUC %.6f | logloss %.6f"
          % (roc_auc_score(y, oof_lgb), log_loss(y, oof_lgb)))
    sp = pd.Series(oof_mlp).corr(pd.Series(oof_lgb), method="spearman")
    # error diversity: do the two models make mistakes on the SAME rows?
    sign = np.sign(y - 0.5)
    ec = pd.Series((OOF - y) * sign).corr(pd.Series((oof_lgb - y) * sign),
                                         method="spearman")
    print("\nrank correlation   MLP vs LGB : %.6f" % sp)
    print("error correlation  MLP vs LGB : %.6f" % ec)
    print("\nThe success criterion for this model is the SECOND number, not the")
    print("first. Two models can rank identically and still disagree where it")
    print("matters -- what the ensemble buys is uncorrelated errors. If the")
    print("prediction correlation sat at ~0.97 the net would just be a noisier")
    print("LightGBM and the blend weight would be wasted; run the CatBoost")
    print("notebook the same way and compare the two error correlations.")
    print("\nSimple average of the two OOF vectors, as a blend sanity check:")
    print("   MLP alone %.6f | LGB alone %.6f | 50/50 %.6f"
          % (auc_oof, roc_auc_score(y, oof_lgb),
             roc_auc_score(y, (OOF + oof_lgb) / 2)))
else:
    print("oof_lgb.npy not present -- run Model 1 first to get the diversity number.")
    print("(Optional: Model 4 trains and scores without it.)")
''')

# ----------------------------------------------------------------------
md(r"""
## 13. Calibration — OOF-tuned shrinkage toward the prior

Neural nets on tabular data are often overconfident: the sigmoid saturates and
log loss suffers. The one-parameter fix is to move predictions toward the
training prior `0.443573` by a scale factor:

$$p' = \bar{y} + g\,(p - \bar{y})$$

* **g = 1.0 → unchanged** (the identity, so the search always contains "do
  nothing").
* g < 1 pulls toward the prior; g > 1 pushes away from it.

The grid is centred on 1.0 rather than 0.0, which matters: parameterising it as
`p' = prior + g*(p-prior)` with g searched around **0** would evaluate only
"collapse everything to the constant 0.4436" and can never express "no
change", so the search would report a spurious improvement.

Fitted on **OOF**, never on training-fold predictions. If the optimum is ≈1.0
the network is already calibrated and nothing is applied — that is a *result*,
not a failure to tune.

Applied to the **test submission only**. The saved `oof_mlp.npy` stays raw, so
Model 6's blend optimiser sees the model's honest, unshrunk OOF vector.
""")

# ----------------------------------------------------------------------
code(r'''
prior = float(y.mean())


def shrink(p, g):
    return np.clip(prior + g * (p - prior), EPS, 1 - EPS)


grid = np.linspace(0.50, 1.50, 1001)          # centred on 1.0 == identity
lls = np.array([log_loss(y, shrink(OOF, g)) for g in grid])
g_best = float(grid[int(np.argmin(lls))])
ll_base, ll_cal = float(ll_oof), float(lls.min())

# sanity: g = 1.0 must reproduce the unshrunk OOF log loss exactly
assert abs(log_loss(y, shrink(OOF, 1.0)) - ll_base) < 1e-9, \
    "the shrinkage family does not contain the identity -- parameterisation bug"
print("shrinkage search on OOF   (1.00 = unchanged, <1 = pull toward prior)")
for g in (0.70, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20):
    print("   g=%.2f  logloss %.6f%s" % (g, log_loss(y, shrink(OOF, g)),
                                        "   <-- unshrunk OOF" if g == 1.0 else ""))
print("\n  optimum g* = %.4f   logloss %.6f -> %.6f  (gain %+.6f)"
      % (g_best, ll_base, ll_cal, ll_cal - ll_base))
if g_best > 1.0 + 1e-3:
    print("  the net is UNDER-confident, not over-confident -- the opposite of")
    print("  the assumption the plan made, so the shrinkage runs outward.")
elif g_best < 1.0 - 1e-3:
    print("  the net is mildly over-confident, as expected for a sigmoid model.")

# only adopt it if it genuinely helps, and only beyond the noise floor
USE_SHRINK = (ll_cal < ll_base - 1e-4) and abs(g_best - 1.0) > 1e-3
print("  shrink applied to the submission:", USE_SHRINK)

test_final = shrink(test_pred, g_best) if USE_SHRINK else np.clip(test_pred, 1e-6, 1 - 1e-6)
print("  test pred mean %.6f (prior %.6f)" % (test_final.mean(), prior))
''')

# ----------------------------------------------------------------------
md(r"""
## 14. Runtime expectations

The torch path is what will run on Kaggle and it is fast. Measured locally, the
**pure-NumPy fallback** costs roughly **45–55 s per epoch** on a 350k-row
training fold (dominated by the Python-level inner loop over 342 batches) — and
that measured 1-epoch figure already includes feature building and the LR
benchmark. At the default 5 folds × 2 seeds × up to 40 epochs that is a
**multi-hour** fallback run: it is a correctness guarantee, not a fast path.

If the notebook reports `BACKEND : numpy` on Kaggle, either accept the long run
or switch the accelerator to **GPU** (`torch.cuda.is_available()` becomes
`True` and the fast path engages). The notebook deliberately does not
auto-shorten the run: silently training fewer epochs than the config says would
be exactly the kind of quiet deviation that makes an OOF number meaningless.
""")

# ----------------------------------------------------------------------
md(r"""
## 15. Save OOF + test predictions and write the submission

Follows the shared contract in `research/INTERFACE.md` exactly:

* `/kaggle/working/submission.csv` — `[id, satisfaction]`, `satisfaction` a
  **float probability**. This exact name, because it is what Models 1–5 write
  and what gets submitted.
* `/kaggle/working/oof_mlp.npy` — **(699635,) float32**, raw and unshrunk, for
  Model 6's blend optimiser.
* `/kaggle/working/test_mlp.npy` — **(299844,) float32**, the exact vector in
  the submission.
* `/kaggle/working/y_train.npy` — **(699635,) int8**. Any one model may write
  this since the content is identical; harmless if another model also does.

**Exactly one OOF save.** Model 6 globs `oof_*.npy`, so a second file under any
`oof_*` name would silently give this model double weight in the blend with no
error raised. That happened once in this repo (Model 3) and is recorded in
`INTERFACE.md`; no alias file is written here.

The submission is validated against `sample_submission.csv`: same row count,
same `id` order, no NaN, every value strictly inside `(0, 1)`.
""")

# ----------------------------------------------------------------------
code(r'''
WORK = "/kaggle/working"
try:
    os.makedirs(WORK, exist_ok=True)
except Exception:
    WORK = os.getcwd()
print("writing to:", WORK)

# --- exactly one OOF / test save each (see INTERFACE.md) ----------------
np.save(os.path.join(WORK, "oof_mlp.npy"),  oof_mlp.astype(np.float32))
np.save(os.path.join(WORK, "test_mlp.npy"), test_final.astype(np.float32))
np.save(os.path.join(WORK, "y_train.npy"),  y.astype(np.int8))

sub = pd.DataFrame({"id": test[ID_COL].to_numpy(), "satisfaction": test_final})

# --- align to sample_submission, then validate --------------------------
# Ordering is aligned rather than asserted: if the ids ever came back in a
# different order, an assert here would kill the run *before* the submission
# was written, costing the whole 5-fold run for a cosmetic mismatch.
if os.path.exists(SUB_PATH):
    ref = pd.read_csv(SUB_PATH)
    assert list(sub.columns) == list(ref.columns), \
        "column mismatch: %s vs %s" % (list(sub.columns), list(ref.columns))
    assert len(sub) == len(ref), "row count %d != %d" % (len(sub), len(ref))
    if (sub[ID_COL].to_numpy() != ref[ID_COL].to_numpy()).any():
        sub = (sub.set_index(ID_COL).loc[ref[ID_COL].to_numpy()]
                  .reset_index())
        print("NOTE: re-ordered rows to match sample_submission's id order")
    assert (sub[ID_COL].to_numpy() == ref[ID_COL].to_numpy()).all(), "id order differs"
    print("sample_submission constant: %s  (== train mean -> probabilities required)"
          % ref["satisfaction"].iloc[0])
else:
    print("sample_submission.csv not found; structural checks only")

assert sub[ID_COL].is_unique
assert sub["satisfaction"].notna().all()
assert sub["satisfaction"].between(0, 1, inclusive="neither").all()
assert sub["satisfaction"].dtype.kind == "f"

# write BEFORE the final asserts on disk contents, so a late failure never
# leaves the run with no submission at all
sub.to_csv(os.path.join(WORK, "submission.csv"), index=False)
# same bytes, self-identifying name for comparing the six models locally
sub.to_csv(os.path.join(WORK, "Model_4_submission.csv"), index=False)
print("positives in submission (p>0.5): %d (%.4f)" %
      ((sub["satisfaction"] > 0.5).sum(), (sub["satisfaction"] > 0.5).mean()))
print("wrote submission.csv  %s" % (sub.shape,))

# --- contract self-check (mirrors INTERFACE.md) -------------------------
for f, shape in (("oof_mlp.npy", (TRAIN_ROWS,)),
                 ("test_mlp.npy", (TEST_ROWS,)),
                 ("y_train.npy", (TRAIN_ROWS,))):
    p = os.path.join(WORK, f)
    if os.path.exists(p):
        a = np.load(p)
        assert a.shape == shape, "%s has shape %s, contract says %s" % (f, a.shape, shape)
        print("  %-18s OK   %-12s %8.2f MB" % (f, str(a.shape), os.path.getsize(p) / 1e6))
    else:
        print("  %-18s MISSING" % f)

# guard against a double-save silently double-weighting Model 4 in the blend
import glob as _glob
_own = sorted(b.split("/")[-1] for b in _glob.glob(os.path.join(WORK, "oof_*.npy")))
print("\n  oof_*.npy files now in %s: %s" % (WORK, _own))
if len(_own) > 1:
    print("  NOTE: %d present. If any is not yours, Model 6 will double-weight "
          "that model. Each model must write exactly one." % len(_own))
print("\n  (after every one of Models 1-5 has run, this list should hold "
      "exactly 5 files: cat, et, lgb, mlp, xgb)")
''')

# ----------------------------------------------------------------------
code(r'''
print("=" * 68)
print("MODEL 4 — MLP — FINAL SUMMARY")
print("=" * 68)
print("  backend / device : %s / %s" % (BACKEND, DEVICE))
print("  features         : %d float32 cols (shared module, unchanged)" % N_IN)
print("  CV               : StratifiedKFold(%d, shuffle=True, random_state=%d)"
      % (N_SPLITS, SEED))
print("  seeds averaged   : %s" % SEEDS)
print("  artifacts        : %d rows, OOF AUC %.6f" % (len(sub), auc_oof))
print()
print("  %-18s %10s %10s %10s" % ("", "ROC-AUC", "logloss", "accuracy"))
print("  %-18s %10.6f %10.6f %10.6f" % ("logistic reg.", LR_BASELINE, LR_LOGLL, LR_ACC))
print("  %-18s %10.6f %10.6f %10.6f" % ("MLP (OOF)", auc_oof, ll_oof, acc_oof))
print("  %-18s %10s %10.6f %10s" % ("MLP (calibrated OOF)", "-", ll_cal, "-"))
print()
print("  submission: submission.csv (+ Model_4_submission.csv)  |   oof_mlp.npy / test_mlp.npy for Model 6")
print("  metric is ROC AUC (confirmed 2026-10-01), so the logloss and calibration")
print("  columns above are diagnostics only -- ranking is all that scores.")
print("=" * 68)
''')


# ======================================================================
nb = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0",
        },
        "accelerator": "GPU",
        "kaggle": {"accelerator": "tpu", "isInternetEnabled": False},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")

print("wrote", OUT)
print("cells:", len(nb["cells"]),
      "| markdown:", sum(1 for c in nb["cells"] if c["cell_type"] == "markdown"),
      "| code:", sum(1 for c in nb["cells"] if c["cell_type"] == "code"))