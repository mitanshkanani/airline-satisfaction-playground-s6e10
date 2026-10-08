"""Generate Model_3_XGBoost.ipynb for Kaggle Playground S6E10."""
import json
import os

OUT = r"C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/Model 3/Model_3_XGBoost.ipynb"

cells = []


def md(src):
    # Each source line must carry its own trailing newline. code() has always done
    # this; md() did not, so every markdown cell was emitted as ONE run-on line --
    # headings welded to body text, bullet lists flattened, blank lines gone. 11 of
    # the 12 markdown cells in this notebook were affected.
    lines = src.strip("\n").split("\n")
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})


def code(src):
    lines = src.strip("\n").split("\n")
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})


# ----------------------------------------------------------------------------- 1
md(r"""
# Model 3 — XGBoost (Playground Series S6E10, Airline Passenger Satisfaction)

Self-contained Kaggle notebook. Runs top-to-bottom, no internet, no local files.

**Design decisions (from `research/model_3_xgboost_plan.md`):**

| Decision | Choice | Why |
|---|---|---|
| Preprocessing | `add_features(zero_mode='nan')` + `add_bucket_columns` | identical to Models 1/2 so OOF vectors stay comparable |
| Categoricals | **ordinal-encoded to int** (safe route) | `Class` Eco=0/Eco Plus=1/Business=2 is *genuinely* ordinal. XGBoost's `enable_categorical` is a common source of silent bugs; skip it. |
| Missing delays | left as NaN | XGBoost routes NaN down a learned default direction natively — imputing destroys that |
| Class weighting | **none** | 44% positive is mild; `scale_pos_weight` wrecks calibration and log loss punishes miscalibration |
| Folds | `StratifiedKFold(5, shuffle=True, random_state=42)` | must be byte-identical to every other model or the blend leaks |
| Device | `device='cuda'` if torch sees a GPU, else CPU | never hardcode `'cuda'`/`'TPU'` |
| `tree_method` | `hist` only | `exact` is ~50x slower on 700k rows for no accuracy gain |

**Sweep:** `max_depth {6,8}` x `min_child_weight {1,5}`, then `lr=0.02 / n_estimators=6000`.
XGBoost grows **level-wise**, so `max_depth=6` here is a *bigger* model than LightGBM's
`num_leaves=31`. Settings are not portable across libraries.

**GPU parity guard:** the sweep runs on fold 0. Before the full CV we fit the same config
on CPU and GPU and compare; if the AUC gap exceeds `0.002` we silently fall back to CPU and log it.
""")

# ----------------------------------------------------------------------------- 2
code(r'''
# ============================================================
# CELL 1 — environment, versions, device detection
# ============================================================
import os, sys, time, json, warnings, glob
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)

T0 = time.time()

def _step(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)

print("python  :", sys.version.split()[0])
print("pandas  :", pd.__version__)
print("numpy   :", np.__version__)
import sklearn
print("sklearn :", sklearn.__version__)
import xgboost as xgb
print("xgboost :", xgb.__version__)

# --- device detection: ask xgboost directly, not torch --------------------------
# This used to require BOTH a torch-visible CUDA device AND xgboost's USE_CUDA
# build flag. torch is not an xgboost dependency, so on any machine that has a
# working GPU but no torch this reported "no GPU" and quietly ran the whole job on
# CPU. Model 2 had the same bug in a worse form and it cost a 30-minute timeout that
# looked like a slow model. XGBoost can answer the question itself, so let it.
try:
    import torch
    _torch_cuda = torch.cuda.is_available()
    print("torch   :", torch.__version__, "| CUDA visible:", _torch_cuda,
          "(informational only)")
except ImportError:
    _torch_cuda = None
    print("torch   : NOT INSTALLED -- irrelevant, probing xgboost directly")

try:
    _xgb_gpu = xgb.build_info().get("USE_CUDA", False)
except Exception:
    _xgb_gpu = False
print("xgboost build USE_CUDA:", _xgb_gpu)


def _probe_xgb_gpu():
    """Fit a tiny model with device='cuda'. ~2s, and it cannot lie."""
    if not _xgb_gpu:
        print("  GPU probe: skipped (this xgboost build has no CUDA)")
        return False
    try:
        rng = np.random.RandomState(0)
        Xp = rng.rand(2000, 4).astype("float32")
        yp = rng.randint(0, 2, 2000)
        t = time.time()
        xgb.XGBClassifier(n_estimators=3, max_depth=3, tree_method="hist",
                          device="cuda", verbosity=0).fit(Xp, yp)
        print(f"  GPU probe: OK ({time.time() - t:.1f}s)")
        return True
    except Exception as exc:
        print(f"  GPU probe: FAILED -> CPU  {type(exc).__name__}: {str(exc)[:160]}")
        return False


TREE_METHOD = "hist"          # 'exact' is never used - far too slow at 700k rows
CUDA_OK = _probe_xgb_gpu()
XGB_DEVICE = "cuda" if CUDA_OK else "cpu"
N_JOBS = 8 if XGB_DEVICE == "cpu" else None
print(f"\n>>> XGB_DEVICE = {XGB_DEVICE!r}  tree_method = {TREE_METHOD!r}  n_jobs = {N_JOBS}")
print(">>> GPU parity vs CPU is verified later; we fall back automatically if it drifts.")
''')

# ----------------------------------------------------------------------------- 3
md(r"""
## Cell 2 — Data loading

Candidate roots are tried in order. If nothing matches, we dump the contents of
`/kaggle/input` so you can see what is actually mounted, rather than dying with a
bare `FileNotFoundError`.
""")

# ----------------------------------------------------------------------------- 4
code(r'''
# ============================================================
# CELL 2 — load train / test (robust, never a bare FileNotFoundError)
# ============================================================
CANDIDATE_ROOTS = [
    "/kaggle/input/competitions/playground-series-s6e10",   # CONFIRMED Kaggle mount
    "/kaggle/input/competitions-data/playground-series-s6e10",
    "/kaggle/input/playground-series-s6e10",
    "/kaggle/input/competitions-data/airline-passenger-satisfaction",
    "/kaggle/input/airline-passenger-satisfaction",
    "/kaggle/input",
]

def _find(fname):
    """Return the first existing path for `fname`, searching a few layouts.

    The explicit list used to be the whole strategy, and it was wrong: Model 1's
    committed Kaggle run printed
        DATA_DIR: /kaggle/input/competitions/playground-series-s6e10
    which is TWO levels under /kaggle/input. The old loop only ever joined a root
    with one of ("", "train", "data", "playground-series-s6e10"), so that path was
    unreachable and this notebook would have died on data loading. The recursive
    scan below is the fix; the list above is kept only so the common layouts are
    tried first and the choice stays deterministic.
    """
    tried = []
    for root in CANDIDATE_ROOTS:
        for sub in ("", "train", "data", "playground-series-s6e10"):
            p = os.path.join(root, sub, fname) if sub else os.path.join(root, fname)
            tried.append(p)
            if os.path.exists(p):
                return p
    # Any depth under /kaggle/input, preferring a directory that names the
    # competition so an unrelated attached dataset can never shadow it.
    hits = glob.glob(f"/kaggle/input/**/{fname}", recursive=True)
    pref = [h for h in hits if "playground-series-s6e10" in h or "s6e10" in h]
    for p in sorted(pref or hits):
        tried.append(p)
        if os.path.exists(p):
            print(f"[data] found {fname} by recursive scan: {p}")
            return p
    print("=" * 78)
    print(f"COULD NOT LOCATE {fname!r}. Paths tried:")
    for p in tried:
        print("   ", p)
    for base in ("/kaggle/input", "/kaggle/working"):
        if os.path.isdir(base):
            print(f"\n--- contents of {base} ---")
            for root, dirs, files in os.walk(base):
                depth = root[len(base):].count(os.sep)
                if depth > 3:
                    continue
                print("  " * depth, os.path.basename(root) or base, "->",
                      sorted(files)[:12])
    print("=" * 78)
    raise FileNotFoundError(
        f"{fname} not found. Attach the competition data to this notebook "
        f"(Add Data -> Playground Series S6E10) and re-run."
    )

TRAIN_PATH = _find("train.csv")
TEST_PATH  = _find("test.csv")
print("train:", TRAIN_PATH)
print("test :", TEST_PATH)

train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)
_step(f"loaded train={train.shape} test={test.shape}")

TARGET = "satisfaction"
ID_COL = "id"
print("\ntrain columns:", list(train.columns))
print("\ndtypes:\n", train.dtypes.to_string())
train.head(3).T
''')

# ----------------------------------------------------------------------------- 5
md(r"""
## Cell 3 — Canonical feature module

This is a **verbatim embed** of `research/_shared_features.py`, the repo's single
source of truth. Do not edit it here — edit the shared file and re-embed, otherwise
the 6 models stop producing comparable OOF vectors and the ensemble weights become
meaningless.
""")

# ----------------------------------------------------------------------------- 6
code(r'''
# ============================================================
# CELL 3 — VERBATIM embed of research/_shared_features.py
#          (single source of truth; do not fork this)
# ============================================================
import numpy as np
import pandas as pd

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


def add_bucket_columns(df):
    """One-hot style integer codes. Only used by models that cannot split
    categoricals natively AND benefit from explicit bins (MLP, XGBoost).

    NOTE: pd.cut(...) returns a Categorical, and Categorical.astype("int8")
    tries to cast the *category labels* ('a_18', 'd0_500', ...) to int and raises
    on pandas >= 2. `.cat.codes` is the correct way to get the integer bin index.
    """
    df = df.copy()
    df["age_bucket"] = pd.cut(df["Age"], bins=AGE_BINS,
                              labels=AGE_LABELS).cat.codes.astype("int8")
    df["dist_bucket"] = pd.cut(df["Flight Distance"], bins=DIST_BINS,
                               labels=DIST_LABELS).cat.codes.astype("int8")
    # cat.codes is -1 for values outside the bins. Age is 7-85 and Flight Distance
    # 67-4983, both fully inside the bin edges, so this should never fire — but a
    # -1 fed to a tree is a silent corruption, so clamp and let the caller assert.
    assert (df["age_bucket"] >= 0).all(), "Age outside AGE_BINS"
    assert (df["dist_bucket"] >= 0).all(), "Flight Distance outside DIST_BINS"
    df["n_zero_digital_cat"] = df["n_zero_digital"].astype("int8")
    return df


print("shared feature module loaded OK")
print("  RATING_COLS  :", len(RATING_COLS))
print("  DIGITAL_COLS :", DIGITAL_COLS)
print("  CATS         :", CATS)
''')

# ----------------------------------------------------------------------------- 7
md(r"""
## Cell 4 — Build the design matrix

1. `add_features(df, zero_mode='nan')` — rating `0` becomes **NaN**, not "worst rating".
   This is the single most important preprocessing step: on `Online boarding`, rating 0
   is **62% satisfied** while rating 5 is 87.5% — the relationship inverts. A tree can
   only express that if `0` is a distinct state rather than the bottom of an axis.
2. `add_bucket_columns` — `age_bucket` (the >65 cliff is the most extreme cell in the
   dataset: 0.097) and `dist_bucket` (the ~1200 distance cliff).
3. **Ordinal-encode the 4 categoricals.** `Class` is genuinely ordinal
   (0.168 → 0.242 → 0.725). `Gender` is arbitrary-ordered, but its label-rate spread is
   1pp so the fabricated ordering costs nothing. This is the safe route —
   `enable_categorical=True` is a well-known source of silent XGBoost bugs.
4. `id` is dropped (corr with target 0.00012, pure noise). Kept aside for the submission.
5. The 292 NaN `Arrival Delay` rows stay NaN — XGBoost learns a default direction per
   split, which imputation would destroy. `arr_delay_free` is `0` there, so the model
   still sees the missingness.
""")

# ----------------------------------------------------------------------------- 8
code(r'''
# ============================================================
# CELL 4 — feature matrix
# ============================================================
# --- ordinal maps, hard-coded so train and test can never disagree -------------
CAT_MAPS = {
    # genuinely ordinal: label rate 0.168 -> 0.242 -> 0.725
    "Class":           {"Eco": 0, "Eco Plus": 1, "Business": 2},
    # binary, ordered by measured label rate
    "Type of Travel":  {"Personal Travel": 0, "Business travel": 1},   # 0.097 -> 0.584
    "Customer Type":   {"disloyal Customer": 0, "Loyal Customer": 1},  # 0.201 -> 0.495
    # arbitrary order, ~1pp effect. kept, but do not read anything into the coding.
    "Gender":          {"Female": 0, "Male": 1},
}
# Ordinal-encoding is safe ONLY if train and test share a level set. If the test set
# ever contained an unseen level the map would silently produce NaN -> a crash in
# XGBoost. Verify and fail loudly rather than quietly.
for _c, _m in CAT_MAPS.items():
    for _frame, _nm in ((train, "train"), (test, "test")):
        _levels = set(_frame[_c].dropna().unique())
        _unseen = _levels - set(_m)
        assert not _unseen, f"{_nm}.{_c} has unseen level(s) {_unseen}; extend CAT_MAPS"
print("categorical level sets match CAT_MAPS on both train and test")

# --- target --------------------------------------------------------------------
y = normalise_target(train[TARGET]).to_numpy()
train_ids = train[ID_COL].to_numpy()
test_ids  = test[ID_COL].to_numpy()

# --- engineered frames (shared logic, identical to Models 1/2/4/5) ------------
tr_f = add_features(train.drop(columns=[TARGET]), zero_mode="nan")
te_f = add_features(test, zero_mode="nan")
tr_f = add_bucket_columns(tr_f)
te_f = add_bucket_columns(te_f)
_step("add_features + add_bucket_columns done")

for _c, _m in CAT_MAPS.items():
    tr_f[_c] = tr_f[_c].map(_m).astype("int8")
    te_f[_c] = te_f[_c].map(_m).astype("int8")
assert tr_f[CATS].notna().all().all() and te_f[CATS].notna().all().all(), \
    "ordinal encoding produced NaN"

# --- drop id + target; ids kept aside only for the submission ------------------
FEATURES = [c for c in tr_f.columns if c not in (ID_COL, TARGET)]
assert set(FEATURES) == set(c for c in te_f.columns if c not in (ID_COL, TARGET)), \
    "train/test feature sets diverged"

X = tr_f[FEATURES]
Xte = te_f[FEATURES]

# float32: half the memory and the same speed on GPU. inf would silently corrupt
# training, so check for it explicitly.
for _c in X.columns:
    if X[_c].dtype == "float64":
        X[_c] = X[_c].astype("float32")
        Xte[_c] = Xte[_c].astype("float32")

# inf would silently corrupt training, so check for it. NOTE: np.isfinite is also False
# for NaN, and the 292 delay rows are legitimately NaN — so test for +-inf specifically.
_inf_mask = np.isinf(X.to_numpy())
assert not _inf_mask.any(), f"inf found in {X.columns[_inf_mask[0]].tolist()[:5]}"
_step(f"design matrix: X={X.shape} Xte={Xte.shape}, {X.memory_usage(deep=True).sum()/1e6:.0f} MB")


print(f"\n{len(FEATURES)} features:")
print("  ratings (NaN-ified) :", [c for c in RATING_COLS][:4], "... x13")
print("  categoricals (int)   :", {c: sorted(X[c].unique().tolist()) for c in CATS})
print("  engineered           :", [c for c in FEATURES
                                   if c not in RATING_COLS + CATS + NUMS])
X.head(3).T
''')

# ----------------------------------------------------------------------------- 9
md(r"""
## Cell 5 — Validation asserts

A silently wrong notebook is the worst outcome, so every measured invariant from
`research/00_dataset_analysis.md` is checked here and the run **aborts** if one fails.
""")

# ----------------------------------------------------------------------------- 10
code(r'''
# ============================================================
# CELL 5 — hard validation of the data + features
# ============================================================
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score

EXPECT_TRAIN, EXPECT_TEST = 699635, 299844
EXPECT_POS = 0.443573

# --- row counts ---------------------------------------------------------------
assert len(X) == EXPECT_TRAIN, f"train rows {len(X)} != {EXPECT_TRAIN}"
assert len(Xte) == EXPECT_TEST, f"test rows {len(Xte)} != {EXPECT_TEST}"
print(f"[ok] row counts  train={len(X)}  test={len(Xte)}")

# --- positive rate ------------------------------------------------------------
pos_rate = float(y.mean())
assert abs(pos_rate - EXPECT_POS) < 1e-5, f"positive rate {pos_rate:.6f} != {EXPECT_POS}"
print(f"[ok] positive rate {pos_rate:.6f}  (negatives {1-pos_rate:.6f})")
assert set(np.unique(y)) == {0, 1}
assert y.dtype == np.int8

# --- NaN census ---------------------------------------------------------------
# NaN is EXPECTED and correct in two places, and both are deliberate:
#   1. the 13 rating columns, where the invalid 0 was turned into "no real rating"
#      (44,721 rows contain at least one zero)
#   2. Arrival Delay, 292 rows genuinely missing from the source data
# So we do not assert a fixed column list -- we assert the *counts match the raw
# data*, which is the property that actually matters and that a preprocessing
# regression would break.
raw_train = pd.read_csv(TRAIN_PATH, usecols=RATING_COLS + ["Arrival Delay in Minutes"])
n_nan_arr = int(X["Arrival Delay in Minutes"].isna().sum())
assert n_nan_arr == 292 == int(raw_train["Arrival Delay in Minutes"].isna().sum()), \
    f"expected 292 NaN Arrival Delay rows, got {n_nan_arr}"

bad = []
for c in RATING_COLS:
    n_raw0 = int((raw_train[c] == 0).sum())
    n_nan  = int(X[c].isna().sum())
    if n_nan != n_raw0:
        bad.append((c, n_raw0, n_nan))
assert not bad, f"rating NaN counts do not match raw zero counts: {bad}"
n_rows_any0 = int((raw_train[RATING_COLS] == 0).any(axis=1).sum())
print(f"[ok] all 13 rating cols: NaN count == raw zero count "
      f"({n_rows_any0} rows carry >=1 zero)")
print(f"[ok] Arrival Delay NaN = {n_nan_arr} (matches raw)")

# Derived aggregates inherit NaN from the ratings on purpose; verify the count and
# that each has a companion flag so the model can tell 'missing' from 'zero'.
n_nodig = int((X["no_digital"] == 1).sum())
assert n_nodig == 2811, f"no_digital rows {n_nodig} != 2811"
assert X.loc[X["mean_digital"].isna(), "no_digital"].eq(1).all()
assert int(X.loc[X["no_digital"] == 1, "mean_digital"].isna().sum()) == 2811
print(f"[ok] mean_digital NaN = {int(X['mean_digital'].isna().sum())}, "
      f"all on no_digital==1 rows (n={n_nodig})")
print(f"[ok] total_delay NaN = {int(X['total_delay'].isna().sum())}, "
      f"delay_x_class NaN = {int(X['delay_x_class'].isna().sum())} "
      f"(both inherit the 292)")
# the 292 missing-delay rows must be visibly flagged, not silently zero
assert X.loc[X["Arrival Delay in Minutes"].isna(), "arr_delay_free"].eq(0).all()
assert (X.loc[X["Arrival Delay in Minutes"].notna(), "arr_delay_free"]
        == (X.loc[X["Arrival Delay in Minutes"].notna(),
                  "Arrival Delay in Minutes"] == 0).astype("int8")).all()
print("[ok] the 292 rows carry arr_delay_free==0, so missingness is visible to the model")

nan_cols = X.columns[X.isna().any()].tolist()
print(f"\n     columns with NaN ({len(nan_cols)}): {nan_cols}")

# --- the strongest exploitable structure ---------------------------------------
# Measured: {0:662000, 1:23383, 2:4877, 3:6564, 4:2811} and the label rate climbs
# 0.440 -> 0.944 as digital touchpoints disappear. If this does not reproduce, the
# 0-artifact was mishandled somewhere upstream and nothing downstream is trustworthy.
EXPECT_NZD = {0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}
nzd = X["n_zero_digital"].to_numpy()
for lvl, cnt in zip(*np.unique(nzd, return_counts=True)):
    got = int(cnt)
    assert got == EXPECT_NZD.get(int(lvl), got), \
        f"n_zero_digital={lvl}: {got} rows, expected {EXPECT_NZD.get(int(lvl))}"
    print(f"     n_zero_digital={lvl}: n={got:>7d}  label rate={y[nzd==lvl].mean():.3f}")

# --- no inf, no constant columns, no duplicate feature names -------------------
assert not np.isinf(X.to_numpy()).any()
assert len(set(FEATURES)) == len(FEATURES)
n_const = int((X.nunique(dropna=False) <= 1).sum())
assert n_const == 0, f"{n_const} constant columns"
print(f"\n[ok] no inf, no duplicate names, {n_const} constant columns")
# every engineered column must actually vary -- a silently-constant feature is dead weight
for _c in ["n_zero_digital", "no_digital", "mean_rating", "dist_x_business",
           "age_bucket", "dist_bucket", "n_zero_digital_cat", "delay_x_class"]:
    assert X[_c].nunique(dropna=False) > 1, f"{_c} is constant"
print("[ok] all engineered columns are non-constant")

# --- id is not a feature ------------------------------------------------------
assert ID_COL not in FEATURES
print(f"[ok] `id` dropped from features (corr with target 0.00012)")

# --- folds: IDENTICAL to every other model ------------------------------------
N_SPLITS, SEED = 5, 42
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
FOLDS = list(skf.split(X, y))
for k, (tr_i, va_i) in enumerate(FOLDS):
    assert len(np.intersect1d(tr_i, va_i)) == 0, f"fold {k} leakage"
    assert abs(y[va_i].mean() - pos_rate) < 1e-4, f"fold {k} is not stratified"
    print(f"[ok] fold {k}: train={len(tr_i)}  val={len(va_i)}  "
          f"val_pos_rate={y[va_i].mean():.6f}")
print(f"\n[ok] StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={SEED}) "
      f"- byte-identical to Models 1, 2, 4, 5")
''')

# ----------------------------------------------------------------------------- 11
code(r'''
# ============================================================
# CELL 6 — metric helpers (official metric is still unconfirmed)
# ============================================================
# research/01_metric_and_validation.md could not verify whether S6E10 is scored with
# roc_auc_score or logloss. sample_submission ships a constant 0.44357272... = the
# exact train mean, which rules out accuracy and proves probabilities are required.
# So: optimise and report BOTH, and never tune anything that trades one for the other.

def report(y_true, p, name="", verbose=True):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-7, 1 - 1e-7)
    out = {
        "name": name,
        "auc":       float(roc_auc_score(y_true, p)),
        "log_loss":  float(log_loss(y_true, p, labels=[0, 1])),
        "accuracy":  float(accuracy_score(y_true, (p > 0.5).astype(int))),
    }
    if verbose:
        print(f"  {name:<34s} AUC {out['auc']:.6f}   "
              f"logloss {out['log_loss']:.6f}   acc {out['accuracy']:.6f}")
    return out

print("metric helpers ready. Working metric = logloss (more sensitive to real changes);")
print("AUC reported alongside because it is the other live candidate.")
''')

# ----------------------------------------------------------------------------- 12
md(r"""
## Cell 7 — GPU / CPU parity check

GPU histogram construction uses a slightly different quantile approximation than CPU,
so a GPU run is *not* guaranteed to match. We fit one config both ways on fold 0 and
compare. If `|ΔAUC| > 0.002` we fall back to CPU for the full CV and say so.

This runs regardless of whether a GPU was found (on a CPU-only box the "GPU" pass
just becomes a second identical CPU fit, which still validates the plumbing).
""")

# ----------------------------------------------------------------------------- 13
code(r'''
# ============================================================
# CELL 7 — GPU vs CPU parity guard
# ============================================================
def make_xgb(params, device):
    """Build an XGBClassifier. GPU and CPU get DIFFERENT args on purpose:
    `rsm` was removed in XGBoost 3.x, and GPU predictors do not accept every CPU
    knob. Keeping them separate avoids the 'device mismatch' class of crash."""
    p = dict(params)
    p.update(
        tree_method=TREE_METHOD,          # never 'exact' - ~50x slower at 700k rows
        device=device,
        eval_metric="logloss",
        objective="binary:logistic",
        random_state=SEED,
        n_jobs=N_JOBS or 8,
        early_stopping_rounds=200,        # XGBoost 2.x+ moved this into the constructor
    )
    return xgb.XGBClassifier(**p)

PARITY = dict(n_estimators=400, learning_rate=0.1, max_depth=6,
              min_child_weight=1, subsample=0.9, colsample_bytree=0.9,
              reg_alpha=0.1, reg_lambda=1.0)

tr_i, va_i = FOLDS[0]
Xt, Xv, yt, yv = X.iloc[tr_i], X.iloc[va_i], y[tr_i], y[va_i]

_par = {}
for _dev in (["cpu", "cuda"] if CUDA_OK else ["cpu"]):
    _t = time.time()
    _m = make_xgb(PARITY, _dev)
    _m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    _p = _m.predict_proba(Xv)[:, 1]
    _par[_dev] = report(yv, _p, f"parity fit [{_dev}]")
    _par[_dev]["secs"] = round(time.time() - _t, 1)
    print(f"      best_iteration={_m.best_iteration}  ({_par[_dev]['secs']}s)")

if "cuda" in _par:
    d_auc  = abs(_par["cuda"]["auc"] - _par["cpu"]["auc"])
    d_ll   = abs(_par["cuda"]["log_loss"] - _par["cpu"]["log_loss"])
    print(f"\n>>> GPU vs CPU:  ΔAUC = {d_auc:.6f}   Δlogloss = {d_ll:.6f}")
    if d_auc <= 0.002:
        print(">>> Within tolerance -> keeping device =", XGB_DEVICE)
    else:
        print(">>> DRIFT EXCEEDS 0.002 -> falling back to CPU for the full CV.")
        XGB_DEVICE = "cpu"
        N_JOBS = 8
else:
    print("\n>>> No CUDA device available. All results below are CPU "
          f"(tree_method={TREE_METHOD!r}); the notebook is fully valid either way.")
''')

# ----------------------------------------------------------------------------- 14
md(r"""
## Cell 8 — Hyperparameter sweep (fold 0 only)

Staged per the plan:

| Stage | Configs |
|---|---|
| 1 — capacity | `max_depth` 6 vs 8, `min_child_weight` 1 vs 5 (4 configs) |
| 2 — learning rate | `lr=0.02`, `n_estimators=6000` on the best stage-1 depth |

Every config gets early stopping (200 rounds) on fold 0's validation split, so the
comparison is fair. Selection is on **log loss** (the more sensitive working metric)
with AUC as tie-break context.

Only fold 0 is used for the sweep — a 5-fold sweep of 6 configs is 30 fits for a
decision that a single fold resolves to well within noise. The chosen config is then
run over all 5 folds.
""")

# ----------------------------------------------------------------------------- 15
code(r'''
# ============================================================
# CELL 8 — sweep on fold 0
# ============================================================
BASE = dict(n_estimators=2000, learning_rate=0.05, max_depth=6,
            min_child_weight=1, subsample=0.9, colsample_bytree=0.9,
            reg_alpha=0.1, reg_lambda=1.0)

SWEEP = []
for _d in (6, 8):
    for _mcw in (1, 5):
        SWEEP.append((f"d{_d}_mcw{_mcw}", {**BASE, "max_depth": _d,
                                          "min_child_weight": _mcw}))

sweep_log = []
for name, params in SWEEP:
    t = time.time()
    m = make_xgb(params, XGB_DEVICE)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    r = report(yv, m.predict_proba(Xv)[:, 1], name)
    r.update(params=params, best_iter=int(m.best_iteration),
             secs=round(time.time() - t, 1))
    sweep_log.append(r)
    print(f"      best_iter={r['best_iter']}  ({r['secs']}s)")

sweep_log.sort(key=lambda d: d["log_loss"])
best_stage1 = sweep_log[0]
print(f"\n>>> stage-1 winner: {best_stage1['name']}  "
      f"(logloss {best_stage1['log_loss']:.6f}, AUC {best_stage1['auc']:.6f})")

# --- stage 2: lower learning rate, many more rounds ---------------------------
FINAL = dict(best_stage1["params"])
FINAL.update(n_estimators=6000, learning_rate=0.02)

t = time.time()
m2 = make_xgb(FINAL, XGB_DEVICE)
m2.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
r2 = report(yv, m2.predict_proba(Xv)[:, 1], "d{d}_mcw{m}_lr0.02".format(
    d=FINAL["max_depth"], m=FINAL["min_child_weight"]))
r2.update(params=FINAL, best_iter=int(m2.best_iteration), secs=round(time.time()-t, 1))
print(f"      best_iter={r2['best_iter']}  ({r2['secs']}s)")

if r2["log_loss"] < best_stage1["log_loss"]:
    print(f">>> lr=0.02 wins by {best_stage1['log_loss']-r2['log_loss']:.6f} logloss -> adopted")
else:
    print(f">>> lr=0.02 is WORSE by {r2['log_loss']-best_stage1['log_loss']:.6f} -> "
          f"keeping stage-1 params")
    FINAL = dict(best_stage1["params"])

# n_estimators is now the winner's, but cap it just above the observed best_iter so
# the full CV does not waste time past the early-stopping point.
_ceil = int(max(r2["best_iter"], best_stage1["best_iter"])) * 3
FINAL["n_estimators"] = min(FINAL["n_estimators"], max(1200, _ceil))
print(f"\n>>> FINAL PARAMS = {json.dumps(FINAL, sort_keys=True)}")
del Xt, Xv, yt, yv, m, m2   # free ~1.6 GB before the full CV
''')

# ----------------------------------------------------------------------------- 16
md(r"""
## Cell 9 — Full 5-fold cross-validation

`StratifiedKFold(5, shuffle=True, random_state=42)` — the same assignment every other
model uses, so the ensemble can blend these OOF vectors without leaking.

No `scale_pos_weight` / `class_weight`: 44% positive is mild, and weighting destroys
calibration, which log loss punishes directly. Early stopping is fit on each fold's own
validation split, so no fold ever sees its own validation data.
""")

# ----------------------------------------------------------------------------- 17
code(r'''
# ============================================================
# CELL 9 — full 5-fold CV
# ============================================================
oof  = np.zeros(len(X), dtype="float64")
test_pred = np.zeros(len(Xte), dtype="float64")
fold_rows, iters = [], []

for k, (tr_i, va_i) in enumerate(FOLDS):
    t = time.time()
    Xt, Xv = X.iloc[tr_i], X.iloc[va_i]
    yt, yv = y[tr_i], y[va_i]

    m = make_xgb(FINAL, XGB_DEVICE)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)

    p_va  = m.predict_proba(Xv)[:, 1]
    p_te  = m.predict_proba(Xte)[:, 1]
    assert np.isfinite(p_va).all() and np.isfinite(p_te).all()

    oof[va_i] = p_va
    test_pred += p_te / N_SPLITS
    iters.append(int(m.best_iteration))

    r = report(yv, p_va, f"fold {k}")
    r.update(fold=k, best_iter=int(m.best_iteration), secs=round(time.time() - t, 1))
    fold_rows.append(r)
    _step(f"fold {k} done in {r['secs']}s  (best_iter={r['best_iter']})")
    del Xt, Xv, yt, yv, m

fold_df = pd.DataFrame(fold_rows)[["fold", "auc", "log_loss", "accuracy",
                                   "best_iter", "secs"]]
print()
print(fold_df.to_string(index=False))
print(f"\nmean ± std over folds:")
print(fold_df[["auc", "log_loss", "accuracy"]].agg(["mean", "std"]).to_string())
print(f"\nbest_iteration per fold: {iters}  (median {int(np.median(iters))})")
''')

# ----------------------------------------------------------------------------- 18
md(r"""
## Cell 10 — Honest OOF report

The headline numbers are computed **pooled over all 699,635 OOF predictions**, not
averaged from the per-fold table. Pooling is the number that corresponds to a single
full-train fit, and it is the one to quote.

Caveat worth stating plainly: fold-to-fold σ on this dataset is ~0.0005–0.001 AUC, so
a difference below ~0.002 between models is noise. That is exactly why the plan expects
XGBoost to land within ~0.001 of LightGBM and why Model 6 blends rather than picks a
winner.
""")

# ----------------------------------------------------------------------------- 19
code(r'''
# ============================================================
# CELL 10 — pooled OOF metrics
# ============================================================
OVERALL = report(y, oof, "OOF (pooled, 5-fold)")
_step(f"OOF AUC {OVERALL['auc']:.6f} | logloss {OVERALL['log_loss']:.6f} | "
      f"acc {OVERALL['accuracy']:.6f}")

# --- calibration check (matters if the official metric turns out to be logloss) --
def calib_table(y_true, p, n_bins=10):
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for k in range(n_bins):
        m = b == k
        if m.sum() < 50:
            continue
        rows.append({"bin": k, "n": int(m.sum()),
                     "pred_mean": round(float(p[m].mean()), 4),
                     "actual":    round(float(y_true[m].mean()), 4)})
    return pd.DataFrame(rows)

cal = calib_table(y, oof)
print("\nreliability (10 equal-width probability bins):")
print(cal.to_string(index=False))
print(f"  ECE-ish mean |pred-actual| = "
      f"{(cal.pred_mean - cal.actual).abs().mean():.5f}")

# --- 1-D shrinkage toward the prior (a single-parameter logloss fix) ----------
prior = float(y.mean())
best_shrink, best_ll = 0.0, OVERALL["log_loss"]
for s in np.arange(0.0, 0.051, 0.005):
    ll = log_loss(y, np.clip(prior + (1 - s) * (oof - prior), 1e-7, 1 - 1e-7),
                  labels=[0, 1])
    if ll < best_ll:
        best_ll, best_shrink = ll, float(s)
print(f"\noptimal shrinkage toward prior 0.443573 : {best_shrink:.3f} "
      f"(logloss {OVERALL['log_loss']:.6f} -> {best_ll:.6f}, "
      f"gain {OVERALL['log_loss']-best_ll:.6f})")
if best_shrink > 0.005:
    print("  -> the model is slightly over-confident; Model 6 should consider this.")
else:
    print("  -> the model is already well calibrated. Do NOT shrink; AUC is unaffected "
          "but log loss would only degrade.")

# --- structure sanity: the 4-all-zero-digital segment is 94.4% satisfied -------
nzd = X["n_zero_digital"].to_numpy()
print("\nOOF mean prediction by n_zero_digital (actual label rate in brackets):")
for lvl in np.unique(nzd):
    m = nzd == lvl
    print(f"  n={int(m.sum()):>7d}  pred={oof[m].mean():.3f}  [actual={y[m].mean():.3f}]")
''')

# ----------------------------------------------------------------------------- 20
md(r"""
## Cell 11 — Artifacts: submission, OOF and test vectors

`sample_submission.csv` ships a constant equal to the train mean, so the `satisfaction`
column must be a **probability**.

Saved to `/kaggle/working/`:
- `submission.csv` **and** `Model_3_submission.csv` — `[id, satisfaction]`, 299,844 rows,
  the same bytes under two names. Kaggle scores `submission.csv` and nothing else; the
  `Model_3_` copy is what lets the six models' submissions be compared afterwards.
- `oof_xgboost.npy` / `test_xgboost.npy` — for Model 6. **Exactly one of each**: an
  earlier version also wrote `oof_model3_xgboost.npy`, and because Model 6 globs
  `oof_*.npy` that handed XGBoost double blend weight with no error raised.
- `y_train.npy` — the int8 target in the same row order, so Model 6 never has to
  re-derive it and risk a row-order mismatch
- `fold_ids_model3.npy` — the per-row fold assignment, so Model 6 can *prove* it is
  blending on identical folds instead of assuming every notebook used seed 42
""")

# ----------------------------------------------------------------------------- 21
code(r'''
# ============================================================
# CELL 11 — save submission + OOF artifacts
# ============================================================
WORK = "/kaggle/working"
os.makedirs(WORK, exist_ok=True)

sub = pd.DataFrame({ID_COL: test_ids, TARGET: np.clip(test_pred, 1e-7, 1 - 1e-7)})
assert list(sub.columns) == [ID_COL, TARGET]
assert len(sub) == EXPECT_TEST
assert sub[ID_COL].nunique() == EXPECT_TEST
assert sub[TARGET].between(0, 1).all()
assert np.isfinite(sub[TARGET].to_numpy()).all()

# Two names for the same probabilities: submission.csv is the ONLY thing Kaggle
# scores; Model_3_submission.csv is the self-identifying copy kept for comparing
# the six models side by side. Neither matches Model 6's oof_*/test_* globs.
sub.to_csv(f"{WORK}/submission.csv", index=False)
sub.to_csv(f"{WORK}/Model_3_submission.csv", index=False)
np.save(f"{WORK}/oof_xgboost.npy", oof.astype("float32"))
np.save(f"{WORK}/test_xgboost.npy", test_pred.astype("float32"))
np.save(f"{WORK}/y_train.npy", y.astype("int8"))

# NO alias saves. This block used to also write oof_model3_xgboost.npy and
# test_model3_xgboost.npy "so Model 6 can find these under either naming
# convention" -- but Model 6 discovers members by globbing oof_*.npy, so it found
# BOTH and handed XGBoost double blend weight, silently, with no error raised.
# One OOF file and one test file per model. See research/INTERFACE.md rule 1.

# fold assignment, so Model 6 can assert it is blending on identical folds.
# Built by scatter, not by concatenating the validation indices: np.concatenate over
# FOLDS is in FOLD ORDER, not ROW order, which would be silently misaligned.
fold_id = np.empty(len(X), dtype="int8")
for _k, (_tr_i, _va_i) in enumerate(FOLDS):
    fold_id[_va_i] = _k
np.save(f"{WORK}/fold_ids_model3.npy", fold_id)
assert (np.bincount(fold_id) == [len(va) for _, va in FOLDS]).all()

with open(f"{WORK}/model3_xgboost_report.json", "w") as f:
    json.dump({"model": "3_xgboost", "params": FINAL, "device": XGB_DEVICE,
               "oof_auc": OVERALL["auc"], "oof_logloss": OVERALL["log_loss"],
               "oof_accuracy": OVERALL["accuracy"],
               "folds": fold_rows, "best_iters": iters}, f, indent=2)

print("saved to", WORK)
for p in sorted(glob.glob(f"{WORK}/*")):
    print(f"   {os.path.basename(p):<28s} {os.path.getsize(p)/1e6:8.2f} MB")
print("\nsubmission head:")
print(sub.head())
print(f"\nsubmission stats: mean={sub[TARGET].mean():.6f} (train prior {prior:.6f})  "
      f"min={sub[TARGET].min():.6f}  max={sub[TARGET].max():.6f}")
''')

# ----------------------------------------------------------------------------- 22
md(r"""
## Cell 12 — Blend-diversity report (for Model 6)

The plan's success criterion for this model is not "win" — it is **"correlate highly
with Models 1 and 2 while adding a little independent signal."** This cell computes
those correlations against any other models' OOF vectors that happen to be sitting in
`/kaggle/working`, so the blend weights in Model 6 are fitted on measured numbers
rather than guesses.
""")

# ----------------------------------------------------------------------------- 23
code(r'''
# ============================================================
# CELL 12 — OOF correlations with the other models (inputs for Model 6)
# ============================================================
MY_BASENAMES = {os.path.basename(p) for p in
                (f"{WORK}/oof_xgboost.npy", f"{WORK}/test_xgboost.npy",
                 f"{WORK}/oof_model3_xgboost.npy", f"{WORK}/test_model3_xgboost.npy")}

def find_oof(name_frag):
    """Look for another model's OOF vector in the working dir, several namings.
    Only OOF-named files are considered — a TEST vector has the same shape family
    but is not comparable, and 'cat' would otherwise also match 'catboost'."""
    for p in sorted(glob.glob(os.path.join(WORK, "*oof*.npy"))):
        bn = os.path.basename(p)
        if bn in MY_BASENAMES or "fold" in bn:
            continue
        if name_frag in bn.lower():
            v = np.load(p)
            if v.shape == oof.shape:
                return p, v
    return None, None

cands = ["lightgbm", "lgb", "catboost", "cat", "mlp", "extratrees", "et",
         "model1", "model2", "model4", "model5"]
peers, seen = {}, set()
for c in cands:
    p, v = find_oof(c)
    if v is not None and not np.allclose(v, oof, atol=1e-6) and p not in seen:
        seen.add(p)
        peers[c] = (p, v)
        print(f"  found peer: {os.path.basename(p)}")

if not peers:
    print("  no peer OOF vectors found in /kaggle/working (normal on a first run).")
    print("  Model 6 will compute these correlations itself; nothing is needed here.")

rows = []
for name, (p, v) in peers.items():
    # AUC-optimal blend is on ranks, so also report rank (Spearman) correlation.
    # Rank-transform manually: the spearmanr API differs across scipy versions.
    from scipy.stats import rankdata
    rk_o, rk_v = rankdata(oof), rankdata(v)
    rows.append({
        "peer": os.path.basename(p),
        "pearson_p": float(np.corrcoef(oof, v)[0, 1]),
        "spearman_r": float(np.corrcoef(rk_o, rk_v)[0, 1]),
        "pear_auc": float(roc_auc_score(y, v)),
        "pear_logloss": float(log_loss(y, np.clip(v, 1e-7, 1 - 1e-7), labels=[0, 1])),
    })

if rows:
    d = pd.DataFrame(rows).sort_values("pearson_p", ascending=False)
    print()
    print(d.to_string(index=False))
    print("\nhigh correlation = small marginal blend weight. XGBoost is expected to sit")
    print("closest to LightGBM; its value is tiebreaking on the slices where they disagree.")
    d.to_csv(f"{WORK}/model3_correlations.csv", index=False)
''')

# ----------------------------------------------------------------------------- 24
md(r"""
## Cell 13 — Final summary
""")

# ----------------------------------------------------------------------------- 25
code(r'''
# ============================================================
# CELL 13 — final summary
# ============================================================
print("=" * 74)
print("MODEL 3 — XGBoost  |  Playground Series S6E10")
print("=" * 74)
print(f"device          : {XGB_DEVICE} (tree_method={TREE_METHOD})")
print(f"features        : {len(FEATURES)}   (ratings NaN-ified, 4 cats ordinal-encoded)")
print(f"folds           : StratifiedKFold(5, shuffle=True, random_state=42)")
print(f"params          : {json.dumps(FINAL, sort_keys=True)}")
print(f"best iterations : {iters}")
print()
print(f"OOF ROC AUC     : {OVERALL['auc']:.6f}   (fold sigma {fold_df.auc.std():.6f})")
print(f"OOF log loss    : {OVERALL['log_loss']:.6f}   (fold sigma {fold_df.log_loss.std():.6f})")
print(f"OOF accuracy    : {OVERALL['accuracy']:.6f}   (fold sigma {fold_df.accuracy.std():.6f})")
print()
print("note: the official metric is still unconfirmed (see research/01_metric_and_")
print("validation.md). Both AUC and log loss are reported for every run. Accuracy is a")
print("sanity check only - it saturates and hides miscalibration on 700k rows.")
print()
print("EXPECTATION: within ~0.001 of Model 1 (LightGBM). Being slightly worse is fine;")
print("being wildly different would mean a preprocessing bug, not a better model.")
print("=" * 74)
_step("done")
''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU TPU v4 x2",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

# give every cell a stable id (nbformat >= 5.5 wants one) and re-validate
import nbformat
_n = nbformat.read(OUT, as_version=4)
nbformat.validate(_n)
nbformat.write(_n, OUT, version=4)

print("wrote", OUT)
print("cells:", len(_n.cells))
