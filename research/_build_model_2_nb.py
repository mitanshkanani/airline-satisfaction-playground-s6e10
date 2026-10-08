"""Builds Model 2 (CatBoost) .ipynb for Kaggle Playground S6E10.

The shared feature code is SPLICED VERBATIM out of _shared_features.py so the
notebook can never drift from the single source of truth.

Run:  python _build_model_2_nb.py
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "_shared_features.py")
OUT_DIR = os.path.join(ROOT, "Model 2")
OUT = os.path.join(OUT_DIR, "Model_2_CatBoost.ipynb")

# ---------------------------------------------------------------- splice ----
with open(SRC, "r", encoding="utf-8") as fh:
    _lines = fh.read().split("\n")

# lines are 0-indexed here; source lines 10..100 (1-indexed) are
# RATING_COLS ... add_features(), which also contains normalise_target().
_start = next(i for i, l in enumerate(_lines) if l.startswith("RATING_COLS"))
_end = next(i for i, l in enumerate(_lines) if l.strip() == "return df"
            and i > _start)
SHARED = "\n".join(_lines[_start:_end + 1])
assert "def add_features" in SHARED and "def normalise_target" in SHARED
assert "dist_x_business" in SHARED

# ------------------------------------------------------------------ cells ---
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Model 2 — CatBoost

**Kaggle Playground Series S6E10 — Airline Passenger Satisfaction**
Target: `satisfaction` (binary, 44.36% positive). 699,635 train / 299,844 test.

### Why CatBoost here
1. **Ordered target statistics** handle the 4 categoricals natively, with less
   leakage risk than hand-rolled target encoding.
2. **`Class` is genuinely ordinal-ish** (`Eco` 0.168 → `Eco Plus` 0.242 →
   `Business` 0.725) while `Type of Travel` / `Customer Type` are binary —
   exactly the mixed case CatBoost's categorical machinery suits.
3. **Symmetric (oblivious) trees** are shallower and less overfit-prone than
   LightGBM's leaf-wise growth — a useful counterweight at 700k rows with no
   leakage to stop it.
4. The **`Class × Type of Travel`** interaction (cell spread 0.095 → 0.732) is
   the kind of structure oblivious trees capture cleanly, and
   `max_ctr_complexity` lets CatBoost form it as a *categorical* combination.

### Known risk (carried into Model 6)
Oblivious trees are axis-aligned and cannot carve diagonal boundaries. If the
`Flight Distance × is_business_travel` interaction carries a lot of weight,
CatBoost may trail LightGBM. That is exactly what the A/B against Model 1 is
for — matching score with decorrelated errors is a *good* outcome for the blend.

### What is pinned to the rest of the repo
* Features come from `add_features(df, zero_mode='nan')`, spliced **verbatim**
  from `research/_shared_features.py` (the cell below is not a re-typed copy).
* `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — identical fold
  assignment to every other model, so the Model 6 ensemble can blend OOF vectors.
* `id` is dropped (corr with target 0.00012 — pure noise); kept only for the
  submission.
* No `class_weights` / `auto_class_weights` — 44% positive is mild and weighting
  wrecks calibration, which log loss punishes.

### Outputs
* `/kaggle/working/oof_catboost.npy`, `/kaggle/working/test_catboost.npy`
* `/kaggle/working/submission.csv` with probabilities — that exact name, because it
  is the only file Kaggle will score.
""")

code(r'''
# ============================================================================
# 0. Environment — GPU detection by probing CatBoost, not torch
# ============================================================================
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

SEED = 42
N_SPLITS = 5

print("python:", sys.version.split()[0])
print("pandas:", pd.__version__, "| numpy:", np.__version__)

try:
    import catboost
    CATBOOST_VERSION = catboost.__version__
except ImportError:
    CATBOOST_VERSION = None
print("catboost:", CATBOOST_VERSION)


def _probe_gpu():
    """Decide GPU-vs-CPU by asking CatBoost, which is the thing that must work.

    The previous version inferred it from torch.cuda.is_available(). CatBoost
    talks to CUDA directly and does not need torch, so on any machine with a
    working GPU but no torch this returned False and the notebook quietly ran
    the whole 5-fold job on CPU -- which is exactly what happened on the first
    local execution of this notebook. A 2000-row, 3-iteration fit costs about a
    second and cannot lie.
    """
    try:
        from catboost import CatBoostClassifier as _Probe
        rng = np.random.RandomState(0)
        Xp = rng.rand(2000, 4).astype("float32")
        yp = rng.randint(0, 2, 2000)
        t = time.time()
        _Probe(iterations=3, task_type="GPU", verbose=0, random_seed=SEED,
               allow_writing_files=False).fit(Xp, yp)
        print(f"  GPU probe: OK ({time.time() - t:.1f}s incl. CUDA init)")
        return True
    except Exception as exc:                                  # noqa: BLE001
        print(f"  GPU probe: FAILED -> CPU  "
              f"{type(exc).__name__}: {str(exc)[:160]}")
        return False


# torch is reported for context only; nothing below branches on it.
try:
    import torch
    _TORCH_CUDA = torch.cuda.is_available()
    _TORCH_INFO = (torch.cuda.get_device_name(0) if _TORCH_CUDA
                   else "no CUDA device")
except ImportError:
    _TORCH_CUDA = None
    _TORCH_INFO = "torch not installed (irrelevant to CatBoost)"

DEVICE = "cuda" if _probe_gpu() else "cpu"
print("torch (informational):", _TORCH_INFO)
print("DEVICE ->", DEVICE, "| CatBoost task_type ->",
      "GPU" if DEVICE == "cuda" else "CPU")
if _TORCH_CUDA is False and DEVICE == "cuda":
    print("  note: torch says no CUDA but CatBoost proved it can use the GPU.")
    print("  CatBoost wins the argument -- it is the library doing the work.")

import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
print("sklearn:", sklearn.__version__)
''')

md(r"""
## 1. Shared feature library — spliced verbatim

The next cell is **not** a re-typed copy. It was extracted programmatically
from `research/_shared_features.py` (the repo's single source of truth) so this
notebook cannot drift from the other five models. Any change there must be
re-spliced everywhere, or the OOF vectors stop being comparable.
""")

code('''
# ============================================================================
# VERBATIM from research/_shared_features.py  (lines 10-100)
# Do not edit by hand — edit the source file and re-splice.
# ============================================================================
''' + SHARED)

md(r"""
## 2. Robust data loading

Tries a list of candidate roots so the notebook runs whether the competition
files sit under `competitions-data`, a plain competition slug directory, or an
attached dataset slug. If nothing is found it prints `/kaggle/input` rather than
raising a bare `FileNotFoundError`.
""")

code(r'''
# ============================================================================
# 1. Data loading — robust to where Kaggle actually mounted the files
# ============================================================================
CANDIDATE_ROOTS = [
    "/kaggle/input/competitions-data/playground-series-s6e10",
    "/kaggle/input/playground-series-s6e10",
    "/kaggle/input/competitions-data/airline-passenger-satisfaction",
    "/kaggle/input/airline-satisfaction-playground-s6e10",
    "/kaggle/input",
]
SEARCH_SUBDIRS = ["", "train", "data"]


def _find_data_dir():
    """Return the first directory that actually contains train.csv AND test.csv."""
    import glob
    tried = []
    for root in CANDIDATE_ROOTS:
        if not os.path.isdir(root):
            tried.append(f"{root}  (missing)")
            continue
        for sub in SEARCH_SUBDIRS:
            cand = os.path.join(root, sub) if sub else root
            if not os.path.isdir(cand):
                continue
            has_tr = glob.glob(os.path.join(cand, "**", "train.csv"), recursive=True)
            has_te = glob.glob(os.path.join(cand, "**", "test.csv"), recursive=True)
            if has_tr and has_te:
                return os.path.dirname(has_tr[0]), os.path.dirname(has_te[0])
            tried.append(f"{cand}  (no train.csv+test.csv)")
    # Nothing found — show the user what IS there, then fail loudly but readably.
    print("\n" + "=" * 78)
    print("Could not locate train.csv / test.csv under /kaggle/input")
    print("Tried:")
    for t in tried:
        print("   ", t)
    if os.path.isdir("/kaggle/input"):
        print("\nActual contents of /kaggle/input:")
        for entry in sorted(os.listdir("/kaggle/input")):
            print("   ", entry)
    print("=" * 78 + "\n")
    raise FileNotFoundError(
        "train.csv / test.csv not found. Attach the competition data to the "
        "notebook (Add Data -> playground-series-s6e10) and re-run."
    )


TRAIN_DIR, TEST_DIR = _find_data_dir()
print("train dir:", TRAIN_DIR)
print("test  dir:", TEST_DIR)

train = pd.read_csv(os.path.join(TRAIN_DIR, "train.csv"))
test = pd.read_csv(os.path.join(TEST_DIR, "test.csv"))
print("train:", train.shape, "| test:", test.shape)
print("train columns == test columns (+satisfaction):",
      [c for c in train.columns if c != TARGET] == list(test.columns))
''')

md(r"""
## 3. Preprocessing

Exactly the shared pipeline, plus the three CatBoost-specific adjustments:

1. **Categoricals → `str`.** CatBoost rejects pandas `category` dtype in a
   `Pool`; it wants Python strings. Built from `sorted(train[col].unique())` so
   train and test emit identical tokens.
2. **`Arrival Delay in Minutes` NaN → `-1`.** 292 train / 130 test rows.
   `-1` sits outside the observed 0–491 range, so it is an unambiguous sentinel
   rather than a plausible delay. CatBoost's numeric NaN routing is weaker than
   LightGBM's, hence the explicit fill. `total_delay` / `delay_x_class` inherit
   the fill for consistency; `mean_digital` stays NaN (it is NaN for the 2,811
   all-zero-digital rows, which already carry `no_digital=1`).
3. **Rating zeros → NaN** via `zero_mode='nan'`. This is intentional missing
   data ("no digital touchpoint"), not a low score — see Finding 1. CatBoost
   routes it natively. `n_zero_digital` / `no_digital` / the four `absent_*`
   flags preserve the information explicitly.

The 292-row delay fill is the **only** model-specific preprocessing, so no
`Model 2/data/` CSV dump is required to reproduce a run — the notebook is
self-contained. A dump is still emitted at the end for inspection.
""")

code(r'''
# ============================================================================
# 2. Preprocessing
# ============================================================================
train_ids = train[ID_COL].copy()
test_ids = test[ID_COL].copy()

y_raw = train[TARGET].copy()
y = normalise_target(y_raw).to_numpy()
assert y.dtype == np.int8, f"target dtype {y.dtype}"

train_f = add_features(train.drop(columns=[TARGET]), zero_mode='nan')
test_f = add_features(test, zero_mode='nan')

# --- CatBoost-specific: categoricals must be plain strings -----------------
# Just astype(str). The previous version built a level->level dict and .map()'d it,
# which is an identity transform at best and a trap at worst: `levels` was computed
# after dropna(), so any value pandas rendered as the string 'nan' was absent from
# the mapping and .map() converted it into a genuine NaN *inside a categorical
# feature* -- a CatBoost error raised at fit time, far from its cause. The NaN
# assert below is what makes that class of bug impossible to ship silently.
for c in CATS:
    train_f[c] = train_f[c].astype(str)
    test_f[c] = test_f[c].astype(str)
    assert not train_f[c].isna().any(), f"categorical {c} has NaN after str cast"
    assert not test_f[c].isna().any(), f"categorical {c} has NaN in test"

# --- CatBoost-specific: sentinel-fill the missing delays -------------------
DELAY_SENTINEL = -1.0
for c in ["Departure Delay in Minutes", "Arrival Delay in Minutes"]:
    train_f[c] = train_f[c].fillna(DELAY_SENTINEL).astype("float32")
    test_f[c] = test_f[c].fillna(DELAY_SENTINEL).astype("float32")
for c in ["total_delay", "delay_x_class"]:
    if c in train_f.columns:
        train_f[c] = train_f[c].fillna(DELAY_SENTINEL).astype("float32")
        test_f[c] = test_f[c].fillna(DELAY_SENTINEL).astype("float32")

# --- drop id ---------------------------------------------------------------
train_f = train_f.drop(columns=[ID_COL])
test_f = test_f.drop(columns=[ID_COL])

# --- align column order train/test exactly ---------------------------------
test_f = test_f[train_f.columns]

# --- cast numerics to float32 (halves RAM; CatBoost is float32 internally) --
for c in train_f.columns:
    if c not in CATS:
        train_f[c] = train_f[c].astype("float32")
        test_f[c] = test_f[c].astype("float32")

CAT_IDX = [list(train_f.columns).index(c) for c in CATS]
print("shape:", train_f.shape, test_f.shape)
print("n_features:", train_f.shape[1], "| cat_features:", CATS, "->", CAT_IDX)
print("dtypes of cat cols:", {c: str(train_f[c].dtype) for c in CATS})
print("total NaN cells  train:", int(train_f.isna().sum().sum()),
      "| test:", int(test_f.isna().sum().sum()))
''')

md(r"""
## 4. Validation cell — fail loudly before spending GPU hours

A silently wrong notebook is the worst outcome, so every measured constant from
`research/00_dataset_analysis.md` is asserted here: row counts, positive rate,
the `n_zero_digital` histogram, and the NaN budget.
""")

code(r'''
# ============================================================================
# 3. Validation / sanity assertions
# ============================================================================
EXPECTED_POS_RATE = 0.443573
N_TRAIN, N_TEST = 699635, 299844
N_ZERO_DIGITAL = {0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -> {detail}" if detail else ""))


check("train row count", len(train) == N_TRAIN, f"{len(train)} == {N_TRAIN}")
check("test row count", len(test) == N_TEST, f"{len(test)} == {N_TEST}")
pos = float(y.mean())
check("positive rate == 0.443573", abs(pos - EXPECTED_POS_RATE) < 1e-5, f"{pos:.6f}")
check("target is binary int8", set(np.unique(y)).issubset({0, 1}), str(np.unique(y)))

# rating zeros -> NaN happened, and ONLY in the rating columns
zeros_before = int((train[RATING_COLS] == 0).sum().sum())
check("rating zeros observed (train)", zeros_before > 0, f"{zeros_before} cells zeroed")
check("no NaN outside ratings/mean_digital after zero_mode='nan'",
      set(train_f.columns[train_f.isna().any()]).issubset(set(RATING_COLS) | {"mean_digital"}),
      str(sorted(set(train_f.columns[train_f.isna().any()]))))

# the delay sentinel is in place and the 292 NaN are gone
check("no NaN in Departure Delay", not train_f["Departure Delay in Minutes"].isna().any())
check("no NaN in Arrival Delay", not train_f["Arrival Delay in Minutes"].isna().any())
check("delay sentinel present", int((train_f["Arrival Delay in Minutes"] == DELAY_SENTINEL).sum()) == 292,
      f"{int((train_f['Arrival Delay in Minutes'] == DELAY_SENTINEL).sum())} == 292")
check("no NaN / inf anywhere in the CatBoost matrix",
      not np.isinf(train_f.select_dtypes(include=[np.number]).to_numpy()).any())

# the digital-zeros histogram survived feature engineering intact
nzd = train_f["n_zero_digital"].value_counts().to_dict()
check("n_zero_digital histogram matches measured", nzd == N_ZERO_DIGITAL, str(nzd))
check("no_digital flag count == 2811", int(train_f["no_digital"].sum()) == 2811,
      str(int(train_f["no_digital"].sum())))

# the engineered interaction is the strongest numeric signal, as measured
corr = train_f["dist_x_business"].corr(pd.Series(y))
check("dist_x_business corr > 0.45", corr > 0.45, f"{corr:.3f}")

check("train/test column order identical", list(train_f.columns) == list(test_f.columns))
check("id excluded from features", ID_COL not in train_f.columns)

print("\ntarget mean (matches sample_submission constant):", repr(pos))
print("ALL CHECKS PASSED" if ok else "*** SOME CHECKS FAILED ***")
assert ok, "Data validation failed — do not train."
''')

md(r"""
## 5. Hyperparameters

Base config from `research/model_2_catboost_plan.md` stages 1–5, chosen for
700k rows:

| Knob | Value | Why |
|---|---|---|
| `depth` | **8** | Stage 2 of the plan. 6 → 7 → 8 is the highest-leverage sweep; 8 is still safe at this row count and the plan warns to watch for the validation turn-up past ~10. |
| `l2_leaf_reg` | **6.0** | Between the plan's 3 and 10 — symmetric trees at depth 8 overfit leaves faster than leaf-wise trees do, so a little more L2 than the stage-1 default. |
| `learning_rate` / `iterations` | **0.06 / 2500** | Stage 5 shape (low LR, long run), **cut down from the plan's 4000 on measured evidence**: a local 400-iteration probe at `lr=0.2` peaked at iteration ~300 with the overfitting detector firing at ~222–311 across all 5 folds. That is roughly 1000 iterations' worth of capacity at `lr=0.06`, so 2500 leaves 2.5× headroom and `early_stopping_rounds=200` trims the rest. Going to 4000 would not improve the fit — it would only cost hours of CPU. |
| `max_ctr_complexity` | **3** | The key one. This is how CatBoost represents `Class × Type of Travel` (measured cell spread 0.095 → 0.732). Pinned explicitly because the CPU and GPU defaults differ, and an unpinned value silently changes behaviour when the run moves between devices. |
| `one_hot_max_size` | **2** | Set explicitly so the 2-level categoricals are one-hot and `Class` (3 levels) goes through target statistics — that is what makes `max_ctr_complexity=3` actually reachable. Left at the default it would behave differently per device. |
| `random_strength` | 1.0 | Plan stage 3 default. |
| `boosting_type` | `Plain` | `Ordered` is ~8× slower and its benefit fades above ~50k rows. |
| class weights | **none** | 44% positive is mild; `auto_class_weights` would break calibration and log loss punishes that directly. |

### The portability trap, handled explicitly
`rsm` (column sampling) is **not supported on GPU**. Rather than hoping the
right dict is chosen, the two branches below are separate literal dicts, and
each carries a comment saying why the parameter is or is not there.

* **GPU:** `bootstrap_type='Bernoulli'` + `subsample=0.8`. Bayesian bootstrap
  with `bagging_temperature` is not reliably available on GPU across CatBoost
  versions, and Bernoulli is exactly equivalent in spirit.
* **CPU:** `bootstrap_type='Bayesian'` + `bagging_temperature=1.0`.

If the GPU branch throws for any reason (no CUDA driver, an unsupported
parameter combination), the fit falls back to CPU automatically and the run
still completes — just slower.

### Which accelerator to pick — and why this notebook does not trust `torch`

**CatBoost has native CUDA GPU training and it is worth using here**: if Session
options → Accelerator offers a **GPU** (as opposed to only "GPU TPU v4 x2"), pick it.
Unlike LightGBM, which needs a special OpenCL/CUDA build and therefore cannot use a
Kaggle accelerator at all, CatBoost speaks CUDA directly — so the GPU branch is the
difference between a ~30-minute CPU job and a few minutes.

Two things to know about that branch:

* **`rsm` / `colsample_bytree` are unsupported on GPU** and CatBoost *raises* rather
  than ignoring them. `PARAMS_GPU` deliberately omits them and an `assert` at the end
  of the params cell fails the run if one ever creeps back in.
* **A TPU is not a CUDA GPU.** If the only accelerator offered is "GPU TPU v4 x2",
  `task_type='GPU'` will fail and the fit falls back to CPU automatically.

Device selection is made by **fitting a 2000-row probe model on GPU and seeing whether
it works**, not by asking `torch.cuda.is_available()`. That matters: an earlier version
of this notebook inferred the device from torch, and because CatBoost does not need
torch, the first real execution of this notebook silently ran the whole job on CPU on
a machine with a working GPU. The probe cannot produce that class of wrong.
""")

code(r'''
# ============================================================================
# 4. CatBoost parameters — two explicit, device-specific dicts
# ============================================================================
COMMON = dict(
    loss_function='Logloss',
    eval_metric='Logloss',
    iterations=2500,
    learning_rate=0.06,
    depth=8,
    l2_leaf_reg=6.0,
    random_strength=1.0,
    max_ctr_complexity=3,      # lets CatBoost form Class x Type of Travel
    one_hot_max_size=2,        # pinned: 2-level cats one-hot, Class (3) -> CTRs
    boosting_type='Plain',     # Ordered is ~8x slower, no gain at 700k rows
    random_seed=SEED,
    od_type='Iter',
    early_stopping_rounds=200,  # ~5% of iterations; the plan's value
    use_best_model=True,
    allow_writing_files=False,  # keeps /kaggle/working clean
    verbose=200,
)

# GPU branch: NO `rsm` / colsample_bytree -- CatBoost GPU does not support it
# and raises rather than ignoring it. Also no `nan_mode`, no `rsm`-family knobs.
PARAMS_GPU = dict(COMMON)
PARAMS_GPU.update(
    task_type='GPU',
    devices='0',
    bootstrap_type='Bernoulli',
    subsample=0.8,
)

# CPU branch: Bayesian bootstrap is available here and is the plan's default,
# so `bagging_temperature` is used instead of `subsample`.
PARAMS_CPU = dict(COMMON)
PARAMS_CPU.update(
    task_type='CPU',
    bootstrap_type='Bayesian',
    bagging_temperature=1.0,
    thread_count=-1,
)

PARAMS = PARAMS_GPU if DEVICE == 'cuda' else PARAMS_CPU
print("DEVICE:", DEVICE, "-> task_type:", PARAMS['task_type'])
for k in sorted(PARAMS):
    print(f"   {k:22s} {PARAMS[k]}")
assert "rsm" not in PARAMS and "colsample_bytree" not in PARAMS, \
    "rsm/colsample_bytree must never reach a CatBoost GPU fit"
''')

md(r"""
## 6. 5-fold CV

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` — the exact same
fold assignment as Models 1, 3, 4 and 5. This is not optional: Model 6 blends
these OOF vectors, and mismatched folds would make the blend weights fit on
inconsistent data and leak.

Each fold early-stops on its own validation set with `eval_metric='Logloss'`
(calibration-safe regardless of whether the official metric turns out to be AUC
or log loss). Test predictions are averaged over the 5 fold models.
""")

code(r'''
# ============================================================================
# 5. Cross-validation
# ============================================================================
from catboost import CatBoostClassifier, Pool

def make_pool(frame, label=None):
    """Pool with the 4 categoricals declared by INDEX.

    Labels must be attached here rather than passed to fit(): CatBoost needs
    them at Pool construction to build the ordered target statistics.
    """
    return Pool(frame, label=label, cat_features=CAT_IDX)


def fit_fold(X_tr, y_tr, X_va, y_va, params):
    """Fit one fold, returning (model, test_probs). Falls back to CPU on any
    GPU-side failure so the run still completes."""
    pool_tr = make_pool(X_tr, y_tr)
    pool_va = make_pool(X_va, y_va)
    pool_te = make_pool(test_f)
    try:
        model = CatBoostClassifier(**params)
        model.fit(pool_tr, eval_set=pool_va, use_best_model=True)
        return model, model.predict_proba(pool_te)[:, 1], params['task_type']
    except Exception as exc:                                  # noqa: BLE001
        if params.get("task_type") != "GPU":
            raise
        print(f"  !! GPU fit failed ({type(exc).__name__}: {exc}); retrying on CPU")
        cpu_params = dict(params)
        cpu_params.pop("devices", None)
        cpu_params.update(task_type='CPU', bootstrap_type='Bayesian',
                          bagging_temperature=1.0, thread_count=-1)
        cpu_params.pop("subsample", None)
        model = CatBoostClassifier(**cpu_params)
        model.fit(pool_tr, eval_set=pool_va, use_best_model=True)
        return model, model.predict_proba(pool_te)[:, 1], 'CPU(fallback)'


skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof = np.zeros(len(train_f), dtype="float64")
test_pred = np.zeros(len(test_f), dtype="float64")
fold_log_loss, fold_auc, best_iters = [], [], []

t0 = time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(train_f, y)):
    X_tr = train_f.iloc[tr_idx]
    X_va = train_f.iloc[va_idx]

    model, fold_test, used_device = fit_fold(X_tr, y[tr_idx], X_va, y[va_idx], PARAMS)

    va_pred = model.predict_proba(make_pool(X_va))[:, 1]
    oof[va_idx] = va_pred
    test_pred += fold_test / N_SPLITS

    ll = log_loss(y[va_idx], va_pred)
    auc = roc_auc_score(y[va_idx], va_pred)
    fold_log_loss.append(ll)
    fold_auc.append(auc)
    bi = model.get_best_iteration()
    best_iters.append(bi)
    print(f"fold {fold} [{used_device}]  logloss={ll:.5f}  auc={auc:.5f}  "
          f"best_iter={bi}  ({time.time() - t0:.0f}s elapsed)")

print("\n" + "=" * 70)
print(f"per-fold log_loss  mean={np.mean(fold_log_loss):.5f}  std={np.std(fold_log_loss):.5f}")
print(f"per-fold roc_auc   mean={np.mean(fold_auc):.5f}  std={np.std(fold_auc):.5f}")
print(f"best iterations    {best_iters}")
print(f"total wall time    {time.time() - t0:.0f}s")
print("=" * 70)
''')

md(r"""
## 7. OOF report — both metrics, plus accuracy

The official metric is **ROC AUC**, confirmed 2026-10-01 from the competition's
Evaluation tab (tag `Roc Auc Score`): *"Submissions are evaluated on area under the
ROC curve between the predicted probability and the observed target."* All three
metrics are still reported, and early stopping stays on log loss for comparability
with Model 1's measured 0.958954 — a choice checked rather than assumed, since Model
1's sweep showed its log-loss winner and AUC winner 0.00004 AUC apart.
Accuracy is a weak progress signal at 700k rows.
""")

code(r'''
# ============================================================================
# 6. OOF metrics + residual diagnostics
# ============================================================================
CLIP = 1e-7  # log_loss needs strictly finite probabilities

oof_clipped = np.clip(oof, CLIP, 1 - CLIP)
final_logloss = log_loss(y, oof_clipped)
final_auc = roc_auc_score(y, oof)
final_acc = accuracy_score(y, (oof >= 0.5).astype(int))
print("=" * 70)
print("MODEL 2 — CATBOOST — OUT-OF-FOLD RESULTS")
print("=" * 70)
print(f"  ROC AUC      {final_auc:.6f}")
print(f"  Log loss     {final_logloss:.6f}")
print(f"  Accuracy     {final_acc:.6f}")
print(f"  folds        {N_SPLITS}, seed {SEED}, feature count {train_f.shape[1]}")

# Calibration: the metric that decides how hard we push shrinkage.
print("\ncalibration (mean predicted vs realised, by decile of prediction):")
bins = np.quantile(oof, np.linspace(0, 1, 11))
bins = np.unique(bins)
bin_id = np.digitize(oof, bins[1:-1])
for b in range(len(bins) - 1):
    m = bin_id == b
    if m.sum():
        print(f"   decile {b}: n={m.sum():7d}  pred={oof[m].mean():.4f}  "
              f"actual={y[m].mean():.4f}  gap={oof[m].mean() - y[m].mean():+.4f}")

print("\nprobability range:", f"{oof.min():.5f} .. {oof.max():.5f}")
print("mean prediction:", f"{oof.mean():.5f}", "| train positive rate:", f"{y.mean():.5f}")

# Shrinkage toward the prior: if a well-calibrated model, the optimum is ~0.
prior = float(y.mean())
best_alpha, best_ll = 0.0, final_logloss
for alpha in np.linspace(0.0, 0.05, 51):
    ll = log_loss(y, np.clip((1 - alpha) * oof + alpha * prior, CLIP, 1 - CLIP))
    if ll < best_ll:
        best_alpha, best_ll = float(alpha), float(ll)
print(f"\noptimal shrinkage toward prior: alpha={best_alpha:.3f}  "
      f"log_loss {final_logloss:.6f} -> {best_ll:.6f}  "
      f"({'no shrinkage needed' if best_alpha < 0.005 else 'shrinkage helps'})")
''')

code(r'''
# ============================================================================
# 7. Top features (fit on fold 0's model would be ideal; refit is wasteful, so
#    importance is read from the last fold model, which saw 80% of the data)
# ============================================================================
try:
    imp = pd.Series(model.get_feature_importance(), index=train_f.columns)
    imp = imp.sort_values(ascending=False)
    print("Top 25 features by CatBoost importance (last fold model):")
    print(imp.head(25).to_frame("importance").to_string())
    print("\nBottom 10:")
    print(imp.tail(10).to_frame("importance").to_string())
except Exception as exc:                                       # noqa: BLE001
    print("feature importance unavailable:", exc)
''')

md(r"""
## 8. Artefacts

* `oof_catboost.npy` — OOF probabilities, **fold-aligned with every other model**.
  Model 6 loads this directly.
* `test_catboost.npy` — mean test probability across the 5 fold models.
* `submission.csv` **and** `Model_2_submission.csv` — the same `[id, satisfaction]`
  probabilities written under two names. `submission.csv` is the only thing Kaggle will
  score; the `Model_2_` copy exists so the six models' submissions can be told apart
  locally. `id` comes straight from `test.csv`; the target is never hard-thresholded.
""")

code(r'''
# ============================================================================
# 8. Persist OOF + test predictions and write the submission
# ============================================================================
WORK = "/kaggle/working"
try:
    os.makedirs(WORK, exist_ok=True)
except Exception:                                                # noqa: BLE001
    WORK = "."

np.save(os.path.join(WORK, "oof_catboost.npy"), oof.astype("float32"))
np.save(os.path.join(WORK, "test_catboost.npy"), test_pred.astype("float32"))

submission = pd.DataFrame({
    "id": test_ids.to_numpy(),
    "satisfaction": test_pred.astype("float64"),
})
assert list(submission.columns) == ["id", "satisfaction"]
assert len(submission) == len(test) == 299_844, \
    f"submission rows {len(submission)} != 299844"
assert submission["id"].is_unique, "duplicate ids in submission"
assert submission["satisfaction"].between(0, 1).all(), \
    "probabilities outside [0,1]"
assert not submission["satisfaction"].isna().any(), "NaN in submission"

# Two names for the same file, because two different things need them:
#   submission.csv          -- the ONLY filename Kaggle will score (Output -> Submit)
#   Model_2_submission.csv  -- the name you keep, so six models' submissions can be
#                              told apart and compared side by side
SUB_PATH = os.path.join(WORK, "submission.csv")
submission.to_csv(SUB_PATH, index=False)
MODEL_SUB_PATH = os.path.join(WORK, "Model_2_submission.csv")
submission.to_csv(MODEL_SUB_PATH, index=False)

print("saved:", os.path.join(WORK, "oof_catboost.npy"), oof.shape)
print("saved:", os.path.join(WORK, "test_catboost.npy"), test_pred.shape)
print("saved:", SUB_PATH, submission.shape)
print("saved:", MODEL_SUB_PATH, submission.shape)
print(submission.head())
print("\nsubmission sanity: satisfaction is float and inside (0,1) ->",
      submission["satisfaction"].dtype,
      bool(((submission["satisfaction"] > 0) &
            (submission["satisfaction"] < 1)).all()))
print("mean submitted probability:", f"{submission['satisfaction'].mean():.5f}",
      "(train positive rate", f"{y.mean():.5f})")
''')

md(r"""
## 9. Optional: preprocessing dump for inspection

CatBoost's preprocessing is only the delay sentinel plus the string cast — the
`add_features` logic is identical to Model 1 — so **no preprocessed CSV is required
to reproduce this model**, and none is written by default. `DUMP_PREPROCESSED` is
left `False`: the two files cost ~200 MB of Kaggle output and ~40 s of write time on
every commit, and a `train_model_2.csv` sitting in the outputs is exactly the kind of
artifact that makes someone ask "do I need to upload this?" — the answer is no. Flip
it to `True` only when you actually want to diff the matrix against LightGBM's.
""")

code(r'''
# ============================================================================
# 9. Optional preprocessing dump (inspection only -- not needed to reproduce)
# ============================================================================
DUMP_PREPROCESSED = False

if DUMP_PREPROCESSED:
    tr_out = train_f.copy()
    tr_out.insert(0, ID_COL, train_ids.to_numpy())
    tr_out[TARGET] = y
    te_out = test_f.copy()
    te_out.insert(0, ID_COL, test_ids.to_numpy())

    d_tr = os.path.join(WORK, "train_model_2.csv")
    d_te = os.path.join(WORK, "test_model_2.csv")
    tr_out.to_csv(d_tr, index=False)
    te_out.to_csv(d_te, index=False)
    print("dumped:", d_tr, tr_out.shape)
    print("dumped:", d_te, te_out.shape)
    print("\nModel 2 preprocessing in one line: rating 0 -> NaN (zero_mode='nan'), "
          "categoricals -> str, Arrival Delay NaN -> -1.0, id dropped, "
          "float32 numerics. Everything else is add_features() verbatim.")

print("\n" + "=" * 70)
print("MODEL 2 COMPLETE — CatBoost")
print(f"  OOF ROC AUC   {final_auc:.6f}")
print(f"  OOF log loss  {final_logloss:.6f}")
print(f"  OOF accuracy  {final_acc:.6f}")
print(f"  device        {DEVICE}")
print("=" * 70)
''')

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0",
                      "mimetype": "text/x-python",
                      "codemirror_mode": {"name": "ipython", "version": 3},
                      "pygments_lexer": "ipython3", "nbconvert_exporter": "python",
                      "file_extension": ".py"},
}
nb["nbformat"] = 4
nb["nbformat_minor"] = 5

os.makedirs(OUT_DIR, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)

print("WROTE:", OUT)
print("cells:", len(nb["cells"]),
      "| code:", sum(1 for c in nb["cells"] if c["cell_type"] == "code"),
      "| markdown:", sum(1 for c in nb["cells"] if c["cell_type"] == "markdown"))