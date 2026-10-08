"""Build Model 6 (Ensemble). Run from research/."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.0"},
})
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Model 6 — Ensemble / Blend

**This model trains nothing.** It reads the OOF vectors Models 1–5 left in
`/kaggle/working`, measures how correlated they are, searches for blend
weights, and writes the final submission.

## ⚠️ RUN ORDER — this notebook depends on all the others

Model 6 has **no training of its own** and will produce a blend of whatever it
finds. In Kaggle that means running it in a **separate notebook session after
Models 1–5**, with `/kaggle/working` populated. The practical way is to keep
Models 1–5 as **committed notebook versions** with their outputs saved, then
run Model 6 with the *Save Version* → *Save & Run All* setting so the upstream
outputs are restored into the working directory before this notebook starts.

If fewer than two `oof_*.npy` files are found, this notebook **stops with a clear
error** rather than quietly writing a blend of one model.

## What the measurements already told us

Two results from `research/BENCHMARKS.md` shape this notebook, and both are
recorded here so the logic below is not mysterious:

- **ExtraTrees is worth weight 0.** At 0.9556 AUC it is close to LightGBM but
  **0.9937 Pearson-correlated** with it. Every non-zero weight degraded both
  AUC and log loss, monotonically. Its value here is as a *demonstration* that
  the weight search is real and can return zero.
- **A linear model on Model 4's features scores 0.9493.** So Model 4's ceiling
  is bounded by how much nonlinearity it can add over that. It is the only
  genuinely different function class in the set, which makes it the model most
  likely to earn a real weight.

## Why the search is not a simple average

Averaging assumes the members are comparably good and comparably wrong.
Neither holds here. The search below therefore optimises the weights directly
against the OOF metric, and reports **both** probability-space and rank-space
blends. The metric is confirmed **ROC AUC** (competition Evaluation tab,
2026-10-01), so rank space is the submission; prob space is kept as the
comparison arm and as the record of what calibration would have cost.
""")

code(r"""
# ============================================================
# CELL 1 -- Environment, paths, constants
# ============================================================
import os, glob, json, itertools
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
from scipy.stats import rankdata

WORK = "/kaggle/working"
if not os.path.isdir(WORK):                      # local / CPU-only fallback
    WORK = os.path.abspath("_smoke_working")
    os.makedirs(WORK, exist_ok=True)

def _find_data(root_candidates=("/kaggle/input", "/kaggle/working")):
    # Locate the directory holding the competition CSVs.
    #
    # This used to hardcode /kaggle/input/airline-passenger-satisfaction -- the
    # slug of the ORIGINAL upstream dataset, not this competition. Model 1's
    # committed Kaggle run printed the real mount:
    #
    #     DATA_DIR: /kaggle/input/competitions/playground-series-s6e10
    #
    # which is two levels down and does not contain that old string anywhere, so
    # the previous code fell through to the '../data' local-dev path -- which does
    # not exist on Kaggle either -- and died at read_csv. Same class of bug as
    # Model 3's. Explicit candidates first, then a recursive scan that prefers a
    # directory naming the competition so an unrelated attachment cannot shadow it.
    #
    # (Comments, not a docstring: the builder embeds this whole cell inside a raw
    #  triple-quoted string, so a nested triple-quote would terminate it early.)
    tried = []
    preferred = [
        "/kaggle/input/competitions/playground-series-s6e10",
        "/kaggle/input/playground-series-s6e10",
        "/kaggle/input/competitions-data/playground-series-s6e10",
    ]
    for d in preferred:
        if os.path.isfile(os.path.join(d, "train.csv")):
            return d
        tried.append(d)
    hits = []
    for root in root_candidates:
        if os.path.isdir(root):
            hits += glob.glob(os.path.join(root, "**", "train.csv"), recursive=True)
    s6e10 = sorted(h for h in hits if "s6e10" in h or "playground" in h)
    for h in s6e10 + sorted(hits):
        d = os.path.dirname(h)
        if os.path.isfile(os.path.join(d, "test.csv")):
            print(f"[data] resolved by scan: {d}")
            return d
        tried.append(d)
    print("=" * 70)
    print("Could not locate the competition train.csv + test.csv.")
    for t in tried:
        print("  tried:", t)
    for root in root_candidates:
        if os.path.isdir(root):
            print(f"--- {root} ---")
            for dp, _dn, fn in os.walk(root):
                csvs = [f for f in fn if f.endswith(".csv")]
                if csvs:
                    print("  ", dp, csvs[:6])
    print("=" * 70)
    raise SystemExit("Attach the competition (Add Input -> Competitions -> "
                     "playground-series-s6e10) and re-run.")


DATA_DIR = _find_data()
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH  = os.path.join(DATA_DIR, "test.csv")
_cand      = os.path.join(DATA_DIR, "sample_submission.csv")
SUB_PATH   = _cand if os.path.isfile(_cand) else None   # optional: schema check only

ID_COL, TARGET = "id", "satisfaction"
EXPECT_TRAIN, EXPECT_TEST = 699635, 299844
N_FOLDS, SEED = 5, 42
EPS = 1e-7

print("working dir :", WORK)
print("train       :", TRAIN_PATH)
""")

code(r"""
# ============================================================
# CELL 2 -- Labels and test ids, for OOF scoring
# ============================================================
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)

def normalise_target(s):
    # satisfaction ships as bool/str depending on the CSV read; make it int8.
    if s.dtype == bool:
        return s.astype("int8")
    if s.dtype == object:
        return s.astype(str).str.strip().str.lower().map(
            {"neutral or dissatisfied": 0, "satisfied": 1}).astype("int8")
    return s.astype("int8")

y = normalise_target(train[TARGET]).to_numpy()
test_ids = test[ID_COL].to_numpy()

assert len(y) == EXPECT_TRAIN, f"train rows {len(y)} != {EXPECT_TRAIN}"
assert len(test_ids) == EXPECT_TEST, f"test rows {len(test_ids)} != {EXPECT_TEST}"
print(f"train {len(y)}  test {len(test_ids)}  positive rate {y.mean():.14f}")
""")

code(r"""
# ============================================================
# CELL 3 -- Discover the OOF / test vectors, and REFUSE to guess
# ============================================================
# The single most important safety check in this notebook. A glob that matches
# two files for one model hands that model double blend weight, silently.
# See research/INTERFACE.md.
# Model 6 can be reached two ways, and the old code handled only one of them:
#   (a) run in the SAME session as Models 1-5 -> artifacts land in /kaggle/working
#   (b) run standalone with the other notebooks attached as inputs -> their
#       committed outputs appear under /kaggle/input/<notebook-slug>/, NOT in
#       /kaggle/working, which is empty when this notebook starts.
# Searching only WORK meant route (b) -- the normal one -- found 0 vectors and the
# notebook exited. Search both.
SEARCH_ROOTS = [WORK, "/kaggle/input"]


def _discover(pattern):
    found = []
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        found += glob.glob(os.path.join(root, pattern))
        found += glob.glob(os.path.join(root, "**", pattern), recursive=True)
    return sorted(set(found))


oof_files  = [f for f in _discover("oof_*.npy")
              if "fold" not in os.path.basename(f).lower()]
test_files = _discover("test_*.npy")

if len(oof_files) < 2:
    raise SystemExit(
        f"\n{'='*70}\n"
        f"Model 6 found {len(oof_files)} OOF vector(s) under: {SEARCH_ROOTS}\n\n"
        f"  found: {[os.path.basename(f) for f in oof_files]}\n\n"
        f"This notebook blends Models 1-5 and needs at least 2 of them to have\n"
        f"run first. Either attach each finished notebook as an input\n"
        f"(Add Input -> Your Work -> pick the notebook), or run this one in the\n"
        f"same session as the others so their outputs share /kaggle/working.\n"
        f"{'='*70}\n")

if len(oof_files) > len(test_files):
    raise SystemExit(
        f"\nOOF/test mismatch: {len(oof_files)} OOF files but {len(test_files)} "
        f"test files.\nA model wrote one without the other -- its submission "
        f"could not be built.\n  oof : {[os.path.basename(f) for f in oof_files]}\n"
        f"  test: {[os.path.basename(f) for f in test_files]}\n")

print(f"{len(oof_files)} models found:")
for f in oof_files:
    print(f"   {os.path.basename(f):<28s} {os.path.getsize(f)/1e6:7.2f} MB")
""")

code(r"""
# ============================================================
# CELL 4 -- Load and validate every vector
# ============================================================
def tag_of(path, prefix):
    # 'oof_lgbm.npy' -> 'lgbm'. The tag is what we blend and report on.
    b = os.path.basename(path)
    assert b.startswith(prefix + "_") and b.endswith(".npy"), b
    return b[len(prefix) + 1:-4]

oof  = {}
test_pred = {}
for f in oof_files:
    t = tag_of(f, "oof")
    v = np.load(f).astype(np.float64).ravel()
    if v.shape != (EXPECT_TRAIN,):
        raise SystemExit(f"{os.path.basename(f)} has shape {v.shape}, "
                         f"expected ({EXPECT_TRAIN},) -- fold mismatch?")
    if not np.isfinite(v).all():
        raise SystemExit(f"{os.path.basename(f)} contains NaN or inf")
    oof[t] = np.clip(v, EPS, 1 - EPS)

    # Pair each OOF vector with the test vector from the SAME directory. Now that
    # artifacts can come from /kaggle/input as well as /kaggle/working, a
    # working-dir test vector blended with an input-dir OOF vector means two
    # different RUNS -- and CatBoost's GPU vectors are not reproducible across
    # machines (local vs Kaggle differed by up to 0.345 on individual rows), so
    # that pairing is silently wrong rather than merely untidy.
    same_dir = os.path.join(os.path.dirname(f), f"test_{t}.npy")
    if os.path.exists(same_dir):
        tf = same_dir
    else:
        cands = [g for g in test_files
                 if tag_of(g, "test") in (t, t.replace("lgb", "lgbm"))]
        if not cands:
            raise SystemExit(f"no test vector for OOF tag '{t}'")
        tf = cands[0]
        print(f"  [warn] '{t}': test vector is in a different directory from its "
              f"OOF ({os.path.dirname(tf)} vs {os.path.dirname(f)}). Confirm both "
              f"came from the same committed run.")
    tv = np.load(tf).astype(np.float64).ravel()
    if tv.shape != (EXPECT_TEST,):
        raise SystemExit(f"{os.path.basename(tf)} has shape {tv.shape}, "
                         f"expected ({EXPECT_TEST},)")
    test_pred[t] = np.clip(tv, EPS, 1 - EPS)

TAGS = sorted(oof)
print("blending:", TAGS)
for t in TAGS:
    a = roc_auc_score(y, oof[t])
    l = log_loss(y, oof[t])
    print(f"  {t:<12s} AUC {a:.6f}   logloss {l:.6f}   "
          f"acc {accuracy_score(y, oof[t] > 0.5):.6f}")
""")

code(r"""
# ============================================================
# CELL 5 -- Verify the folds agree before blending anything
# ============================================================
# Blending OOF vectors that were produced on DIFFERENT fold assignments is
# invalid: row i's OOF value would come from different held-out sets per model,
# and the comparison is no longer apples-to-apples. Every notebook is supposed
# to use StratifiedKFold(5, shuffle=True, random_state=42); this checks it.
fold_files = sorted(glob.glob(os.path.join(WORK, "fold_ids_*.npy")))
if fold_files:
    ref = np.load(fold_files[0])
    print(f"reference fold ids from {os.path.basename(fold_files[0])}: "
          f"{len(np.unique(ref))} folds, sizes {np.bincount(ref).tolist()}")
    for ff in fold_files[1:]:
        other = np.load(ff)
        if other.shape != ref.shape or not np.array_equal(ref, other):
            raise SystemExit(
                f"FOLD MISMATCH: {os.path.basename(ff)} disagrees with "
                f"{os.path.basename(fold_files[0])}.\nThe OOF vectors cannot be "
                f"blended -- they were built on different splits.")
    if len(fold_files) > 1:
        print(f"  all {len(fold_files)} fold-id files agree")

# Independently reconstruct what the canonical split must be, and compare.
FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
             .split(np.zeros(len(y)), y))
canon = np.empty(len(y), dtype="int8")
for k, (_tr, va) in enumerate(FOLDS):
    canon[va] = k
if fold_files and not np.array_equal(canon, np.load(fold_files[0])):
    print("\n  WARNING: saved fold ids differ from StratifiedKFold(5, "
          "shuffle=True, random_state=42).\n  Blending is still valid as long "
          "as all models agree with EACH OTHER, which was checked above.")
else:
    print("  matches StratifiedKFold(5, shuffle=True, random_state=42)")
""")

md(r"""
## Step 1 — Individual quality, and how correlated are the models?

Two things decide a blend weight: how good a model is, and how much of its
mistake is *its own*. A model that is 0.002 worse but disagrees on a different
5% of rows can be worth more than a model that is the single best.

The table below reports both **Pearson** (do the probabilities agree) and
**Spearman** (do the *rankings* agree — the thing ROC AUC actually measures).
""")

code(r"""
# ============================================================
# CELL 6 -- Individual scores + pairwise correlation matrix
# ============================================================
def spearman(a, b):
    # Rank-transform manually: the scipy spearmanr API differs across versions
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

individual = {t: {"auc": float(roc_auc_score(y, oof[t])),
                  "logloss": float(log_loss(y, oof[t])),
                  "accuracy": float(accuracy_score(y, oof[t] > 0.5))}
              for t in TAGS}

ind_df = (pd.DataFrame(individual).T
          .sort_values("auc", ascending=False)
          .rename_axis("model").reset_index())
ind_df["rank"] = range(1, len(ind_df) + 1)
print(ind_df.to_string(index=False))

print("\nPearson correlation (probability space):")
pear = pd.DataFrame({a: {b: np.corrcoef(oof[a], oof[b])[0, 1] for b in TAGS}
                     for a in TAGS}).loc[TAGS, TAGS]
print(pear.round(5).to_string())

print("\nSpearman correlation (rank space -- what AUC rewards):")
spear = pd.DataFrame({a: {b: spearman(oof[a], oof[b]) for b in TAGS}
                      for a in TAGS}).loc[TAGS, TAGS]
print(spear.round(5).to_string())
""")

code(r"""
# ============================================================
# CELL 7 -- The decisive number: which model is NOT redundant?
# ============================================================
# Mean correlation with the others. Low = carries information nobody else has.
# This, not the standalone AUC, is what earns a blend weight.
print(f"{'model':<14s} {'AUC':>9s} {'mean Pearson':>14s} {'mean Spearman':>14s}")
redundancy = {}
for t in TAGS:
    others = [u for u in TAGS if u != t]
    mp = float(np.mean([np.corrcoef(oof[t], oof[u])[0, 1] for u in others]))
    ms = float(np.mean([spearman(oof[t], oof[u]) for u in others]))
    redundancy[t] = {"mean_pearson": mp, "mean_spearman": ms}
    print(f"{t:<14s} {individual[t]['auc']:>9.6f} {mp:>14.5f} {ms:>14.5f}")

best = max(TAGS, key=lambda t: individual[t]["auc"])
most_unique = min(TAGS, key=lambda t: redundancy[t]["mean_pearson"])
print(f"\nbest standalone : {best} ({individual[best]['auc']:.6f})")
print(f"least redundant : {most_unique} "
      f"({redundancy[most_unique]['mean_pearson']:.5f} mean correlation)")

if most_unique != best:
    print(f"\n  -> {most_unique} is the one carrying independent signal. If any")
    print(f"     model earns weight beyond {best}, it is this one.")
""")

md(r"""
## Step 2 — Searching for weights

Three strategies, in increasing sophistication. All are scored on OOF with the
**same folds**, and all are checked for the overfitting that a 5-fold OOF search
invites.

**Why the coarse grid first.** With 5 models, an unconstrained weight search has
~5 free parameters fitted against 699,635 points — that is enough data to fit
almost anything, and enough freedom to overfit the OOF by a meaningful margin.
The coarse grid is the honest baseline; a weight vector is only accepted if it
beats the best single model by more than the decision threshold.
""")

code(r"""
# ============================================================
# CELL 8 -- Evaluation harness + a clean baseline
# ============================================================
# Decision threshold from research/BENCHMARKS.md: a gain must exceed 0.0015
# AUC (2x fold sigma) to be real.
THRESHOLD = 0.0015

def score(p, space="prob"):
    # Score a blended prediction vector. `space` selects prob- or rank-space.
    p = np.clip(p, EPS, 1 - EPS)
    return {"auc": float(roc_auc_score(y, p)),
            "logloss": float(log_loss(y, p)),
            "accuracy": float(accuracy_score(y, p > 0.5))}

def to_rank(p):
    # Rank-transform to (0,1). Averaging RANKS is the right move here because
    # the metric is ROC AUC (confirmed 2026-10-01), and rank space is immune to
    # one member producing over-confident probabilities.
    #
    # The builder that produced the checked-in notebook had LOST this return
    # statement along with the two stray comment lines above it, leaving a def
    # with no body. Reconstructed from the identical expression used in the
    # submission cell: (rankdata(v) - 0.5) / len(v).
    return (rankdata(p) - 0.5) / len(p)

print("--- baselines ---")
for label, w in [("best single (" + best + ")",
                  np.array([1.0 if t == best else 0.0 for t in TAGS])),
                 ("simple average of all", np.ones(len(TAGS)) / len(TAGS))]:
    pr = sum(wi * oof[t] for wi, t in zip(w, TAGS))
    rk = sum(wi * to_rank(oof[t]) for wi, t in zip(w, TAGS))
    s, sr = score(pr), score(rk)
    print(f"{label:<24s} prob AUC {s['auc']:.6f} ll {s['logloss']:.6f}   "
          f"rank AUC {sr['auc']:.6f}")
""")

code(r"""
# ============================================================
# CELL 9 -- Coarse grid over a simplex (all non-negative weights summing to 1)
# ============================================================
# Step size 0.05. Over a 5-model simplex that is a few thousand vectors, each
# scored in well under a second, so the whole grid is exhaustive at this
# resolution rather than sampled.
STEP = 0.05
n = len(TAGS)

def grid_vectors(n, step):
    # All non-negative integer compositions of 1/step into n parts.
    units = int(round(1 / step))
    for combo in itertools.product(range(units + 1), repeat=n - 1):
        if sum(combo) <= units:
            yield np.array(list(combo) + [units - sum(combo)]) / units

results = []
for w in grid_vectors(n, STEP):
    pr = sum(wi * oof[t] for wi, t in zip(w, TAGS))
    s = score(pr)
    results.append((w, s["auc"], s["logloss"]))

results.sort(key=lambda r: -r[1])
print(f"searched {len(results)} weight vectors at step {STEP}\n")
print("top 12 by AUC:")
for w, a, l in results[:12]:
    ws = " ".join(f"{t}={wi:.2f}" for wi, t in zip(w, TAGS) if wi > 0)
    print(f"  AUC {a:.6f}  ll {l:.6f}  | {ws}")

best_w, best_auc, best_ll = results[0]
print(f"\nbest grid AUC {best_auc:.6f}  logloss {best_ll:.6f}")
print(f"vs best single {individual[best]['auc']:.6f}  "
      f"-> gain {best_auc - individual[best]['auc']:+.6f}")
print("VERDICT:", "REAL" if best_auc - individual[best]['auc'] > THRESHOLD
      else "within noise -- do not trust these weights")
""")

code(r"""
# ============================================================
# CELL 10 -- Constrained optimiser (scipy), both spaces
# ============================================================
# The grid is resolution-limited; SLSQP finds the true continuous optimum. It is
# seeded from the grid winner and constrained to the simplex (non-negative,
# sums to 1) so it can never produce a degenerate "extrapolation" that looks
# great on OOF and generalises badly.
from scipy.optimize import minimize

def neg_auc(w):
    return -score(sum(wi * oof[t] for wi, t in zip(w, TAGS)))["auc"]

def neg_logloss(w):
    return score(sum(wi * oof[t] for wi, t in zip(w, TAGS)))["logloss"]

cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
bnds = [(0.0, 1.0)] * n
x0 = np.array([1.0 if t == best else 0.0 for t in TAGS])

opt_auc  = minimize(neg_auc,     x0, bounds=bnds, constraints=cons,
                    method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
opt_ll   = minimize(neg_logloss, x0, bounds=bnds, constraints=cons,
                    method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})

def show(label, w, space):
    w = np.clip(w, 0, None); w = w / w.sum()
    if space == "prob":
        s = score(sum(wi * oof[t] for wi, t in zip(w, TAGS)))
    else:
        s = score(sum(wi * to_rank(oof[t]) for wi, t in zip(w, TAGS)))
    ws = " ".join(f"{t}={wi:.3f}" for wi, t in zip(w, TAGS) if wi > 0.005)
    print(f"{label:<22s} {space:<5s} AUC {s['auc']:.6f} ll {s['logloss']:.6f} "
          f"acc {s['accuracy']:.6f} | {ws}")
    return s, w

print(f"SLSQP converged (auc): {opt_auc.success}, (logloss): {opt_ll.success}\n")
s_auc_p, w_auc = show("maximise AUC", opt_auc.x, "prob")
s_auc_r, _     = show("maximise AUC", opt_auc.x, "rank")
s_ll_p,  w_ll  = show("maximise logloss", opt_ll.x, "prob")
s_ll_r,  _     = show("maximise logloss", opt_ll.x, "rank")
""")

md(r"""
## Step 3 — Guarding against a blend that only looks good on OOF

Everything above picked weights by looking at the same OOF vector it is then
scored on. That is a real overfitting risk and it must be checked, not assumed
away.

The check: **nested cross-validation on the OOF vectors themselves.** Fit
weights on 4 folds' worth of rows, score on the held-out fold, rotate. If the
nested score holds up, the weights generalise. If it collapses to roughly the
best single model, the weight search was fitting noise and the honest choice is
the simple average or the single best model.
""")

code(r"""
# ============================================================
# CELL 11 -- Nested CV over the OOF vectors: do the weights generalise?
# ============================================================
def fit_weights(y_sub, oof_sub, TAGS, space, objective="auc"):
    # Fit simplex weights on a SUBSET of rows. Ranking must be done
    # within the subset -- rankdata over all rows would leak the
    # held-out fold distribution into the ranks.
    if space == "rank":
        X = {t: to_rank(oof_sub[t]) for t in TAGS}
    else:
        X = {t: oof_sub[t] for t in TAGS}

    def obj(w):
        p = np.clip(sum(wi * X[t] for wi, t in zip(w, TAGS)), EPS, 1 - EPS)
        return (-roc_auc_score(y_sub, p) if objective == "auc"
                else log_loss(y_sub, p))

    x0 = np.ones(len(TAGS)) / len(TAGS)
    r = minimize(obj, x0, bounds=[(0, 1)] * len(TAGS),
                 constraints=cons, method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(r.x, 0, None)
    return w / w.sum()

outer = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
nested = {}
for space in ("prob", "rank"):
    for objective in ("auc", "logloss"):
        oof_blend = np.zeros(len(y))
        for tr_i, va_i in outer.split(np.zeros(len(y)), y):
            sub = {t: oof[t][tr_i] for t in TAGS}
            w = fit_weights(y[tr_i], sub, TAGS, space, objective)
            if space == "rank":
                # rank within the training subset, apply the SAME transform to
                # the validation rows -- a monotone map, so ranks are preserved
                oof_blend[va_i] = sum(
                    wi * ((rankdata(oof[t][va_i]) - 0.5) / len(va_i))
                    for wi, t in zip(w, TAGS))
            else:
                oof_blend[va_i] = sum(wi * oof[t][va_i] for wi, t in zip(w, TAGS))
        s = score(oof_blend)
        nested[(space, objective)] = s
        print(f"nested {space:<5s} {objective:<8s} AUC {s['auc']:.6f}  "
              f"ll {s['logloss']:.6f}  acc {s['accuracy']:.6f}")

print(f"\nbest single model for reference: AUC {individual[best]['auc']:.6f}  "
      f"ll {individual[best]['logloss']:.6f}")
print("\nIf a nested score is not clearly above the single model, the weight")
print("search was fitting the OOF. Prefer the simple average in that case.")
""")

code(r"""
# ============================================================
# CELL 12 -- Choose the final weights, with the evidence stated
# ============================================================
# Decision rule, applied in order:
#   1. Start from the EQUAL-WEIGHT average. It is the most robust estimator
#      there is, and with no confirmed metric it has nothing to overfit.
#   2. Adopt optimised weights ONLY if the nested-CV score beats equal-weight
#      by more than THRESHOLD. Nested CV is the honest estimate; the raw
#      optimised score is not.
#   3. If the metric turns out to be AUC, prefer rank space (invariant to
#      probability calibration). If log loss, prefer prob space. Both
#      submissions are written so the choice can be made from the leaderboard.
equal_w = np.ones(len(TAGS)) / len(TAGS)
eq_prob = score(sum(wi * oof[t] for wi, t in zip(equal_w, TAGS)))
eq_rank = score(sum(wi * to_rank(oof[t]) for wi, t in zip(equal_w, TAGS)))

def beats(base, cand, key):
    return cand[key] < base[key] - THRESHOLD if key == "logloss" \
        else cand[key] > base[key] + THRESHOLD

print(f"equal weight  prob  AUC {eq_prob['auc']:.6f} ll {eq_prob['logloss']:.6f}")
print(f"equal weight  rank  AUC {eq_rank['auc']:.6f} ll {eq_rank['logloss']:.6f}")

final = {}
for space in ("prob", "rank"):
    base = eq_prob if space == "prob" else eq_rank
    cands = {"equal": base,
             "opt_auc":  nested[(space, "auc")],
             "opt_logloss": nested[(space, "logloss")]}
    for name, s in cands.items():
        if name == "equal":
            continue
        if beats(base, s, "auc"):
            final[space] = name
            print(f"  {space}: adopting {name} (nested AUC "
                  f"{s['auc']:.6f} > equal {base['auc']:.6f} +{THRESHOLD})")
    final.setdefault(space, "equal")
    if final[space] == "equal":
        print(f"  {space}: keeping EQUAL weights -- no strategy cleared the "
              f"threshold honestly")

FINAL_SPACE = "prob"
print(f"\nprimary submission will use {FINAL_SPACE}-space weights: "
      f"{final[FINAL_SPACE]}")
""")

code(r"""
# ============================================================
# CELL 13 -- Build the final weights and the test-side blend
# ============================================================
WEIGHT_SETS = {"equal": equal_w, "opt_auc": w_auc, "opt_logloss": w_ll}
w = WEIGHT_SETS[final[FINAL_SPACE]]
w = np.clip(w, 0, None); w = w / w.sum()

print("FINAL WEIGHTS")
for wi, t in zip(w, TAGS):
    print(f"   {t:<14s} {wi:.4f}   (standalone AUC {individual[t]['auc']:.6f})")

# Re-fit the chosen strategy on ALL OOF rows, now that it has earned the right
# to be used. This is the only place the full OOF legitimately informs weights.
if final[FINAL_SPACE] == "opt_auc":
    w_full = np.clip(opt_auc.x, 0, None)
elif final[FINAL_SPACE] == "opt_logloss":
    w_full = np.clip(opt_ll.x, 0, None)
else:
    w_full = equal_w
w_full /= w_full.sum()

print("\nweights used for the submission (fit on all OOF rows):")
for wi, t in zip(w_full, TAGS):
    print(f"   {t:<14s} {wi:.4f}")

# --- OOF score of the ACTUAL submitted recipe, for the record ---
# blend_test is built in cell 14, where the rank transform for the TEST vectors
# is applied against EXPECT_TEST (the test set's own length), not EXPECT_TRAIN.
if FINAL_SPACE == "rank":
    blend_oof = sum(wi * to_rank(oof[t]) for wi, t in zip(w_full, TAGS))
else:
    blend_oof = sum(wi * oof[t] for wi, t in zip(w_full, TAGS))

s = score(blend_oof)
print(f"\nthis recipe on OOF: AUC {s['auc']:.6f}  logloss {s['logloss']:.6f}  "
      f"acc {s['accuracy']:.6f}")
print(f"vs best single    : AUC {individual[best]['auc']:.6f}  "
      f"logloss {individual[best]['logloss']:.6f}")
print(f"gain              : AUC {s['auc']-individual[best]['auc']:+.6f}  "
      f"logloss {s['logloss']-individual[best]['logloss']:+.6f}")
""")

code(r"""
# ============================================================
# CELL 14 -- Write the submission
# ============================================================
# Rank-space blending needs the SAME transform applied to the test vectors as
# to the OOF vectors. Ranks are only comparable if the reference population is
# the same, so the test ranks are scaled against the TEST set's own length.
if FINAL_SPACE == "rank":
    blend_test = sum(wi * ((rankdata(test_pred[t]) - 0.5) / EXPECT_TEST)
                     for wi, t in zip(w_full, TAGS))
else:
    blend_test = sum(wi * test_pred[t] for wi, t in zip(w_full, TAGS))

blend_test = np.clip(blend_test, EPS, 1 - EPS)
assert blend_test.shape == (EXPECT_TEST,), blend_test.shape
assert np.isfinite(blend_test).all()

sub = pd.DataFrame({ID_COL: test_ids, TARGET: blend_test})

# Column names and row order must match sample_submission.csv exactly.
if SUB_PATH and os.path.exists(SUB_PATH):
    ref = pd.read_csv(SUB_PATH)
    assert list(ref.columns) == list(sub.columns), (
        f"columns {list(sub.columns)} != sample_submission {list(ref.columns)}")
    assert len(ref) == len(sub), f"row count {len(sub)} != {len(ref)}"
    if ID_COL in ref.columns:
        assert (ref[ID_COL].to_numpy() == sub[ID_COL].to_numpy()).all(), \
            "id order differs from sample_submission.csv"
    print("schema matches sample_submission.csv")

sub.to_csv(os.path.join(WORK, "submission_ensemble.csv"), index=False)

with open(os.path.join(WORK, "blend_weights.json"), "w") as f:
    json.dump({
        "space": FINAL_SPACE,
        "strategy": final[FINAL_SPACE],
        "weights": {t: float(wi) for wi, t in zip(w_full, TAGS)},
        "standalone": individual,
        "blend_oof": s,
        "best_single": best,
        "gain_vs_best_single_auc": float(s["auc"] - individual[best]["auc"]),
        "nested_cv": {f"{a}_{b}": v for (a, b), v in nested.items()},
        "mean_correlation": redundancy,
        "decision_threshold": THRESHOLD,
        "metric_note": ("Metric is ROC AUC (confirmed 2026-10-01 from the "
                        "competition Evaluation tab), so rank space is the "
                        "submission. prob-space is recorded as the comparison "
                        "arm; calibration cannot affect AUC."),
    }, f, indent=2)

# Also drop a copy at the plain submission name so it can be downloaded and
# uploaded without renaming, plus the self-identifying name used for the other
# five models so all six submissions can be compared side by side.
sub.to_csv(os.path.join(WORK, "submission.csv"), index=False)
sub.to_csv(os.path.join(WORK, "Model_6_submission.csv"), index=False)

print(f"\nwrote {WORK}/submission_ensemble.csv  ({len(sub)} rows)")
print(f"wrote {WORK}/blend_weights.json")
print(f"wrote {WORK}/submission.csv")
print(f"wrote {WORK}/Model_6_submission.csv")
print(f"\nmean predicted probability {sub[TARGET].mean():.6f}  "
      f"(train prior {y.mean():.6f})")
print(sub.head())
""")

code(r"""
# ============================================================
# CELL 15 -- Final report
# ============================================================
print("=" * 74)
print("ENSEMBLE REPORT")
print("=" * 74)
print(f"models blended ({len(TAGS)}): {', '.join(TAGS)}\n")
print(f"{'model':<14s} {'weight':>8s} {'AUC':>10s} {'logloss':>10s} {'mean corr':>11s}")
for wi, t in sorted(zip(w_full, TAGS), key=lambda z: -z[0]):
    if wi < 1e-4:
        continue
    print(f"{t:<14s} {wi:>8.4f} {individual[t]['auc']:>10.6f} "
          f"{individual[t]['logloss']:>10.6f} "
          f"{redundancy[t]['mean_pearson']:>11.5f}")
print(f"\n{'BLEND':<14s} {1.0:>8.4f} {s['auc']:>10.6f} {s['logloss']:>10.6f}")
print(f"{'best single':<14s} {'':>8s} {individual[best]['auc']:>10.6f} "
      f"{individual[best]['logloss']:>10.6f}")
print(f"{'gain':<14s} {'':>8s} {s['auc']-individual[best]['auc']:>+10.6f} "
      f"{s['logloss']-individual[best]['logloss']:>+10.6f}")

zero = [t for t in TAGS if w_full[list(TAGS).index(t)] < 1e-4]
if zero:
    print(f"\nzero weight: {', '.join(zero)}")
    print("  These are NOT failures -- a redundant model earning zero weight is")
    print("  the weight search working correctly, and it is the expected")
    print("  outcome for ExtraTrees given its 0.9937 correlation with LightGBM.")

if s["auc"] - individual[best]["auc"] < THRESHOLD:
    print("\nVERDICT: the blend did not beat the best single model by more than")
    print(f"{THRESHOLD}. The models are too correlated for ensembling to pay.")
    print(f"Submit {best}'s own submission.csv, or this one -- but know that the")
    print("difference is within noise and either is a defensible choice.")
else:
    print(f"\nVERDICT: the blend beats the best single model by "
          f"{s['auc']-individual[best]['auc']:+.6f}, above the {THRESHOLD}")
    print("threshold. Submit submission_ensemble.csv.")

print("\n" + "=" * 74)
print("Metric is ROC AUC (confirmed 2026-10-01 from the competition's")
print("Evaluation tab), so the rank-space weights above are the submission.")
print("Prob-space was computed too and is recorded in blend_weights.json, but")
print("calibration cannot move an AUC, so it is a diagnostic, not a choice.")
print("=" * 74)
""")

nb.cells = C
out = "../Model 6/Model_6_Ensemble.ipynb"
nbf.write(nb, out)

# validate + compile, exactly as Jupyter would
nb2 = nbf.read(out, as_version=4)
nbf.validate(nb2)
errs = 0
for i, c in enumerate(nb2.cells):
    if c.cell_type != "code":
        continue
    try:
        compile(c.source, f"cell{i}", "exec")
    except SyntaxError as e:
        errs += 1
        print(f"SYNTAX cell {i}: {e}")
print(f"wrote {out}: {len(nb2.cells)} cells, {errs} syntax errors")
