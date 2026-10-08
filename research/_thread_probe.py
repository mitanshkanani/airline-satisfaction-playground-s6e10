"""Measure LightGBM thread scaling at Model 1's FINAL config, on real data.

Kaggle's free CPU runner exposes ~2 cores; the local box shows 12 and Model 1 pins
n_jobs=4. This probe times the same fit at both settings so the Kaggle runtime
estimate is a measurement rather than a guess.
"""
import os, time, json
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

import importlib.util
spec = importlib.util.spec_from_file_location(
    "sf", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared_features.py"))
sf = importlib.util.module_from_spec(spec); spec.loader.exec_module(sf)

SEED, N_SPLITS = 42, 5
DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
train = pd.read_csv(os.path.join(DATA, "train.csv"))
test = pd.read_csv(os.path.join(DATA, "test.csv"))
y = sf.normalise_target(train[sf.TARGET])
X = sf.add_features(train.drop(columns=[sf.TARGET, sf.ID_COL]), zero_mode="nan")
for c in sf.CATS:
    X[c] = X[c].astype(pd.CategoricalDtype(categories=sorted(X[c].unique())))

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
itr, iva = next(iter(skf.split(X, y)))
Xtr, ytr, Xva, yva = X.iloc[itr], y.iloc[itr], X.iloc[iva], y.iloc[iva]

# Model 1's stage-3 winner, but a fixed 300-iteration ceiling so every thread setting
# does identical work. Fixed iterations is the point: early stopping would let the
# faster config also stop later and confound the comparison.
ITERS, LR = 300, 0.02
base = dict(objective="binary", metric="binary_logloss", num_leaves=127,
            min_child_samples=50, learning_rate=LR, n_estimators=ITERS,
            reg_alpha=0.1, reg_lambda=1.0, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.9, verbose=-1, random_state=SEED,
            # no early stopping here: every setting must build the same 300 trees
            )

rows = []
for nj in (1, 2, 4, 8):
    m = lgb.LGBMClassifier(n_jobs=nj, **base)
    t0 = time.time()
    m.fit(Xtr, ytr)
    dt = time.time() - t0
    rows.append(dict(n_jobs=nj, secs=round(dt, 1), ms_per_iter=round(1000 * dt / ITERS, 1)))
    print(f"n_jobs={nj:<3} 300 iters -> {dt:6.1f}s  ({1000*dt/ITERS:5.1f} ms/iter)", flush=True)

print("\nmodel 1 stage-3 measured at n_jobs=4: 918s for 5 folds (mean 873 iters/fold)")
for r in rows:
    est = r["ms_per_iter"] * 873 * 5 / 1000
    print(f"  n_jobs={r['n_jobs']:<3} -> projected 5-fold stage-3 = {est:6.0f}s "
          f"({est/60:4.1f} min)")
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "_thread_scaling.json"), "w"), indent=2)
