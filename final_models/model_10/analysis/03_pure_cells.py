"""Model 10 analysis 3: Deotte-style hard rules, tested fold-nested.
For every single column and every PAIR of columns (raw values; Age and delays also binned), find cells that are
100% one class in the 4 training folds (n >= K). In the held-out fold push those rows to the extreme
(z +/- 30 keeps their internal order). If the generator has deterministic regions the stack under-ranks,
OOF AUC goes up. Also a softer version: per-cell logit shift towards the training-fold rate (shrunk)."""
import itertools, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
y = tr["satisfaction"].astype(int).values
folds = np.load(ROOT + "final_models/model_1/outputs/fold_ids_m1.npy")
o = ROOT + "final_models/model_8/stage_b/outputs/"
z = 0.8 * np.load(o + "oof_stack8b_lr.npy") + 0.2 * np.load(o + "oof_stack8b_xgb_meta_ctx.npy")
base = roc_auc_score(y, z)
cols = [c for c in tr.columns if c not in ("id", "satisfaction")]
F = {c: pd.factorize(tr[c].fillna(-1))[0] for c in cols}
F["age5"] = (tr["Age"] // 5).values
F["dep_bin"] = np.digitize(tr["Departure Delay in Minutes"], [1, 5, 15, 30, 60, 120, 240])
F["arr_bin"] = np.digitize(tr["Arrival Delay in Minutes"].fillna(-1), [0, 1, 5, 15, 30, 60, 120, 240])
F["fd_bin"] = np.digitize(tr["Flight Distance"], [250, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000])
F["rsum"] = tr[cols[2:15]].sum(1).values
names = list(F)

def combine(a, b):
    return np.unique(a.astype(np.int64) * (b.max() + 1) + b, return_inverse=True)[1]

def push(g, K):
    z2 = z.copy(); npos = nneg = 0
    for f in range(5):
        t, v = folds != f, folds == f
        n = np.bincount(g[t], minlength=g.max() + 1)
        s = np.bincount(g[t], weights=y[t], minlength=g.max() + 1)
        pos = (n >= K) & (s == n); neg = (n >= K) & (s == 0)
        mp, mn = v & pos[g], v & neg[g]
        z2[mp] += 30; z2[mn] -= 30; npos += mp.sum(); nneg += mn.sum()
    return roc_auc_score(y, z2) - base, npos, nneg

rows = []
for K in [30, 100]:
    for a in names:
        d, np_, nn_ = push(F[a], K)
        rows.append((K, a, "", d, np_, nn_))
    for a, b in itertools.combinations(names, 2):
        d, np_, nn_ = push(combine(F[a], F[b]), K)
        rows.append((K, a, b, d, np_, nn_))
    print(f"K={K} done", flush=True)
D = pd.DataFrame(rows, columns=["K", "col_a", "col_b", "dAUC", "pushed_pos", "pushed_neg"])
D.to_csv(ROOT + "final_models/model_10/analysis/03_pure_cells.csv", index=False)
print(f"base {base:.6f}")
for K in [30, 100]:
    d = D[D.K == K].sort_values("dAUC", ascending=False)
    print(f"\nK={K}: best 12 (dAUC x1e5)")
    for _, rw in d.head(12).iterrows():
        print(f"  {rw.col_a:28s} x {rw.col_b:28s} {rw.dAUC*1e5:+.2f}  pushed +{rw.pushed_pos} / -{rw.pushed_neg}")
    print(f"  share of groupings with dAUC > 0: {(d.dAUC > 0).mean():.3f}; median {d.dAUC.median()*1e5:+.3f}e-5")
