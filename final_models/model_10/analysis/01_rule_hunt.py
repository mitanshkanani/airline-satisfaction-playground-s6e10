"""Model 10 analysis 1: Deotte-style histogram / hard-rule hunt.
A. Calibration at the extremes: does the 8B stack ever reach a region with ZERO label noise?
B. id-order leak: are labels / stack residuals autocorrelated along id?
C. Value artifacts: values outside the original's support, fractional delays, NaN patterns.
D. Single-column histograms: per value, target rate vs stack mean (pure values?).
Light pandas only."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
te = pd.read_csv(ROOT + "data/test.csv")
og = pd.concat([pd.read_csv(ROOT + "data/original/train.csv"), pd.read_csv(ROOT + "data/original/test.csv")])
og["satisfaction"] = og["satisfaction"].eq("satisfied")
y = tr["satisfaction"].astype(int).values
o = ROOT + "final_models/model_8/stage_b/outputs/"
z = 0.8 * np.load(o + "oof_stack8b_lr.npy") + 0.2 * np.load(o + "oof_stack8b_xgb_meta_ctx.npy")
p = 1 / (1 + np.exp(-z))
print(f"rows train {len(tr)} test {len(te)} original {len(og)}; stack AUC {roc_auc_score(y, z):.6f}")

# A. calibration at the extremes
print("\n== A. calibration at the extremes (stack prob quantiles) ==")
qs = [0, .001, .005, .01, .02, .05, .1, .3, .5, .7, .9, .95, .98, .99, .995, .999, 1]
cut = np.quantile(p, qs)
b = np.clip(np.searchsorted(cut, p, side="right") - 1, 0, len(qs) - 2)
for i in range(len(qs) - 1):
    m = b == i
    print(f"  q{qs[i]:.3f}-{qs[i+1]:.3f}: n={m.sum():7d}  p in [{p[m].min():.5f},{p[m].max():.5f}]  mean p {p[m].mean():.5f}  actual {y[m].mean():.5f}")

# B. id order
print("\n== B. id-order checks ==")
print("  train ids sorted:", bool((np.diff(tr["id"].values) > 0).all()), " test ids sorted:", bool((np.diff(te["id"].values) > 0).all()))
r = y - p
for lag in [1, 2, 3, 10]:
    print(f"  lag {lag:2d}: corr(y) {np.corrcoef(y[:-lag], y[lag:])[0,1]:+.5f}   corr(residual) {np.corrcoef(r[:-lag], r[lag:])[0,1]:+.5f}")
for c in ["Flight Distance", "Age", "Class", "Type of Travel", "Online boarding"]:
    same = (tr[c].values[:-1] == tr[c].values[1:]).mean()
    v = tr[c].value_counts(normalize=True)
    print(f"  P(adjacent rows share {c}) = {same:.5f}  vs chance {float((v**2).sum()):.5f}")

# C. artifacts
print("\n== C. value artifacts ==")
num = ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
for c in num:
    ogv = set(og[c].dropna().unique())
    out_tr = ~tr[c].isin(ogv) & tr[c].notna()
    out_te = ~te[c].isin(ogv) & te[c].notna()
    frac = (tr[c].dropna() % 1 != 0).mean()
    print(f"  {c}: original range [{og[c].min()}, {og[c].max()}], train [{tr[c].min()}, {tr[c].max()}]; "
          f"train values not in original {out_tr.sum()} (rate {y[out_tr].mean() if out_tr.any() else float('nan'):.3f}, "
          f"stack {p[out_tr].mean() if out_tr.any() else float('nan'):.3f}), test {out_te.sum()}; fractional {frac:.5f}")
na = tr["Arrival Delay in Minutes"].isna().values
print(f"  arrival NaN: train {na.sum()} rate {y[na].mean():.4f} stack {p[na].mean():.4f}; test {te['Arrival Delay in Minutes'].isna().sum()}")
R = [c for c in tr.columns if tr[c].dtype != object and c not in num + ["id", "satisfaction"]]
for c in R:
    vt, vo = sorted(tr[c].unique()), sorted(og[c].unique())
    if vt != vo:
        print(f"  {c}: train values {vt} vs original {vo}")

# D. single-column histograms: values with near-pure target and the stack's mean there
print("\n== D. near-pure values (n>=30, rate<=0.01 or >=0.99) ==")
rows = []
cols = [c for c in tr.columns if c not in ("id", "satisfaction")]
for c in cols:
    g = pd.DataFrame({"v": tr[c].values, "y": y, "p": p}).groupby("v", dropna=False).agg(n=("y", "size"), rate=("y", "mean"), pm=("p", "mean"))
    g = g[g.n >= 30]
    for v, rw in g.iterrows():
        rows.append((c, v, int(rw.n), rw.rate, rw.pm))
D = pd.DataFrame(rows, columns=["col", "value", "n", "rate", "stack_mean"])
D["gap"] = D.rate - D.stack_mean
D.to_csv(ROOT + "final_models/model_10/analysis/01_value_table.csv", index=False)
pure = D[(D.rate <= 0.01) | (D.rate >= 0.99)].sort_values("n", ascending=False)
print(pure.head(30).to_string(index=False) if len(pure) else "  none")
print("\n  largest |rate - stack mean| (n>=200):")
print(D[D.n >= 200].reindex(D[D.n >= 200].gap.abs().sort_values(ascending=False).index).head(15).to_string(index=False))
