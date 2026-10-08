"""Model 9 analysis 3: are the stack's errors in its confident regions random label flips?
Inside each confident block, compare the stack's own within-block AUC with every raw
feature's univariate within-block AUC (rank-based, direction-free)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
y = tr["satisfaction"].astype(int).values
z = 0.8 * np.load(ROOT + "final_models/model_8/stage_b/outputs/oof_stack8b_lr.npy") + \
    0.2 * np.load(ROOT + "final_models/model_8/stage_b/outputs/oof_stack8b_xgb_meta_ctx.npy")
p = 1 / (1 + np.exp(-z))
X = tr.drop(columns=["id", "satisfaction"]).copy()
for c in X.select_dtypes("object"):
    X[c] = X[c].astype("category").cat.codes
X = X.fillna(-1)

blocks = {"low  p<0.10": p < 0.10, "mid  0.1-0.9": (p >= 0.1) & (p <= 0.9), "high p>0.90": p > 0.90}
for name, m in blocks.items():
    ym = y[m]
    a_stack = roc_auc_score(ym, z[m])
    feat = {c: abs(roc_auc_score(ym, X[c].values[m]) - 0.5) + 0.5 for c in X}
    top = sorted(feat.items(), key=lambda t: -t[1])[:5]
    # share of total AUC "pairs" this block holds: errors here cost the global AUC
    print(f"{name}: n={m.sum():6d} pos-rate={ym.mean():.4f} stack-AUC-inside={a_stack:.4f} | best raw feats:",
          ", ".join(f"{c[:18]}={v:.3f}" for c, v in top))

# How much global AUC would perfect ranking INSIDE the confident blocks buy? (upper bound)
zz = z.copy()
for m in [p < 0.10, p > 0.90]:
    zz[m] = z[m] + 1e-3 * y[m]  # oracle tie-break within the block only
print(f"global AUC now {roc_auc_score(y, z):.6f}; oracle inside confident blocks {roc_auc_score(y, zz):.6f}")
# A realistic target: +0.00003 global needs what within-block AUC lift?
for lift in [0.005, 0.01, 0.02]:
    zz = z.copy()
    rng = np.random.default_rng(0)
    for m in [p < 0.10, p > 0.90]:
        # blend in a weak oracle signal to raise within-block AUC by ~lift
        noise = rng.normal(size=m.sum())
        zz[m] = z[m] + lift * 4 * (y[m] - y[m].mean()) * 0.25 + 0 * noise
    print(f"  within-block shift {lift}: global AUC {roc_auc_score(y, zz):.6f}")
