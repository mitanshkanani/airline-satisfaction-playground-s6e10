"""Model 10 analysis 2: near-duplicate 'twins'.
If the generator emits several rows from one latent 'parent' (same label), rows that agree on all
columns but one should share labels MORE than the stack expects. Test: correlation between a row's
stack residual (y - p) and the mean residual of its train twins. Positive and significant = edge
(a twin-label feature for test rows, from labelled train twins)."""
import numpy as np, pandas as pd

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
te = pd.read_csv(ROOT + "data/test.csv")
y = tr["satisfaction"].astype(int).values
o = ROOT + "final_models/model_8/stage_b/outputs/"
z = 0.8 * np.load(o + "oof_stack8b_lr.npy") + 0.2 * np.load(o + "oof_stack8b_xgb_meta_ctx.npy")
p = 1 / (1 + np.exp(-z))
r = y - p
cols = [c for c in tr.columns if c not in ("id", "satisfaction")]
allx = pd.concat([tr[cols], te[cols]], ignore_index=True).fillna(-1)
NTR = len(tr)

def codes(cs):
    return allx[cs].astype(str).agg("|".join, axis=1).factorize()[0]

R = cols[2:15]
keys = {"all20": cols}
for c in cols:
    keys["drop " + c] = [k for k in cols if k != c]
keys["no age/delays"] = [k for k in cols if k not in ("Age", "Departure Delay in Minutes", "Arrival Delay in Minutes")]
keys["ratings+cats"] = R + ["Gender", "Customer Type", "Type of Travel", "Class"]
keys["ratings+cats+route"] = keys["ratings+cats"] + ["Flight Distance"]
rows = []
for name, cs in keys.items():
    g = codes(cs)
    gt = g[:NTR]
    s = pd.DataFrame({"g": gt, "r": r, "y": y})
    agg = s.groupby("g").agg(n=("r", "size"), rs=("r", "sum"))
    n = agg.n.reindex(gt).values
    rs = agg.rs.reindex(gt).values
    has = n >= 2
    twin_r = np.where(has, (rs - r) / np.maximum(n - 1, 1), 0)
    c = np.corrcoef(r[has], twin_r[has])[0, 1] if has.sum() > 100 else np.nan
    se = 1 / np.sqrt(max(has.sum(), 1))
    te_has = np.isin(g[NTR:], gt).sum()
    rows.append((name, int(has.sum()), int(te_has), c, c / se if has.sum() > 100 else np.nan))
    print(f"{name:40s} train rows with twins {has.sum():7d}  test rows with train twins {te_has:7d}  corr(res, twin res) {c:+.4f}  z={c/se:+.1f}", flush=True)
pd.DataFrame(rows, columns=["key", "train_with_twins", "test_with_twins", "corr", "z"]).to_csv(
    ROOT + "final_models/model_10/analysis/02_twins.csv", index=False)
