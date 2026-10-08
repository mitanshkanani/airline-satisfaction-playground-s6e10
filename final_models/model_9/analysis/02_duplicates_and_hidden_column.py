"""Model 9 analysis 2: label-noise ceiling (duplicate feature rows) and the dropped
`Inflight service` column (present in the original data, removed from train/test)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
te = pd.read_csv(ROOT + "data/test.csv")
og = pd.concat([pd.read_csv(ROOT + "data/original/train.csv"), pd.read_csv(ROOT + "data/original/test.csv")])
y = tr["satisfaction"].astype(int).values
feats = [c for c in tr.columns if c not in ("id", "satisfaction")]
z = 0.8 * np.load(ROOT + "final_models/model_8/stage_b/outputs/oof_stack8b_lr.npy") + \
    0.2 * np.load(ROOT + "final_models/model_8/stage_b/outputs/oof_stack8b_xgb_meta_ctx.npy")

# 1) exact duplicate feature rows inside train
key = tr[feats].astype(str).agg("|".join, axis=1)
g = pd.DataFrame({"k": key, "y": y, "z": z}).groupby("k")
sz = g["y"].transform("size")
print(f"train rows in a duplicate group: {(sz > 1).sum()} ({(sz > 1).mean():.4%})")
dup = pd.DataFrame({"k": key, "y": y})[sz > 1].groupby("k")["y"].agg(["mean", "size"])
print(f"dup groups {len(dup)}, with conflicting labels {((dup['mean'] > 0) & (dup['mean'] < 1)).sum()}")
# duplicates with test
tkey = te[feats].astype(str).agg("|".join, axis=1)
print(f"test rows whose exact features appear in train: {tkey.isin(set(key)).sum()}")

# 2) near-duplicate: same everything except Age / delays
core = [c for c in feats if c not in ("Age", "Departure Delay in Minutes", "Arrival Delay in Minutes")]
ck = tr[core].astype(str).agg("|".join, axis=1)
cs = ck.map(ck.value_counts())
print(f"rows sharing all non-age/delay columns with another row: {(cs > 1).mean():.4%}")

# 3) Bayes-noise view: how confident is the stack? fraction of rows with p in (0.2, 0.8)
p = 1 / (1 + np.exp(-z))
print(f"stack OOF AUC {roc_auc_score(y, z):.6f}; rows with 0.2<p<0.8: {((p > .2) & (p < .8)).mean():.3%}")
for lo, hi in [(0, .02), (.02, .1), (.1, .3), (.3, .7), (.7, .9), (.9, .98), (.98, 1)]:
    m = (p >= lo) & (p < hi)
    print(f"  p in [{lo:.2f},{hi:.2f}): n={m.sum():7d}  mean y={y[m].mean():.4f}  mean p={p[m].mean():.4f}")

# 4) Inflight service in the original: how predictable from the kept columns, and
#    how much label signal does it carry beyond them?
print("\noriginal rows:", len(og), "| Inflight service corr with other ratings:")
R = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
     "Gate location", "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment",
     "On-board service", "Leg room service", "Baggage handling", "Checkin service", "Cleanliness"]
print(og[R + ["Inflight service"]].corr()["Inflight service"].drop("Inflight service").round(3).sort_values().to_string())
# distribution comparison: does train look like it was generated WITH that column?
for c in ["Baggage handling", "On-board service", "Leg room service"]:
    print(c, "train", tr[c].value_counts(normalize=True).sort_index().round(3).values,
          "orig", og[c].value_counts(normalize=True).sort_index().round(3).values)
