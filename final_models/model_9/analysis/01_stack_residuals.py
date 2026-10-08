"""Model 9 analysis 1: where is the leak-free stack (8B) systematically wrong?

For each candidate grouping g we fit, fold-nested, a per-group logit shift
  z' = z + b_g,  b_g = shrunk mean residual of group g on the other 4 folds
and measure the OOF AUC change. Gains above ~0.00001 are worth a Kaggle run.
Light numpy/pandas only (no model training).
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
y = tr["satisfaction"].astype(int).values
folds = np.load(ROOT + "final_models/model_1/outputs/fold_ids_m1.npy")
out = ROOT + "final_models/model_8/stage_b/outputs/"
stacks = {k: np.load(out + f"oof_stack8b_{k}.npy") for k in ["lr", "xgb_meta", "xgb_meta_ctx"]}
# stack outputs are logits; 8B blend = 0.8 LR + 0.2 XGB-ctx in logit space
z = 0.8 * stacks["lr"] + 0.2 * stacks["xgb_meta_ctx"]
p = 1 / (1 + np.exp(-z))
base = roc_auc_score(y, z)
print(f"base blend AUC {base:.6f} | lr {roc_auc_score(y, stacks['lr']):.6f}")

R = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
     "Gate location", "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment",
     "On-board service", "Leg room service", "Baggage handling", "Checkin service", "Cleanliness"]
C = ["Gender", "Customer Type", "Type of Travel", "Class"]
tr["ratings"] = tr[R].astype(str).agg("".join, axis=1)
tr["cats"] = tr[C].astype(str).agg("|".join, axis=1)
tr["route"] = tr["Flight Distance"]
tr["route_cls"] = tr["route"].astype(str) + "|" + tr["Class"]
tr["age"] = tr["Age"]
tr["age_cats"] = tr["Age"].astype(str) + "|" + tr["cats"]
tr["dep"] = tr["Departure Delay in Minutes"].clip(upper=200)
tr["arr_nan"] = tr["Arrival Delay in Minutes"].isna().astype(int)
tr["delay_diff"] = (tr["Arrival Delay in Minutes"] - tr["Departure Delay in Minutes"]).clip(-60, 60)
tr["ratings_cats"] = tr["ratings"] + "|" + tr["cats"]
tr["wifi_ob_ent"] = tr[["Inflight wifi service", "Online boarding", "Inflight entertainment"]].astype(str).agg("".join, axis=1) + "|" + tr["Type of Travel"] + "|" + tr["Class"]
tr["n_ratings0"] = (tr[R] == 0).sum(1)
tr["rating_sum"] = tr[R].sum(1)
tr["pbin"] = pd.qcut(z, 50, labels=False, duplicates="drop")
tr["pbin_cats"] = tr["pbin"].astype(str) + "|" + tr["cats"]
tr["pbin_route"] = tr["pbin"].astype(str) + "|" + tr["route"].astype(str)

# residual on the logit scale (gradient of log-loss): y - p
res = y - p
def nested_shift(key, k=50.0):
    g = tr[key].astype(str).values
    z2 = z.copy()
    for f in range(5):
        trn, val = folds != f, folds == f
        df = pd.DataFrame({"g": g[trn], "r": res[trn], "w": (p * (1 - p))[trn]})
        agg = df.groupby("g").agg(rs=("r", "sum"), ws=("w", "sum"), n=("r", "size"))
        # one Newton step for the group logit offset, shrunk by k pseudo-rows
        b = agg["rs"] / (agg["ws"] + k * 0.1)
        z2[val] = z[val] + pd.Series(g[val]).map(b).fillna(0).values
    return roc_auc_score(y, z2) - base, tr[key].nunique()

keys = ["cats", "route", "route_cls", "age", "age_cats", "dep", "arr_nan", "delay_diff", "ratings",
        "ratings_cats", "wifi_ob_ent", "n_ratings0", "rating_sum", "pbin", "pbin_cats", "pbin_route"]
rows = []
for key in keys:
    for k in [10.0, 100.0]:
        d, n = nested_shift(key, k)
        rows.append((key, k, n, d))
        print(f"{key:14s} k={k:5.0f} groups={n:7d}  dAUC={d*1e5:+.2f}e-5", flush=True)

# per-segment AUC + calibration table for the main categorical cells
seg = tr.assign(p=p, y=y).groupby("cats").agg(n=("y", "size"), ym=("y", "mean"), pm=("p", "mean"))
seg["bias"] = seg["ym"] - seg["pm"]
print(seg.sort_values("n", ascending=False).head(16).to_string())
pd.DataFrame(rows, columns=["key", "k", "groups", "dAUC"]).to_csv(
    ROOT + "final_models/model_9/analysis/01_residual_shifts.csv", index=False)
