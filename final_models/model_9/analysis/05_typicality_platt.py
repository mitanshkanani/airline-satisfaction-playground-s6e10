"""Model 9 analysis 5: does label noise depend on how 'typical' a row is?
If the generator produced noisier labels for rare/atypical rows, the stack should be less
confident there. Test: fold-nested per-group Platt scaling z' = a_g*z + b_g (2 params/group),
groups = typicality bins (and typicality x confidence side). Light: 2-param fits only."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = "C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/"
tr = pd.read_csv(ROOT + "data/train.csv")
te = pd.read_csv(ROOT + "data/test.csv")
og = pd.concat([pd.read_csv(ROOT + "data/original/train.csv"), pd.read_csv(ROOT + "data/original/test.csv")])
y = tr["satisfaction"].astype(int).values
folds = np.load(ROOT + "final_models/model_1/outputs/fold_ids_m1.npy")
o = ROOT + "final_models/model_8/stage_b/outputs/"
z = 0.8 * np.load(o + "oof_stack8b_lr.npy") + 0.2 * np.load(o + "oof_stack8b_xgb_meta_ctx.npy")
base = roc_auc_score(y, z)
R = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
     "Gate location", "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment",
     "On-board service", "Leg room service", "Baggage handling", "Checkin service", "Cleanliness"]
C = ["Customer Type", "Type of Travel", "Class"]

def key(df, cols):
    return df[cols].astype(str).agg("|".join, axis=1)

allx = pd.concat([tr.drop(columns="satisfaction"), te])
T = {}
for name, cols in {"r13": R, "r13c": R + C, "r6": R[:6], "r7b": R[6:], "rc_route": C + ["Flight Distance"],
                   "age_route": ["Age", "Flight Distance"]}.items():
    k_og = key(og, cols).value_counts()
    k_all = key(allx, cols).value_counts()
    kt = key(tr, cols)
    T[f"og_{name}"] = kt.map(k_og).fillna(0).values      # support in the ORIGINAL data
    T[f"syn_{name}"] = kt.map(k_all).fillna(0).values    # support in train+test (unlabelled, no leak)
# ratio: how much the generator over-produces this pattern relative to the original
T["ratio_r13c"] = (T["syn_r13c"] + 1) / (T["og_r13c"] * len(allx) / len(og) + 1)
# rating dispersion: atypical = ratings that disagree with each other
T["r_std"] = tr[R].replace(0, np.nan).std(1).fillna(0).values

def nested_platt(g):
    z2 = z.copy()
    for f in range(5):
        trn, val = folds != f, folds == f
        for gv in np.unique(g):
            mt, mv = trn & (g == gv), val & (g == gv)
            if mv.sum() == 0 or mt.sum() < 500 or y[mt].min() == y[mt].max():
                continue
            lr = LogisticRegression(C=1.0).fit(z[mt, None], y[mt])
            z2[mv] = lr.decision_function(z[mv, None])
    return roc_auc_score(y, z2) - base

print(f"base {base:.6f}")
# control: global Platt (should be ~0, AUC is rank-invariant to a single monotone map)
print(f"control one group: {nested_platt(np.zeros(len(y), int))*1e5:+.2f}e-5")
rows = []
for name, t in T.items():
    tb = pd.qcut(pd.Series(t).rank(method="first"), 8, labels=False).values
    side = (z > 0).astype(int)
    for gname, g in {"tbin": tb, "tbin x side": tb * 2 + side}.items():
        d = nested_platt(g)
        rows.append((name, gname, d))
        print(f"{name:12s} {gname:12s} dAUC={d*1e5:+.2f}e-5", flush=True)
    # does the confident-error rate move with typicality?
    conf = (z < np.log(0.1 / 0.9)) | (z > np.log(0.9 / 0.1))
    err = np.where(z > 0, 1 - y, y)
    print("   conf-error rate by typicality bin:",
          " ".join(f"{err[conf & (tb == b)].mean():.4f}" for b in range(8)))
pd.DataFrame(rows, columns=["typicality", "grouping", "dAUC"]).to_csv(
    ROOT + "final_models/model_9/analysis/05_typicality_platt.csv", index=False)
