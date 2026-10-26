"""Builds Final_Model_19A_NestedPseudoLabel.ipynb.

Idea: 300k unlabelled test rows come from the same generator. Earlier pseudo-labelling (full-train stack as teacher)
leaked: the teacher had seen the validation labels (route target encodings over all train). Here the teacher for
outer fold k is an XGB trained on folds != k only, so fold k's labels never reach the pseudo-labels.
Student for fold k = XGB on (train folds != k) + (test rows labelled by teacher k), scored on fold k.
Variants: soft (each test row twice, weights p and 1-p), hard (round p), hard-confident (p<0.05 or p>0.95).
Only the difference to the teacher (= base XGB) matters. GPU XGB, ~10-15 min.
Run: python build_notebook.py
"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 19A - fold-nested pseudo-labelling of the test rows
Teacher for fold k never sees fold k. Student = train folds + pseudo-labelled test rows. Same XGB, same features.
""")
code(r'''
import os, glob, json, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")
def tick(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
def err(name):
    (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc()[-2000:])
RES = {}
def save_res(): json.dump(RES, open(OUT / "results_m19a.json", "w"), indent=1, default=str)
COMP = str(Path(sorted(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True))[0]).parent)
tr = pd.read_csv(f"{COMP}/train.csv", dtype=str); te = pd.read_csv(f"{COMP}/test.csv", dtype=str)
y = tr["satisfaction"].astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "satisfied"]).astype(int).values
NTR, NTE = len(tr), len(te)
assert 0.3 < y.mean() < 0.6, y.mean()
FEATS = [c for c in tr.columns if c not in ("id", "satisfaction")]
og = []
for p in glob.glob("/kaggle/input/**/*.csv", recursive=True):
    if p.startswith(COMP): continue
    try:
        h = pd.read_csv(p, nrows=2)
        if "Inflight service" in h.columns and "satisfaction" in h.columns: og.append(pd.read_csv(p, dtype=str))
    except Exception: pass
og = pd.concat(og, ignore_index=True)
assert 120000 < len(og) < 140000, len(og)
og_y = (og["satisfaction"].str.strip() == "satisfied").astype(int).values
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fid = np.zeros(NTR, int)
for k, (a, b) in enumerate(FOLDS): fid[b] = k
fp = glob.glob("/kaggle/input/**/fold_ids_m1.npy", recursive=True)
if fp: assert (np.load(fp[0]) == fid).all(), "fold mismatch"; tick("folds == fold_ids_m1.npy")
tick(f"train {NTR} test {NTE} original {len(og)}")
''')

md("## 1. Features (same as Model 18A base): raw + value counts + original-data teacher + fold-safe route TE")
code(r'''
import xgboost as xgb, lightgbm as lgb
from sklearn.preprocessing import TargetEncoder
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = [c for c in FEATS if c not in CATS]
allc = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
cats_map = {c: {v: i for i, v in enumerate(sorted(allc[c].dropna().unique()))} for c in CATS}
def enc_frame(df):
    X = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in NUMS})
    for c in CATS: X[c] = df[c].map(cats_map[c]).astype(float)
    return X
XTR, XTE, XOG = enc_frame(tr), enc_frame(te), enc_frame(og)
for c in ["Flight Distance", "Age", "Departure Delay in Minutes", "Arrival Delay in Minutes"]:
    vc = pd.concat([XTR[c], XTE[c]]).value_counts()
    XTR[c + "_cnt"] = XTR[c].map(vc).astype(float); XTE[c + "_cnt"] = XTE[c].map(vc).astype(float)
teach = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1).fit(XOG[NUMS + CATS], og_y)
XTR["og_teacher"] = teach.predict_proba(XTR[NUMS + CATS])[:, 1]; XTE["og_teacher"] = teach.predict_proba(XTE[NUMS + CATS])[:, 1]
tick(f"features ready: {XTR.shape[1]} columns")
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=8, learning_rate=0.04,
         subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0, max_bin=1024)
def fold_frames(a, b):
    Xa, Xb, Xt = XTR.iloc[a].copy(), XTR.iloc[b].copy(), XTE.copy()
    te_ = TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=0)
    Xa["fd_te"] = te_.fit_transform(Xa[["Flight Distance"]], y[a]).ravel()
    Xb["fd_te"] = te_.transform(Xb[["Flight Distance"]]).ravel(); Xt["fd_te"] = te_.transform(Xt[["Flight Distance"]]).ravel()
    return Xa, Xb, Xt
def fit_pred(Xs, ys, ws, Xb, yb, Xt):
    ds = xgb.DMatrix(Xs, label=ys, weight=ws); db = xgb.DMatrix(Xb, label=yb)
    bst = xgb.train(P, ds, 8000, evals=[(db, "v")], early_stopping_rounds=200, verbose_eval=False)
    it = (0, bst.best_iteration + 1)
    return bst.predict(db, iteration_range=it, output_margin=True), bst.predict(xgb.DMatrix(Xt), iteration_range=it, output_margin=True)
''')

md("## 2. Teacher (fold k never seen) -> pseudo-labels -> students")
code(r'''
VARS = ["teacher", "soft", "hard", "hard_conf"]
OOF = {v: np.zeros(NTR) for v in VARS}; TST = {v: np.zeros(NTE) for v in VARS}; FA = {v: [] for v in VARS}
for k, (a, b) in enumerate(FOLDS):
    try:
        Xa, Xb, Xt = fold_frames(a, b)
        o, t = fit_pred(Xa, y[a], np.ones(len(a)), Xb, y[b], Xt)
        OOF["teacher"][b] = o; TST["teacher"] += t / 5; FA["teacher"].append(float(roc_auc_score(y[b], o)))
        pt = 1 / (1 + np.exp(-t))                             # pseudo-label probabilities from a model that never saw fold k
        # soft: every test row twice, label 1 with weight p and label 0 with weight 1-p
        Xs = pd.concat([Xa, Xt, Xt], ignore_index=True)
        ys = np.concatenate([y[a], np.ones(NTE), np.zeros(NTE)]); ws = np.concatenate([np.ones(len(a)), pt, 1 - pt])
        o, t2 = fit_pred(Xs, ys, ws, Xb, y[b], Xt); OOF["soft"][b] = o; TST["soft"] += t2 / 5; FA["soft"].append(float(roc_auc_score(y[b], o)))
        Xs = pd.concat([Xa, Xt], ignore_index=True); ys = np.concatenate([y[a], (pt > 0.5).astype(int)])
        o, t2 = fit_pred(Xs, ys, np.ones(len(ys)), Xb, y[b], Xt); OOF["hard"][b] = o; TST["hard"] += t2 / 5; FA["hard"].append(float(roc_auc_score(y[b], o)))
        m = (pt < 0.05) | (pt > 0.95)
        Xs = pd.concat([Xa, Xt[m]], ignore_index=True); ys = np.concatenate([y[a], (pt[m] > 0.5).astype(int)])
        o, t2 = fit_pred(Xs, ys, np.ones(len(ys)), Xb, y[b], Xt); OOF["hard_conf"][b] = o; TST["hard_conf"] += t2 / 5; FA["hard_conf"].append(float(roc_auc_score(y[b], o)))
        RES[f"fold{k}"] = {v: FA[v][-1] for v in VARS}; RES[f"fold{k}_conf_share"] = float(m.mean())
        tick(f"fold {k}: " + " ".join(f"{v} {FA[v][-1]:.6f}" for v in VARS)); save_res()
    except Exception: err(f"fold{k}")
for v in VARS:
    try:
        RES[v] = float(roc_auc_score(y, OOF[v]))
        if v != "teacher":
            RES[v + "_delta"] = RES[v] - RES["teacher"]; RES[v + "_folds_up"] = int(sum(s > t for s, t in zip(FA[v], FA["teacher"])))
        np.save(OUT / f"oof_m19_{v}.npy", OOF[v].astype(np.float32)); np.save(OUT / f"test_m19_{v}.npy", TST[v].astype(np.float32))
    except Exception: err(f"save_{v}")
RES["total_minutes"] = round((time.time() - T0) / 60, 1); save_res()
print(json.dumps(RES, indent=1, default=str))
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push_19a").mkdir(parents=True, exist_ok=True)
nbf.write(nb, HERE / "kaggle_push_19a" / "Final_Model_19A_NestedPseudoLabel.ipynb"); nbf.write(nb, HERE / "Final_Model_19A_NestedPseudoLabel.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-19a-nestedpl", "title": "S6E10 Final Model 19A NestedPL",
        "code_file": "Final_Model_19A_NestedPseudoLabel.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": False, "competition_sources": ["playground-series-s6e10"],
        "dataset_sources": ["teejmahal20/airline-passenger-satisfaction", "mitanshkanani/s6e10-final-model-outputs"],
        "kernel_sources": []}
(HERE / "kaggle_push_19a" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
