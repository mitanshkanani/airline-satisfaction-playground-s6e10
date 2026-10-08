"""Builds Final_Model_5A_Stacker.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 5A — better stacker on the 64 members of Model 4

Segment-aware logistic regression, a LightGBM level-2 stacker and blends of the two, all scored with CV on our folds
(`StratifiedKFold(5, shuffle=True, random_state=42)`). No base model is trained; CPU only.

Credits: goodpjw2008 (48 members, Apache 2.0), busyaprime (5 members), teejmahal20 (original data); ours: 8 members of Models 1-3.
""")

code("""
import glob, json, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
T0 = time.time(); OUT = Path("/kaggle/working")
def find(pattern, must=True):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits or not must, f"{pattern} not found"
    return hits
TRAIN = [p for p in find("train.csv") if "playground-series-s6e10" in p][0]
TEST = [p for p in find("test.csv") if "playground-series-s6e10" in p][0]
tr, te = pd.read_csv(TRAIN), pd.read_csv(TEST)
TARGET = "satisfaction"; y = tr[TARGET].astype(int).values; NTR = len(tr)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fold_ids = np.zeros(NTR, np.int8)
for k, (_, b) in enumerate(FOLDS):
    fold_ids[b] = k
FID = find("fold_ids_m1.npy")[0]
assert (np.load(FID) == fold_ids).all(), "fold ids differ from Model 1 - STOP"
print("train", tr.shape, "test", te.shape, "| folds verified")
OOF, TEST_P, SRC = {}, {}, {}
def add(name, oof, tst, src):
    oof, tst = np.asarray(oof, float), np.asarray(tst, float)
    assert len(oof) == NTR and len(tst) == len(te), f"{name}: wrong length"
    assert np.isfinite(oof).all() and np.isfinite(tst).all(), f"{name}: NaN/inf"
    OOF[name], TEST_P[name], SRC[name] = oof, tst, src
""")

md("## 1. Our 8 members")
code("""
d = Path(FID).parent
for n in ["xgb_m1", "realmlp_pub", "realmlp_fe", "lgb_m3", "cat_m3", "xgb_bin4096", "xgb_d10", "xgb_tuned"]:
    add(f"our_{n}", np.load(d / f"oof_{n}.npy"), np.load(d / f"test_{n}.npy"), "ours")
print("ours:", [n for n in OOF])
""")

md("## 2. goodpjw2008's 48 members (kernel output `oof_members.csv` / `test_members.csv`)")
code("""
try:
    mo_path = [p for p in find("oof_members.csv") if "tabpfn-route-categories" in p] or find("oof_members.csv")
    assert len(mo_path) == 1, mo_path
    mo = pd.read_csv(mo_path[0]).set_index("id").reindex(tr["id"])
    mt = pd.read_csv(mo_path[0].replace("oof_members", "test_members")).set_index("id").reindex(te["id"])
    assert list(mo.columns) == list(mt.columns)
    assert not mo.isna().any().any() and not mt.isna().any().any(), "ids do not match"
    for c in mo.columns:
        add(f"gp_{c}", mo[c].values, mt[c].values, "goodpjw2008")
    print("goodpjw2008 members:", mo.shape[1])
except Exception:
    (OUT / "error_goodpjw.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")

md("## 3. busyaprime's 5 members (`oof_ours.npz`; format inspected first, printed below)")
code("""
try:
    for f in find("oof_ours.npz", False) + find("oof_stacks.npz", False):
        z = np.load(f, allow_pickle=True)
        print(f, {k: z[k].shape for k in z.files})
    z = np.load(find("oof_ours.npz")[0], allow_pickle=True)
    keys = z.files
    for k in keys:
        a = z[k]
        if a.ndim == 1 and len(a) == NTR:
            base = k.replace("oof_", "").replace("_oof", "")
            tk = [t for t in keys if t != k and base in t and z[t].ndim == 1 and len(z[t]) == len(te)]
            if tk:
                add(f"ba_{base}", a, z[tk[0]], "busyaprime")
    print("busyaprime members added:", [n for n in OOF if n.startswith("ba_")])
except Exception:
    (OUT / "error_busyaprime.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")

md("## 5. Logit transform and single-member scores")
code("""
Z, ZT = {}, {}
for n in OOF:
    is_prob = OOF[n].min() >= 0 and OOF[n].max() <= 1          # decided once per member, same rule for oof and test
    if is_prob:
        f = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
        Z[n], ZT[n] = f(OOF[n]), f(TEST_P[n])
    else:
        m, s = OOF[n].mean(), OOF[n].std()
        Z[n], ZT[n] = (OOF[n] - m) / s, (TEST_P[n] - m) / s
SINGLE = {n: float(roc_auc_score(y, OOF[n])) for n in OOF}
print(len(OOF), "members; non-probability:", [n for n in OOF if not (OOF[n].min() >= 0 and OOF[n].max() <= 1)])
print(pd.Series(SINGLE).sort_values(ascending=False).round(6).head(15).to_string())
""")



md("## 6. Stackers")
code("""
import lightgbm as lgb
from scipy.stats import rankdata
names = [n for n in OOF if SRC[n] != "najiama"]                       # the 64 of Model 4
A = np.column_stack([Z[n] for n in names]).astype(np.float32)
AT = np.column_stack([ZT[n] for n in names]).astype(np.float32)
print("members:", len(names), A.shape, AT.shape)
ctx_cols = ["Type of Travel", "Class", "Customer Type"]
seg_tr = tr[ctx_cols].astype(str).agg("|".join, axis=1).values
seg_te = te[ctx_cols].astype(str).agg("|".join, axis=1).values
print("segments:", pd.Series(seg_tr).value_counts().to_dict())
RES, TESTS, OOFS, KIND = {}, {}, {}, {}

def score(name, oof, tst, kind="logit"):
    folds = [float(roc_auc_score(y[b], oof[b])) for _, b in FOLDS]
    RES[name] = dict(cv=float(roc_auc_score(y, oof)), folds=folds); TESTS[name] = tst; OOFS[name] = oof; KIND[name] = kind
    print(f"{name:24s} CV {RES[name]['cv']:.6f}  folds {np.round(folds, 6).tolist()}", flush=True)
""")
code("""
# (1) baseline: Model 4 stacker (must reproduce ~0.961990)
def lr_stack(Atr, ytr, Ava, C=0.05):
    m = LogisticRegression(C=C, max_iter=3000).fit(Atr, ytr); return m.decision_function(Ava), m
oof = np.zeros(NTR)
for a, b in FOLDS:
    oof[b] = lr_stack(A[a], y[a], A[b])[0]
score("lr_global", oof, lr_stack(A, y, AT)[1].decision_function(AT))
""")
code("""
# (2) segment-aware LR: global LR logit + per-segment LR logit, blended 50/50 (global term keeps small segments stable)
def seg_lr(Atr, ytr, segtr, Ava, segva, C=0.05):
    g = LogisticRegression(C=C, max_iter=3000).fit(Atr, ytr)
    out = g.decision_function(Ava).copy()
    for s in np.unique(segva):
        itr, iva = segtr == s, segva == s
        if itr.sum() < 20000 or len(np.unique(ytr[itr])) < 2:
            continue
        m = LogisticRegression(C=C, max_iter=3000).fit(Atr[itr], ytr[itr])
        out[iva] = 0.5 * out[iva] + 0.5 * m.decision_function(Ava[iva])
    return out
try:
    oof = np.zeros(NTR)
    for a, b in FOLDS:
        oof[b] = seg_lr(A[a], y[a], seg_tr[a], A[b], seg_tr[b])
    score("lr_segment", oof, seg_lr(A, y, seg_tr, AT, seg_te))
except Exception:
    (OUT / "error_lr_segment.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")
code("""
# (3) LightGBM level-2 on member logits + raw context (small, strongly regularised)
try:
    CTX = pd.concat([tr, te], ignore_index=True)[ctx_cols + ["Flight Distance", "Age"]].copy()
    for c in ctx_cols:
        CTX[c] = CTX[c].astype("category").cat.codes
    L2 = np.column_stack([np.vstack([A, AT]), CTX.values.astype(np.float32)])
    L2tr, L2te = L2[:NTR], L2[NTR:]
    P2 = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=2000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0)
    oof, tst = np.zeros(NTR), np.zeros(len(te))
    for a, b in FOLDS:
        m = lgb.train(P2, lgb.Dataset(L2tr[a], y[a]), 3000, valid_sets=[lgb.Dataset(L2tr[b], y[b])],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[b] = m.predict(L2tr[b], raw_score=True); tst += m.predict(L2te, raw_score=True) / 5
        print("  lgb_l2 fold done, rounds", m.best_iteration, flush=True)
    score("lgb_l2", oof, tst)
except Exception:
    (OUT / "error_lgb_l2.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")
code("""
# (4) blends on the z-scale; only 3 weights tried (a finer grid would be optimistic)
z = lambda v: (v - v.mean()) / v.std()
for w in (0.3, 0.5, 0.7):
    for a_, b_ in (("lr_global", "lgb_l2"), ("lr_segment", "lgb_l2")):
        if a_ in OOFS and b_ in OOFS:
            score(f"blend_{a_}_{b_}_{w}", w * z(OOFS[a_]) + (1 - w) * z(OOFS[b_]),
                  w * z(TESTS[a_]) + (1 - w) * z(TESTS[b_]), kind="z")
""")

md("## 7. Decision and save")
code("""
base = RES["lr_global"]
print("lr_global reproduces Model 4 (0.961990)?", round(base["cv"], 6))
cand = {k: v for k, v in RES.items() if k != "lr_global"}
best_A = max(cand, key=lambda k: cand[k]["cv"]) if cand else "lr_global"
gain = RES[best_A]["cv"] - base["cv"]
up = int((np.array(RES[best_A]["folds"]) > np.array(base["folds"])).sum())
submit_A = gain >= 0.00002 and up >= 4
print(f"best_A = {best_A}  gain {gain:+.6f}  folds up {up}/5  -> SUBMIT_A = {submit_A}")

def to_prob(v, kind):
    return 1 / (1 + np.exp(-v)) if kind == "logit" else rankdata(v) / len(v)
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)
for k in RES:
    write_sub(to_prob(TESTS[k], KIND[k]), f"sub_A_{k}.csv")
np.save(OUT / "oof_best_A.npy", OOFS[best_A].astype(np.float32)); np.save(OUT / "test_best_A.npy", TESTS[best_A].astype(np.float32))
json.dump(dict(model="Final Model 5A - stackers", n_members=len(names), results=RES, best_A=best_A, gain_vs_lr_global=gain,
               folds_up=up, submit_A=bool(submit_A), seconds=round(time.time() - T0, 1)), open(OUT / "results_m5a.json", "w"), indent=1)
print("total", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_5A_Stacker.ipynb"))
print("written")
