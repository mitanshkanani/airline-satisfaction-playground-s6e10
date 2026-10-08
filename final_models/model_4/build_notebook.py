"""Builds Final_Model_4_MegaStack.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 4 — mega-stack: our 8 members + goodpjw2008's 48 + busyaprime's 5 (+ najiama blends)

**Playground S6E10 · Predicting Airline Satisfaction · metric ROC AUC**

Model 3 showed that more tree models on our own features add nothing (+0.00003 CV). The leaders stack members
we do not have, and several of them published their out-of-fold and test predictions. This notebook stacks them
with ours using a logistic regression on logits, scored with cross-validation on our folds (`StratifiedKFold(5, shuffle=True, random_state=42)`).
No model is trained here; it runs on CPU.

## Credits (most of the members are other people's public work)
* **goodpjw2008**, *S6E10 | TabPFN + Route Categories | LB 0.96160* (Apache 2.0), 48 members:
  https://www.kaggle.com/code/goodpjw2008/s6e10-tabpfn-route-categories-lb-0-96160
* **busyaprime**, *S6E10 | Route or distance? Both | LB 0.96169*: https://www.kaggle.com/code/busyaprime/s6e10-route-or-distance-both-lb-0-96169
* **najiama**, dataset *s6e10-oof*: https://www.kaggle.com/datasets/najiama/s6e10-oof
* **teejmahal20**, the original Airline Passenger Satisfaction dataset.
* Ours: 8 members from Final Models 1-3 (XGBoost, RealMLP x2, LightGBM, CatBoost, 3 XGBoost variants).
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

md("## 4. najiama's blends (experiment only: a blend's OOF may be slightly optimistic)")
code("""
try:
    for f in find("*_blend_oof.csv"):
        b = Path(f).name.split("_")[0]
        o = pd.read_csv(f); s = pd.read_csv(Path(f).with_name(f"{b}_submission.csv"))
        o = o.set_index("id").reindex(tr["id"]) if "id" in o.columns else o
        s = s.set_index("id").reindex(te["id"])
        add(f"nj_{b}", o[TARGET].values, s[TARGET].values, "najiama")
    print("najiama:", [n for n in OOF if n.startswith("nj_")])
except Exception:
    (OUT / "error_najiama.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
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

md("## 6. Stacks (cross-validated on our folds, so the printed CV is honest)")
code("""
def stack_cv(names, C=1.0):
    A = np.column_stack([Z[n] for n in names]); AT = np.column_stack([ZT[n] for n in names])
    cv = np.zeros(NTR)
    for a, b in FOLDS:
        cv[b] = LogisticRegression(C=C, max_iter=3000).fit(A[a], y[a]).decision_function(A[b])
    lr = LogisticRegression(C=C, max_iter=3000).fit(A, y)
    pt = 1 / (1 + np.exp(-lr.decision_function(AT)))
    folds = [float(roc_auc_score(y[b], cv[b])) for _, b in FOLDS]
    return dict(cv=float(roc_auc_score(y, cv)), folds=folds, w=dict(zip(names, lr.coef_[0].round(4).tolist())), test=pt, oof=cv)

ours = [n for n in OOF if SRC[n] == "ours"]; gp = [n for n in OOF if SRC[n] == "goodpjw2008"]
ba = [n for n in OOF if SRC[n] == "busyaprime"]; nj = [n for n in OOF if SRC[n] == "najiama"]
PLAN = {"A_ours8": ours, "B_gp48": gp, "C_gp48_ours8": gp + ours, "C2_gp48_ours8_ba": gp + ours + ba,
        "D_all_plus_najiama": gp + ours + ba + nj}
ST = {}
for k, names in PLAN.items():
    if not names:
        continue
    for C in ([1.0, 0.05] if k.startswith("C") else [1.0]):
        key = f"{k}_C{C}"
        try:
            ST[key] = stack_cv(names, C); print(f"{key:28s} n={len(names):3d} CV {ST[key]['cv']:.6f}", flush=True)
        except Exception:
            (OUT / f"error_{key}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
if "C_gp48_ours8_C1.0" in ST and "B_gp48_C1.0" in ST:
    dd = np.array(ST["C_gp48_ours8_C1.0"]["folds"]) - np.array(ST["B_gp48_C1.0"]["folds"])
    print("our 8 add on top of goodpjw2008's 48:", round(ST["C_gp48_ours8_C1.0"]["cv"] - ST["B_gp48_C1.0"]["cv"], 6), "| folds up:", int((dd > 0).sum()), "/ 5")
""")

md("## 7. Save submissions and results")
code("""
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)
for k, v in ST.items():
    write_sub(v["test"], f"sub_{k}.csv")
best = max([k for k in ST if k.startswith("C")], key=lambda k: ST[k]["cv"])
write_sub(ST[best]["test"], "submission.csv")
np.save(OUT / "stack_oof_best.npy", ST[best]["oof"].astype(np.float32))
sp = {n: float(pd.Series(OOF[n]).corr(pd.Series(OOF["our_xgb_m1"]), method="spearman")) for n in OOF}
json.dump(dict(model="Final Model 4 - mega-stack", single_auc=SINGLE, sources=SRC,
               stacks={k: dict(cv=v["cv"], folds=v["folds"], weights=v["w"]) for k, v in ST.items()},
               best=best, prev_best_cv=0.961462, prev_best_lb=0.96103, corr_to_our_xgb=sp,
               seconds=round(time.time() - T0, 1)), open(OUT / "results_m4.json", "w"), indent=1)
print("best:", best, round(ST[best]["cv"], 6), "| total", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_4_MegaStack.ipynb"))
print("written")
