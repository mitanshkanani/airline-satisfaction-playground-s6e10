"""Builds Final_Model_5C_FinalStack.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 5C — final stack: the 64 members of Model 4 + Stage B members (fold-seed and pseudo-label)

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

md("## 4b. Stage B members")
code("""
try:
    for n in ["xgb_pl", "xgb_tuned_f33", "realmlp_fe_f33", "realmlp_pl", "realmlp_fe_f2026"]:
        add(f"m5b_{n}", np.load(d / f"oof_{n}.npy"), np.load(d / f"test_{n}.npy"), "m5b")
except Exception:
    (OUT / "error_load_b.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
print("m5b:", [n for n in OOF if n.startswith("m5b_")])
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





md("## 6. Final stack: 64 members + accepted Stage B members")
code("""
base64 = [n for n in OOF if SRC[n] in ("ours", "goodpjw2008", "busyaprime")]
B2 = ["m5b_xgb_tuned_f33", "m5b_realmlp_fe_f33", "m5b_realmlp_fe_f2026"]
B1 = ["m5b_xgb_pl", "m5b_realmlp_pl"]
B2 = [n for n in B2 if n in OOF]; B1 = [n for n in B1 if n in OOF]
print("base members:", len(base64), "| B2:", B2, "| B1:", B1)

def stack_cv(names, C=0.05):
    A = np.column_stack([Z[n] for n in names]).astype(np.float32); AT = np.column_stack([ZT[n] for n in names]).astype(np.float32)
    cv = np.zeros(NTR)
    for a, b in FOLDS:
        cv[b] = LogisticRegression(C=C, max_iter=3000).fit(A[a], y[a]).decision_function(A[b])
    lr = LogisticRegression(C=C, max_iter=3000).fit(A, y)
    folds = [float(roc_auc_score(y[b], cv[b])) for _, b in FOLDS]
    return dict(cv=float(roc_auc_score(y, cv)), folds=folds, w=dict(zip(names, lr.coef_[0].round(4).tolist())), test=lr.decision_function(AT))

ST, LOG = {}, []
ST["base64"] = stack_cv(base64); print("base64 (must be ~0.961990):", round(ST["base64"]["cv"], 6), flush=True)

def greedy(tag, cands):
    cur, best = list(base64), ST["base64"]
    for n in sorted(cands, key=lambda n: -SINGLE[n]):
        try:
            s = stack_cv(cur + [n])
        except Exception:
            (OUT / f"error_{tag}_{n}.txt").write_text(traceback.format_exc()); continue
        gain = s["cv"] - best["cv"]; up = int((np.array(s["folds"]) > np.array(best["folds"])).sum())
        ok = gain >= 0.00001 and up >= 4
        LOG.append(dict(stack=tag, member=n, single=SINGLE[n], gain=gain, folds_up=up, accepted=ok))
        print(f"  {tag}: + {n:24s} single {SINGLE[n]:.6f} gain {gain:+.6f} folds up {up}/5 -> {'ACCEPT' if ok else 'reject'}", flush=True)
        if ok:
            cur, best = cur + [n], s
    ST[tag] = best; ST[tag]["members_added"] = [n for n in cur if n not in base64]
    print(f"{tag}: CV {best['cv']:.6f} added {ST[tag]['members_added']}", flush=True)
greedy("C_clean", B2)
greedy("C_pl", B2 + B1)
if B2 + B1:
    ST["C_all5"] = stack_cv(base64 + B2 + B1); print("C_all5 (all forced):", round(ST["C_all5"]["cv"], 6))
""")

md("## 7. Save")
code("""
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)
for k, v in ST.items():
    write_sub(1 / (1 + np.exp(-v["test"])), f"sub_{k}.csv")
sp = {n: float(pd.Series(OOF[n]).corr(pd.Series(OOF["gp_realmlp_vb_aux"]), method="spearman")) for n in B2 + B1}
sp2 = {n: float(pd.Series(OOF[n]).corr(pd.Series(OOF["ba_realmlp"]), method="spearman")) for n in B2 + B1}
json.dump(dict(model="Final Model 5C - final stack", stacks={k: {kk: vv for kk, vv in v.items() if kk != "test"} for k, v in ST.items()},
               greedy_log=LOG, single={n: SINGLE[n] for n in B2 + B1}, spearman_vs_gp_realmlp_vb_aux=sp, spearman_vs_ba_realmlp=sp2,
               seconds=round(time.time() - T0, 1)), open(OUT / "results_m5c.json", "w"), indent=1)
print("total", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_5C_FinalStack.ipynb"))
print("written")
