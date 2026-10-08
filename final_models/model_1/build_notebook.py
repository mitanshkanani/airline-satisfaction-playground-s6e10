"""Builds Final_Model_1_XGBoost.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 1 — XGBoost + Route-ID features + Original-data knowledge

**Playground S6E10 · Predicting Airline Satisfaction · metric ROC AUC**

Previous best: LightGBM, CV 0.958954 / public LB 0.95837. Top of LB: 0.96177.

Two ideas this model adds (see `IMPLEMENTATION_PLAN.md`):
1. `Flight Distance` is a **route ID** (3,521 values, all copied from the original data), so we
   describe each route with a profile, value counts and fold-safe target encoding.
2. A model trained **only on the original 130k rows** is a clean teacher (AUC 0.955 on our labels
   without seeing them); its prediction becomes a feature.

The notebook runs the full 5-fold CV three times (ablation) so every block's gain is measured.
Runs locally (repo layout) or on Kaggle (attach the competition + `teejmahal20/airline-passenger-satisfaction`).
""")

code("""
import glob, json, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import KFold, StratifiedKFold
warnings.filterwarnings("ignore")

ON_KAGGLE = os.path.exists("/kaggle/input")
if ON_KAGGLE:
    def find(name, hint):
        hits = sorted(p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if hint in p)
        assert hits, f"{name} ({hint}) not found"
        return hits[0]
    TRAIN, TEST = find("train.csv", "playground-series-s6e10"), find("test.csv", "playground-series-s6e10")
    OG_FILES = [find(f, "airline-passenger-satisfaction") for f in ("train.csv", "test.csv")]
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().resolve().parents[1]          # final_models/model_1 -> repo root
    TRAIN, TEST = ROOT / "data/train.csv", ROOT / "data/test.csv"
    OG_FILES = [ROOT / "data/original/train.csv", ROOT / "data/original/test.csv"]
    OUT = Path.cwd() / "outputs"
OUT.mkdir(exist_ok=True)

def has_cuda():
    try:
        xgb.XGBClassifier(n_estimators=2, device="cuda").fit(np.random.rand(200, 3), np.arange(200) % 2)
        return True
    except Exception:
        return False
DEVICE = "cuda" if has_cuda() else "cpu"
N_EST, ES, SEED = 20000, 400, 42
print("on kaggle:", ON_KAGGLE, "| device:", DEVICE, "| xgboost", xgb.__version__)
T_START = time.time()
""")

md("## 1. Data and folds\nThe original data has one extra column (`Inflight service`) which the competition dropped; we drop it too.")
code("""
TARGET, FD = "satisfaction", "Flight Distance"
RATINGS = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
           "Gate location", "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment",
           "On-board service", "Leg room service", "Baggage handling", "Checkin service", "Cleanliness"]
CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMS = ["Age", FD, "Departure Delay in Minutes", "Arrival Delay in Minutes"]
FEATS = NUMS + RATINGS + CATS

tr, te = pd.read_csv(TRAIN), pd.read_csv(TEST)
og = pd.concat([pd.read_csv(f, index_col=0) for f in OG_FILES], ignore_index=True)
tr[TARGET] = tr[TARGET].astype(int)
og[TARGET] = (og[TARGET] == "satisfied").astype(int)
og = og[FEATS + [TARGET]].drop_duplicates().reset_index(drop=True)

y, NTR = tr[TARGET].values, len(tr)
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)   # train rows first, then test
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fold_ids = np.zeros(NTR, np.int8)
for k, (_, b) in enumerate(FOLDS):
    fold_ids[b] = k
np.save(OUT / "fold_ids_m1.npy", fold_ids)

print("train", tr.shape, "test", te.shape, "original", og.shape, "| positive rate", round(y.mean(), 6))
print("distinct Flight Distance:", full[FD].nunique(),
      "| share of comp FD values present in original:", full[FD].isin(og[FD]).mean())
""")

md("""
## 2. Knowledge from the original dataset
XGBoost trained on the original rows **only** (3 seeds averaged), then used to predict every competition row.
No competition label is touched, so this feature is leak-free and computed once for train + test.
""")
code("""
t0 = time.time()
both = pd.concat([full, og[FEATS]], ignore_index=True)
for c in CATS:
    both[c] = both[c].astype("category").cat.codes
og_pred = np.zeros(len(full))
for s in range(3):
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
                          colsample_bytree=0.5, device=DEVICE, random_state=s)
    m.fit(both.iloc[len(full):], og[TARGET])
    og_pred += m.predict_proba(both.iloc[:len(full)])[:, 1] / 3
OG_FEAT = og_pred.astype(np.float32)
og_auc = roc_auc_score(y, OG_FEAT[:NTR])
print(f"original-only model vs competition labels: AUC {og_auc:.5f}  ({time.time()-t0:.0f}s)")

zone = pd.cut(OG_FEAT[:NTR], [0, 0.02, 0.98, 1], labels=["sure negative", "unsure", "sure positive"], include_lowest=True)
zones = pd.DataFrame({"zone": zone, "y": y}).groupby("zone", observed=True)["y"].agg(rows="size", positive_rate="mean")
print(zones.round(4))
""")

md("""
## 3. Route-ID features
* **Route profile** — mean of every other feature per `Flight Distance` value, plus route size. No target.
* **Value counts** of each numeric column over train + test. No target.
* **Target encoding** on 6 keys, nested 5-fold inside each outer training fold (a row never sees its own label).
""")
code("""
CNT = pd.DataFrame({f"cnt_{c}": full[c].map(full[c].value_counts()).astype(np.float32) for c in NUMS})

coded = full.copy()
for c in CATS:
    coded[c] = coded[c].astype("category").cat.codes
grp = coded.groupby(FD)
FDAGG = pd.DataFrame({f"fdm_{c}": grp[c].transform("mean").astype(np.float32) for c in FEATS if c != FD})
FDAGG["fd_cnt"] = grp["Age"].transform("size").astype(np.float32)

def combine_keys(cols):
    code = np.zeros(len(full), dtype=np.int64)
    for c in cols:
        k = pd.factorize(full[c], use_na_sentinel=False)[0]
        code = code * (k.max() + 1) + k
    return pd.factorize(code)[0]

TE_KEYS = [[FD], ["Age"], [FD, "Age"], [FD, "Class"], [FD, "Type of Travel"],
           ["Age", "Class", "Type of Travel", "Customer Type"]]
KEY = {"te_" + "|".join(c[:6] for c in cols): combine_keys(cols) for cols in TE_KEYS}

def target_encode(k_fit, y_fit, k_apply, smooth=20.0):
    prior = y_fit.mean()
    s = pd.DataFrame({"k": k_fit, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    enc = (s["sum"] + prior * smooth) / (s["count"] + smooth)
    return pd.Series(k_apply).map(enc).fillna(prior).values.astype(np.float32)

def add_te(Xa, ya, others):
    Xa, others = Xa.copy(), [o.copy() for o in others]
    for name, codes in KEY.items():
        ka, col = codes[Xa.index.values], np.zeros(len(Xa), dtype=np.float32)
        for i, j in KFold(5, shuffle=True, random_state=0).split(ka):
            col[j] = target_encode(ka[i], ya[i], ka[j])
        Xa[name] = col
        for o in others:
            o[name] = target_encode(ka, ya, codes[o.index.values])
    return Xa, others

def make_frame(route=False, og_feat=False):
    X = full.copy()
    for c in CATS:
        X[c] = X[c].astype("category")
    if route:
        X = pd.concat([X, FDAGG, CNT], axis=1)
    if og_feat:
        X["og_xgb"] = OG_FEAT
    return X

print("route profile cols:", FDAGG.shape[1], "| count cols:", CNT.shape[1], "| TE keys:", len(KEY))
""")

md("## 4. Cross-validation harness\nSame model and folds for every ablation step; only the inputs change.")
code("""
XGB_PARAMS = dict(n_estimators=N_EST, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.5,
                  min_child_weight=5, reg_lambda=1.0, max_bin=256, tree_method="hist", device=DEVICE,
                  eval_metric="auc", early_stopping_rounds=ES, enable_categorical=True, max_cat_to_onehot=1,
                  random_state=SEED)
RESULTS = {}

def run_cv(name, X, te_flag):
    Xtr, Xte = X.iloc[:NTR], X.iloc[NTR:]
    oof, tst, t0 = np.zeros(NTR), np.zeros(len(Xte)), time.time()
    folds, curves, imps = [], [], []
    for k, (a, b) in enumerate(FOLDS):
        tf = time.time()
        Xa, Xb, Xt = Xtr.iloc[a], Xtr.iloc[b], Xte
        if te_flag:
            Xa, (Xb, Xt) = add_te(Xa, y[a], [Xb, Xt])
        m = xgb.XGBClassifier(**XGB_PARAMS).fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
        oof[b] = m.predict_proba(Xb)[:, 1]
        tst += m.predict_proba(Xt)[:, 1] / len(FOLDS)
        auc = roc_auc_score(y[b], oof[b])
        folds.append(dict(fold=k, auc=auc, logloss=log_loss(y[b], oof[b]), best_iter=int(m.best_iteration),
                          seconds=round(time.time() - tf, 1)))
        curves.append(m.evals_result()["validation_0"]["auc"][::10])
        imps.append(pd.Series(m.get_booster().get_score(importance_type="gain")))
        print(f"  {name} fold {k}: AUC {auc:.6f}  iters {m.best_iteration:5d}  ({time.time()-tf:.0f}s)")
    imp = pd.concat(imps, axis=1).fillna(0).mean(1).sort_values(ascending=False)
    RESULTS[name] = dict(oof_auc=roc_auc_score(y, oof), oof_logloss=log_loss(y, oof),
                         fold_auc_std=float(np.std([f["auc"] for f in folds])), folds=folds,
                         n_features=X.shape[1] + (len(KEY) if te_flag else 0),
                         seconds=round(time.time() - t0, 1), curves=curves,
                         importance={k: float(v) for k, v in imp.head(30).items()})
    print(f"{name:12s} OOF AUC {RESULTS[name]['oof_auc']:.6f}  logloss {RESULTS[name]['oof_logloss']:.6f}"
          f"  ({time.time()-t0:.0f}s)")
    return oof, tst
""")

md("## 5. Ablation — raw → + route features → + original-data knowledge")
code("""
oof_raw,   tst_raw   = run_cv("raw",        make_frame(),                          te_flag=False)
oof_route, tst_route = run_cv("route",      make_frame(route=True),                te_flag=True)
oof_full,  tst_full  = run_cv("route+og",   make_frame(route=True, og_feat=True),  te_flag=True)
""")

md("## 6. Results and artifacts")
code("""
PREV_BEST_CV, PREV_BEST_LB = 0.958954, 0.95837
table = pd.DataFrame({k: {"OOF AUC": v["oof_auc"], "OOF logloss": v["oof_logloss"], "fold σ": v["fold_auc_std"],
                          "features": v["n_features"], "seconds": v["seconds"]} for k, v in RESULTS.items()}).T
table["gain vs prev best"] = table["OOF AUC"] - PREV_BEST_CV
print(table.round(6).to_string())

pd.DataFrame(RESULTS["route+og"]["folds"]).round(6)
""")
code("""
np.save(OUT / "oof_xgb_m1.npy", oof_full.astype(np.float32))
np.save(OUT / "test_xgb_m1.npy", tst_full.astype(np.float32))
sub = pd.DataFrame({"id": te["id"].values, TARGET: tst_full})
assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
sub.to_csv(OUT / "submission.csv", index=False)
sub.to_csv(OUT / "Final_Model_1_submission.csv", index=False)

# correlation with the previous best model, if its vector is around
prev = None
for p in [Path("../../previous_models/Model 1/kaggle submission 1/oof_lgb.npy"), *map(Path, glob.glob("/kaggle/input/**/oof_lgb.npy", recursive=True))]:
    if p.exists():
        prev = np.load(p); break
corr = None
if prev is not None:
    corr = dict(pearson=float(np.corrcoef(prev, oof_full)[0, 1]),
                spearman=float(pd.Series(prev).corr(pd.Series(oof_full), method="spearman")))
    print("vs previous Model 1 (LightGBM) OOF:", corr)

summary = dict(model="Final Model 1 - XGBoost + route-ID + original knowledge", device=DEVICE,
               xgboost_version=xgb.__version__, params={k: v for k, v in XGB_PARAMS.items()},
               og_model_auc=og_auc, og_zones=zones.reset_index().astype({"zone": str}).to_dict("records"),
               prev_best_cv=PREV_BEST_CV, prev_best_lb=PREV_BEST_LB, corr_vs_prev=corr,
               ablation=RESULTS, total_seconds=round(time.time() - T_START, 1),
               oof_pred_hist=np.histogram(oof_full, bins=40, range=(0, 1))[0].tolist(),
               test_pred_hist=np.histogram(tst_full, bins=40, range=(0, 1))[0].tolist())
json.dump(summary, open(OUT / "results_m1.json", "w"), indent=1, default=str)
print("saved to", OUT, "| total runtime", round((time.time() - T_START) / 60, 1), "min")
""")

md("""
## 7. Feature importance (gain, mean over folds) for the submitted model
""")
code("""
pd.Series(RESULTS["route+og"]["importance"]).head(20).round(1)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_1_XGBoost.ipynb"))
print("written")
