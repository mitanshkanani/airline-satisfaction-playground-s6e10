"""Builds Final_Model_3_GBDT_Stack.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 3 — GBDT members + big stack

**Playground S6E10 · Predicting Airline Satisfaction · metric ROC AUC**

Model 2 (stack of XGB + 2 RealMLPs): CV 0.961428 / LB 0.96103. This notebook adds five tree-family members
(LightGBM, CatBoost, three XGBoost variants) on the same route-ID features and original-data teachers, and stacks
them with the three earlier members (logistic regression on logits, plus hill-climbing selection).

Same `StratifiedKFold(5, shuffle=True, random_state=42)` as every other model. Needs a CUDA GPU (teachers, XGB, CatBoost).
""")

code("""
import os, subprocess, sys
if os.path.exists("/kaggle/input"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit"], check=True)
""")

code("""
import glob, json, logging, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
import torch, xgboost as xgb, pytabkit, lightgbm as lgb, catboost, sklearn
from pytabkit import RealMLP_TD_Classifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import KFold, StratifiedKFold
warnings.filterwarnings("ignore")
for name in ("lightning", "lightning.pytorch", "pytorch_lightning", "lightning.fabric"):
    logging.getLogger(name).setLevel(logging.ERROR)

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
    ROOT = Path.cwd().resolve().parents[1]
    TRAIN, TEST = ROOT / "data/train.csv", ROOT / "data/test.csv"
    OG_FILES = [ROOT / "data/original/train.csv", ROOT / "data/original/test.csv"]
    OUT = Path.cwd() / "outputs"
OUT.mkdir(exist_ok=True)

assert torch.cuda.is_available(), "RealMLP needs a CUDA GPU"
DEVICE = "cuda"
print("on kaggle:", ON_KAGGLE, "| torch", torch.__version__, "|", torch.cuda.get_device_name(0),
      "| pytabkit", pytabkit.__version__ if hasattr(pytabkit, "__version__") else "?")
T_START = time.time()
""")

md("## 1. Data and folds (identical to Model 1)")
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
SMOKE = os.environ.get("SMOKE") == "1"   # tiny dry run: 20k rows, 1 epoch
if SMOKE:
    tr, te = tr.sample(20000, random_state=0).reset_index(drop=True), te.head(299844).copy()
    REALMLP_SMOKE = {"n_epochs": 1}
tr[TARGET] = tr[TARGET].astype(int)
og[TARGET] = (og[TARGET] == "satisfied").astype(int)
og = og[FEATS + [TARGET]].drop_duplicates().reset_index(drop=True)

y, NTR = tr[TARGET].values, len(tr)
full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fold_ids = np.zeros(NTR, np.int8)
for k, (_, b) in enumerate(FOLDS):
    fold_ids[b] = k
FID = glob.glob("/kaggle/input/**/fold_ids_m1.npy", recursive=True)
if not SMOKE:
    assert FID and (np.load(FID[0]) == fold_ids).all(), "fold ids differ from Model 1 - STOP"
    print("fold assignment identical to Model 1: verified")
print("train", tr.shape, "test", te.shape, "original", og.shape)
""")

md("""
## 2. Original-data teachers (no competition labels used)
* `og_xgb`: XGBoost on the original rows, 3 seeds (same as Model 1)
* `og_realmlp`: RealMLP on the original rows, 3 seeds × 8 epochs (new)
""")
code("""
REALMLP = dict(
    n_ens=8, n_epochs=3, batch_size=256, use_early_stopping=False,
    lr=0.053, wd=0.0236, sq_mom=0.988, lr_sched="lin_cos_log_15", wd_sched="cos_log_15",
    first_layer_lr_factor=0.25, embedding_size=5, max_one_hot_cat_size=18,
    hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="expm4t",
    plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=2.33,
    ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False, bias_init_mode="neg-uniform-dynamic-2",
    tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
)

def nn_frame(X):
    \"\"\"RealMLP input: every raw numeric/rating column also gets a categorical twin (one embedding per
    distinct value, e.g. per route). Teacher probabilities are near 0/1, so they enter as logits.\"\"\"
    X = X.copy()
    X["Arrival Delay in Minutes"] = X["Arrival Delay in Minutes"].fillna(0.0)
    num = X.select_dtypes("number").columns
    X[num] = X[num].fillna(0.0)          # RealMLP rejects NaN (e.g. value count of a missing delay)
    for c in [c for c in X.columns if c.startswith("og_")]:
        q = X[c].clip(1e-6, 1 - 1e-6)
        X[c] = np.log(q / (1 - q)).astype(np.float32)
    cat_cols = list(CATS)
    for c in NUMS + RATINGS:
        X[c + "_cat_"] = X[c].astype(int).astype(str)
        cat_cols.append(c + "_cat_")
    for c in cat_cols:
        X[c] = X[c].astype(str).astype("category")
    return X, cat_cols

OG = pd.DataFrame(index=range(len(full)))
t0 = time.time()
both = pd.concat([full, og[FEATS]], ignore_index=True)
for c in CATS:
    both[c] = both[c].astype("category").cat.codes
p = np.zeros(len(full))
for s in range(3):
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
                          colsample_bytree=0.5, device=DEVICE, random_state=s)
    m.fit(both.iloc[len(full):], og[TARGET])
    p += m.predict_proba(both.iloc[:len(full)])[:, 1] / 3
OG["og_xgb"] = p.astype(np.float32)

B, b_cats = nn_frame(pd.concat([full, og[FEATS]], ignore_index=True))
p = np.zeros(len(full))
for s in range(1 if SMOKE else 3):
    m = RealMLP_TD_Classifier(**{**REALMLP, "n_epochs": 1 if SMOKE else 8}, device=DEVICE, random_state=s, verbosity=0, val_fraction=0.05)
    m.fit(B.iloc[len(full):], og[TARGET].values, cat_col_names=b_cats)
    p += m.predict_proba(B.iloc[:len(full)])[:, 1] / (1 if SMOKE else 3)
OG["og_realmlp"] = p.astype(np.float32)
del B; torch.cuda.empty_cache()
TEACHER = {c: float(roc_auc_score(y, OG[c].values[:NTR])) for c in OG}
TEACHER["pearson_between"] = float(np.corrcoef(OG["og_xgb"], OG["og_realmlp"])[0, 1])
print("teachers vs competition labels:", {k: round(v, 5) for k, v in TEACHER.items()}, f"({time.time()-t0:.0f}s)")
""")

md("## 3. Route-ID features (identical to Model 1)")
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

def base_frame(route=False, teachers=False):
    X = full.copy()
    if route:
        X = pd.concat([X, FDAGG, CNT], axis=1)
    if teachers:
        X = pd.concat([X, OG], axis=1)
    return X
""")



md("## 4. Members: old vectors, tree frame, CV runner")
code("""
import gc, traceback
if SMOKE:
    OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
OOF, TEST, RESULTS = {}, {}, {}
if not SMOKE:
    src = Path(FID[0]).parent
    for n in ["xgb_m1", "realmlp_pub", "realmlp_fe"]:
        OOF[n], TEST[n] = np.load(src / f"oof_{n}.npy").astype(float), np.load(src / f"test_{n}.npy").astype(float)
        RESULTS[n] = dict(oof_auc=float(roc_auc_score(y, OOF[n])), source="previous run")
    print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items()})   # expect 0.961107 / 0.960767 / 0.961130

def tree_frame():
    X = base_frame(route=True, teachers=True)       # raw + FDAGG + CNT + og_xgb + og_realmlp
    for c in CATS:
        X[c] = X[c].astype("category")
    return X
XT = tree_frame()
np.save(OUT / "og_features.npy", OG[["og_xgb", "og_realmlp"]].values.astype(np.float32))

def run_cv(name, fit_fn, X, te_flag=True):
    \"\"\"fit_fn(Xa, ya, Xb, yb) -> predict(X) function. Saves vectors immediately; never crashes the notebook.\"\"\"
    try:
        Xtr, Xte = X.iloc[:NTR], X.iloc[NTR:]
        oof, tst, t0, folds = np.zeros(NTR), np.zeros(len(Xte)), time.time(), []
        for k, (a, b) in enumerate(FOLDS):
            tf = time.time()
            Xa, Xb, Xt = Xtr.iloc[a], Xtr.iloc[b], Xte
            if te_flag:
                Xa, (Xb, Xt) = add_te(Xa, y[a], [Xb, Xt])
            predict = fit_fn(Xa, y[a], Xb, y[b])
            oof[b] = predict(Xb); tst += predict(Xt) / 5
            folds.append(dict(fold=k, auc=float(roc_auc_score(y[b], oof[b])), seconds=round(time.time() - tf, 1)))
            print(f"  {name} fold {k}: {folds[-1]['auc']:.6f} ({folds[-1]['seconds']}s)", flush=True)
            del predict; gc.collect()
        OOF[name], TEST[name] = oof, tst
        RESULTS[name] = dict(oof_auc=float(roc_auc_score(y, oof)), folds=folds, seconds=round(time.time() - t0, 1),
                             fold_auc_std=float(np.std([f["auc"] for f in folds])))
        np.save(OUT / f"oof_{name}.npy", oof.astype(np.float32)); np.save(OUT / f"test_{name}.npy", tst.astype(np.float32))
        print(f"{name}: OOF AUC {RESULTS[name]['oof_auc']:.6f}", flush=True)
    except Exception:
        (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")

md("""
## 5. New members (each in try/except; one failing member never stops the others)
| name | library | why |
|---|---|---|
| `lgb_m3` | LightGBM (CPU) | leaf-wise trees: a different family member |
| `cat_m3` | CatBoost (GPU) | symmetric trees + native categorical statistics |
| `xgb_bin4096` | XGBoost, max_bin=4096 | fine bins can split on individual routes/ages |
| `xgb_d10` | XGBoost, depth 10 | deeper interactions |
| `xgb_tuned` | XGBoost, public Optuna params | best public single XGB |
""")
code("""
N_EST, ES = (300, 50) if SMOKE else (20000, 400)
XGB_BASE = dict(n_estimators=N_EST, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
                reg_lambda=1.0, max_bin=256, tree_method="hist", device="cuda", eval_metric="auc", early_stopping_rounds=ES,
                enable_categorical=True, max_cat_to_onehot=1, random_state=42)
def fit_xgb(**over):
    def fit(Xa, ya, Xb, yb):
        m = xgb.XGBClassifier(**{**XGB_BASE, **over}).fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
        return lambda X: m.predict_proba(X)[:, 1]
    return fit
def fit_lgb(Xa, ya, Xb, yb):
    m = lgb.LGBMClassifier(n_estimators=N_EST, learning_rate=0.02, num_leaves=127, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, max_bin=255, n_jobs=-1, verbose=-1, random_state=42)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(ES, verbose=False)])
    return lambda X: m.predict_proba(X)[:, 1]
def cat_str(X):
    X = X.copy(); X[CATS] = X[CATS].astype(str); return X
def fit_cat(Xa, ya, Xb, yb):
    Xa, Xb = cat_str(Xa), cat_str(Xb)
    m = CatBoostClassifier(iterations=N_EST, learning_rate=0.05, depth=8, l2_leaf_reg=3.0, border_count=254, task_type="GPU",
                           eval_metric="Logloss", early_stopping_rounds=ES, random_seed=42, cat_features=CATS, verbose=0,
                           allow_writing_files=False)
    m.fit(Xa, ya, eval_set=(Xb, yb))
    return lambda X: m.predict_proba(cat_str(X))[:, 1]

run_cv("lgb_m3", fit_lgb, XT)
run_cv("cat_m3", fit_cat, XT)
run_cv("xgb_bin4096", fit_xgb(max_bin=4096), XT)
run_cv("xgb_d10", fit_xgb(max_depth=10, min_child_weight=20, random_state=2), XT)
run_cv("xgb_tuned", fit_xgb(max_depth=9, min_child_weight=55, subsample=0.92, colsample_bytree=0.8, colsample_bynode=0.5,
                            reg_lambda=3.55, reg_alpha=0.012, gamma=0.26), XT)
""")

md("""
## 6. Stacking
Logistic regression on logits, scored with cross-validated AUC (`StratifiedKFold(seed=7)`), so the score is not optimistic.
Three stackers: all members, all members with stronger regularisation, and greedy forward selection (hill climbing).
""")
code("""
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def stack_cv(names, C=1.0):
    Z = np.column_stack([logit(OOF[n]) for n in names]); ZT = np.column_stack([logit(TEST[n]) for n in names])
    cv = np.zeros(NTR)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Z, y):
        cv[b] = LogisticRegression(C=C, max_iter=2000).fit(Z[a], y[a]).decision_function(Z[b])
    lr = LogisticRegression(C=C, max_iter=2000).fit(Z, y)
    return float(roc_auc_score(y, cv)), dict(zip(names, lr.coef_[0].round(4).tolist())), 1 / (1 + np.exp(-lr.decision_function(ZT)))

names_all = list(OOF)
print("Spearman correlation between OOF vectors:")
print(pd.DataFrame(OOF).corr(method="spearman").round(5))
STACKS = {}
STACKS["lr_all"] = stack_cv(names_all)
STACKS["lr_all_C0.05"] = stack_cv(names_all, C=0.05)
sel, best = [], -1
order = sorted(names_all, key=lambda n: -RESULTS[n]["oof_auc"])
improved = True
while improved:
    improved = False
    for n in [m for m in order if m not in sel]:
        sc = stack_cv(sel + [n])[0]
        if sc > best + 0.000005:
            best, cand, improved = sc, n, True
    if improved:
        sel.append(cand); print("hill-climb add", cand, round(best, 6), flush=True)
STACKS["hill_climb"] = stack_cv(sel)
for k, v in STACKS.items():
    print(f"{k:14s} CV AUC {v[0]:.6f}  weights {v[1]}")
best_stack = max(STACKS, key=lambda k: STACKS[k][0])
print("best stack:", best_stack, round(STACKS[best_stack][0], 6))
""")

md("## 7. Save submissions and results")
code("""
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)
write_sub(STACKS[best_stack][2], "submission.csv")
write_sub(STACKS[best_stack][2], "Final_Model_3_stack_submission.csv")
for k, v in STACKS.items():
    write_sub(v[2], f"stack_{k}.csv")
spear = pd.DataFrame(OOF).corr(method="spearman").round(5).to_dict()
versions = dict(lightgbm=lgb.__version__, catboost=catboost.__version__, xgboost=xgb.__version__, pytabkit=getattr(pytabkit, "__version__", "?"),
                sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__, torch=torch.__version__)
json.dump(dict(model="Final Model 3 - GBDT members + stack", results=RESULTS,
               stacks={k: dict(cv_auc=v[0], weights=v[1]) for k, v in STACKS.items()}, best_stack=best_stack,
               hill_climb_selection=sel, spearman=spear, versions=versions, prev_best_cv=0.961428, prev_best_lb=0.96103,
               teacher_auc={c: float(roc_auc_score(y, OG[c].values[:NTR])) for c in OG},
               total_seconds=round(time.time() - T_START, 1)), open(OUT / "results_m3.json", "w"), indent=1, default=str)
print("total runtime", round((time.time() - T_START) / 60, 1), "min")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_3_GBDT_Stack.ipynb"))
print("written")
