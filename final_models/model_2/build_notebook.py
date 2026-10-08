"""Builds Final_Model_2_RealMLP.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 2 — RealMLP (pytabkit) with route-ID features and original-data teachers

**Playground S6E10 · Predicting Airline Satisfaction · metric ROC AUC**

Final Model 1 (XGBoost): CV 0.961107 / LB 0.96084. This notebook adds a model from a *different family*,
because the top of the leaderboard is decided by stacking models that make different mistakes.

* `realmlp_pub`: public RealMLP recipe on our folds (control, and a diversity member for the stack)
* `realmlp_fe`: the same network + Model 1's features + two original-data teachers, 6 epochs (**submission**)
* Last section: Model 1 + Model 2 logistic stack, scored out-of-fold.

Needs a CUDA GPU. Same `StratifiedKFold(5, shuffle=True, random_state=42)` as every other model.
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
import torch, xgboost as xgb, pytabkit
from pytabkit import RealMLP_TD_Classifier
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
    hits = glob.glob("/kaggle/input/**/oof_xgb_m1.npy", recursive=True)
    M1_DIR = Path(hits[0]).parent if hits else None
else:
    ROOT = Path.cwd().resolve().parents[1]
    TRAIN, TEST = ROOT / "data/train.csv", ROOT / "data/test.csv"
    OG_FILES = [ROOT / "data/original/train.csv", ROOT / "data/original/test.csv"]
    OUT, M1_DIR = Path.cwd() / "outputs", ROOT / "final_models/model_1/outputs"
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
if not SMOKE and M1_DIR is not None and (M1_DIR / "fold_ids_m1.npy").exists():
    assert (np.load(M1_DIR / "fold_ids_m1.npy") == fold_ids).all(), "folds differ from Model 1"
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

md("## 4. RealMLP cross-validation harness")
code("""
RESULTS, OOF, TEST = {}, {}, {}

def run_cv(name, X, cat_cols, te_flag, **over):
    Xtr, Xte = X.iloc[:NTR], X.iloc[NTR:]
    oof, tst, t0, folds = np.zeros(NTR), np.zeros(len(Xte)), time.time(), []
    for k, (a, b) in enumerate(FOLDS):
        tf = time.time()
        Xa, Xb, Xt = Xtr.iloc[a], Xtr.iloc[b], Xte
        if te_flag:
            Xa, (Xb, Xt) = add_te(Xa, y[a], [Xb, Xt])
        m = RealMLP_TD_Classifier(**{**REALMLP, **over, **(REALMLP_SMOKE if SMOKE else {})}, device=DEVICE, random_state=42,
                                  val_metric_name="1-auc_ovr", verbosity=0)
        m.fit(Xa, y[a], X_val=Xb, y_val=y[b], cat_col_names=cat_cols)
        oof[b] = m.predict_proba(Xb)[:, 1]
        tst += m.predict_proba(Xt)[:, 1] / len(FOLDS)
        auc = roc_auc_score(y[b], oof[b])
        folds.append(dict(fold=k, auc=auc, logloss=log_loss(y[b], np.clip(oof[b], 1e-7, 1 - 1e-7)),
                          seconds=round(time.time() - tf, 1)))
        print(f"  {name} fold {k}: AUC {auc:.6f}  ({time.time()-tf:.0f}s)", flush=True)
        del m; torch.cuda.empty_cache()
    OOF[name], TEST[name] = oof, tst
    RESULTS[name] = dict(oof_auc=roc_auc_score(y, oof), oof_logloss=log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7)),
                         fold_auc_std=float(np.std([f["auc"] for f in folds])), folds=folds,
                         n_inputs=X.shape[1] + (len(KEY) if te_flag else 0), n_epochs=over.get("n_epochs", REALMLP["n_epochs"]),
                         seconds=round(time.time() - t0, 1))
    np.save(OUT / f"oof_{name}.npy", oof.astype(np.float32))
    np.save(OUT / f"test_{name}.npy", tst.astype(np.float32))
    print(f"{name:12s} OOF AUC {RESULTS[name]['oof_auc']:.6f}  ({time.time()-t0:.0f}s)", flush=True)
""")

md("## 5. Variant A — public recipe (raw columns + categorical twins, 3 epochs)")
code("""
X_pub, cats = nn_frame(base_frame())
prev = glob.glob("/kaggle/input/**/oof_realmlp_pub.npy", recursive=True) if ON_KAGGLE else []
if prev:   # already trained in an earlier Kaggle run: reuse it instead of spending GPU time again
    d = Path(prev[0]).parent
    OOF["realmlp_pub"], TEST["realmlp_pub"] = np.load(d / "oof_realmlp_pub.npy"), np.load(d / "test_realmlp_pub.npy")
    RESULTS["realmlp_pub"] = dict(oof_auc=roc_auc_score(y, OOF["realmlp_pub"]), reused=True, n_epochs=3)
    print("realmlp_pub reused from earlier run, OOF AUC", round(RESULTS["realmlp_pub"]["oof_auc"], 6))
else:
    run_cv("realmlp_pub", X_pub, cats, te_flag=False)
del X_pub
import gc; gc.collect(); torch.cuda.empty_cache()
""")

md("## 6. Variant B — + route features + teacher logits + target encoding, 6 epochs (submission)")
code("""
import traceback
X_fe, cats = nn_frame(base_frame(route=True, teachers=True))
for c in X_fe.columns:
    if X_fe[c].dtype == "float64":
        X_fe[c] = X_fe[c].astype(np.float32)
try:
    run_cv("realmlp_fe", X_fe, cats, te_flag=True, n_epochs=6)
except Exception:
    err = traceback.format_exc()
    print(err)
    (OUT / "error_fe.txt").write_text(err)
""")

md("""
## 7. Does Model 2 complement Model 1?
Logistic regression on the logits of each model's OOF predictions. Its score is cross-validated
(weights for each row are fitted on other rows, `StratifiedKFold(seed=7)`), so it isn't optimistic.
""")
code("""
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def stack(names):
    Z = np.column_stack([logit(OOF[n]) for n in names])
    ZT = np.column_stack([logit(TEST[n]) for n in names])
    cv = np.zeros(NTR)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Z, y):
        cv[b] = LogisticRegression(C=1.0, max_iter=1000).fit(Z[a], y[a]).decision_function(Z[b])
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y)
    return roc_auc_score(y, cv), dict(zip(names, lr.coef_[0].round(4).tolist())), 1 / (1 + np.exp(-lr.decision_function(ZT)))

if not SMOKE and M1_DIR is not None and (M1_DIR / "oof_xgb_m1.npy").exists():
    OOF["xgb_m1"], TEST["xgb_m1"] = np.load(M1_DIR / "oof_xgb_m1.npy"), np.load(M1_DIR / "test_xgb_m1.npy")
    RESULTS["xgb_m1"] = dict(oof_auc=roc_auc_score(y, OOF["xgb_m1"]))

names = list(OOF)
CORR = {"pearson": pd.DataFrame(OOF).corr().round(5).to_dict(),
        "spearman": pd.DataFrame(OOF).corr(method="spearman").round(5).to_dict()}
print("Spearman correlation between OOF vectors:")
print(pd.DataFrame(OOF).corr(method="spearman").round(5))

STACKS = {}
for combo in [["xgb_m1", "realmlp_fe"], ["xgb_m1", "realmlp_pub"], ["xgb_m1", "realmlp_pub", "realmlp_fe"]]:
    if all(c in OOF for c in combo):
        auc, w, pt = stack(combo)
        STACKS[" + ".join(combo)] = dict(cv_auc=auc, weights=w)
        TEST["stack:" + " + ".join(combo)] = pt
        print(f"stack {' + '.join(combo):40s} CV AUC {auc:.6f}  weights {w}")
""")

md("## 8. Save submissions and results")
code("""
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)

if SMOKE:
    OUT = OUT / "smoke"; OUT.mkdir(exist_ok=True)
main = "realmlp_fe" if "realmlp_fe" in TEST else "realmlp_pub"
write_sub(TEST[main], "submission.csv")
write_sub(TEST[main], "Final_Model_2_submission.csv")
best_stack = max(STACKS, key=lambda k: STACKS[k]["cv_auc"]) if STACKS else None
if best_stack:
    write_sub(TEST["stack:" + best_stack], "Final_Model_2_stack_submission.csv")
    print("best stack:", best_stack, round(STACKS[best_stack]["cv_auc"], 6))

summary = dict(model="Final Model 2 - RealMLP", torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0),
               realmlp_params=REALMLP, teacher_auc=TEACHER, results=RESULTS, correlations=CORR, stacks=STACKS,
               best_stack=best_stack, m1_cv=0.961107, m1_lb=0.96084,
               oof_pred_hist=np.histogram(OOF[main], bins=40, range=(0, 1))[0].tolist(),
               total_seconds=round(time.time() - T_START, 1))
json.dump(summary, open(OUT / "results_m2.json", "w"), indent=1, default=str)
print("total runtime", round((time.time() - T_START) / 60, 1), "min")
pd.DataFrame({k: {"OOF AUC": v["oof_auc"]} for k, v in RESULTS.items()}).T.round(6)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_2_RealMLP.ipynb"))
print("written")
