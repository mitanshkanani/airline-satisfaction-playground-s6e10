"""Builds Final_Model_5B_Members.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 5B — pseudo-label students and fold-seed RealMLP/XGB members

New members for the stack: (B1) XGB and RealMLP trained on train + confidently pseudo-labelled test rows (labels from the Model 4 stack),
(B2) our RealMLP-B and tuned XGB retrained on other fold splits (seeds 33, 2026). Same features and teachers as Models 1-3.
All out-of-fold predictions are still out-of-fold for every row; the stack is scored on folds seed 42 in Stage C.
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



md("## 4. Features, pseudo-labels, runner")
code("""
import gc, traceback
OOF, TEST, RESULTS = {}, {}, {}
# use exactly the teacher features saved by Model 3 (identical to every earlier member), if present
og_f = glob.glob("/kaggle/input/**/og_features.npy", recursive=True)
if og_f:
    OGS = np.load(og_f[0]); assert OGS.shape == (len(full), 2)
    OG["og_xgb"], OG["og_realmlp"] = OGS[:, 0], OGS[:, 1]
    print("teacher features loaded from Model 3 file")

def tree_frame():
    X = base_frame(route=True, teachers=True)
    for c in CATS:
        X[c] = X[c].astype("category")
    return X
XT = tree_frame()
X_fe, nn_cats = nn_frame(base_frame(route=True, teachers=True))
for c in X_fe.columns:
    if X_fe[c].dtype == "float64":
        X_fe[c] = X_fe[c].astype(np.float32)

# pseudo-labels: most confident quantiles of the Model 4 stack's test predictions
# (the stack's probabilities are compressed, 0.0058..0.998, so a fixed 0.995/0.005 cut would pick no negatives)
PT = np.load(glob.glob("/kaggle/input/**/test_stack_m4.npy", recursive=True)[0]).astype(float)
assert len(PT) == len(te)
Q_LO, Q_HI = np.quantile(PT, 0.30), np.quantile(PT, 0.70)
PX_idx = np.where((PT <= Q_LO) | (PT >= Q_HI))[0]
PY = (PT[PX_idx] >= Q_HI).astype(int)
print("pseudo rows:", len(PX_idx), "of", len(PT), "| positives:", PY.mean().round(4), "| thresholds", round(Q_LO, 4), round(Q_HI, 4))
# how accurate would the same quantile rule be on TRAIN? (Model 4 stack OOF logits, saved earlier)
so = glob.glob("/kaggle/input/**/oof_stack_m4.npy", recursive=True)
PSEUDO_STATS = dict(rows=int(len(PX_idx)), pos_share=float(PY.mean()), q_lo=float(Q_LO), q_hi=float(Q_HI))
if so:
    so = np.load(so[0]).astype(float)
    lo, hi = np.quantile(so, 0.30), np.quantile(so, 0.70)
    msk = (so <= lo) | (so >= hi)
    acc = float((((so[msk] >= hi).astype(int)) == y[msk]).mean())
    PSEUDO_STATS["train_rule_accuracy"] = acc
    print("same rule on train OOF: selected", int(msk.sum()), "accuracy", round(acc, 5))

def folds_for(seed):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(NTR), y))

def dump_results():
    json.dump(dict(results=RESULTS, pseudo=PSEUDO_STATS, total_seconds=round(time.time() - T_START, 1)),
              open(OUT / "results_m5b.json", "w"), indent=1, default=str)

def run_cv(name, fit_fn, X, folds=None, pseudo=False, fold_seed=42):
    \"\"\"fit_fn(Xa, ya, Xb, yb) -> predict(X). Saves vectors immediately; never crashes the notebook.\"\"\"
    try:
        folds = folds or FOLDS
        Xtr, Xte = X.iloc[:NTR], X.iloc[NTR:]
        oof, tst, t0, fl = np.zeros(NTR), np.zeros(len(Xte)), time.time(), []
        for k, (a, b) in enumerate(folds):
            tf = time.time()
            Xa, Xb, Xt = Xtr.iloc[a], Xtr.iloc[b], Xte
            Xa, (Xb, Xt) = add_te(Xa, y[a], [Xb, Xt])
            ya = y[a]
            if pseudo:   # pseudo rows join the TRAINING part only, never the validation fold
                Xa = pd.concat([Xa, Xt.iloc[PX_idx]]); ya = np.r_[y[a], PY]
            predict = fit_fn(Xa, ya, Xb, y[b])
            oof[b] = predict(Xb); tst += predict(Xt) / 5
            fl.append(dict(fold=k, auc=float(roc_auc_score(y[b], oof[b])), seconds=round(time.time() - tf, 1)))
            print(f"  {name} fold {k}: {fl[-1]['auc']:.6f} ({fl[-1]['seconds']}s)", flush=True)
            del predict, Xa; gc.collect()
        OOF[name], TEST[name] = oof, tst
        RESULTS[name] = dict(oof_auc=float(roc_auc_score(y, oof)), folds=fl, seconds=round(time.time() - t0, 1), pseudo=pseudo,
                             fold_seed=fold_seed, fold_auc_std=float(np.std([f["auc"] for f in fl])))
        np.save(OUT / f"oof_{name}.npy", oof.astype(np.float32)); np.save(OUT / f"test_{name}.npy", tst.astype(np.float32))
        print(f"{name}: OOF AUC {RESULTS[name]['oof_auc']:.6f}", flush=True)
        dump_results()
    except Exception:
        (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
""")

md("## 5. Fit functions")
code("""
N_EST, ES = 20000, 400
XGB_BASE = dict(n_estimators=N_EST, learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
                reg_lambda=1.0, max_bin=256, tree_method="hist", device="cuda", eval_metric="auc", early_stopping_rounds=ES,
                enable_categorical=True, max_cat_to_onehot=1, random_state=42)
XGB_TUNED = dict(max_depth=9, min_child_weight=55, subsample=0.92, colsample_bytree=0.8, colsample_bynode=0.5,
                 reg_lambda=3.55, reg_alpha=0.012, gamma=0.26)
def fit_xgb(**over):
    def fit(Xa, ya, Xb, yb):
        m = xgb.XGBClassifier(**{**XGB_BASE, **over}).fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
        return lambda X: m.predict_proba(X)[:, 1]
    return fit
def fit_nn(seed=42, n_epochs=6):
    def fit(Xa, ya, Xb, yb):
        m = RealMLP_TD_Classifier(**{**REALMLP, "n_epochs": n_epochs}, device=DEVICE, random_state=seed,
                                  val_metric_name="1-auc_ovr", verbosity=0)
        m.fit(Xa, ya, X_val=Xb, y_val=yb, cat_col_names=nn_cats)
        return lambda X: m.predict_proba(X)[:, 1]
    return fit
""")

md("""
## 6. Members (cheap to expensive; each saved as soon as it finishes)
| name | what |
|---|---|
| `xgb_pl` | tuned XGB + pseudo-labelled test rows (B1) |
| `xgb_tuned_f33` | tuned XGB on folds seed 33 (B2) |
| `realmlp_fe_f33` | RealMLP-B on folds seed 33 (B2) |
| `realmlp_pl` | RealMLP-B + pseudo-labelled test rows (B1) |
| `realmlp_fe_f2026` | RealMLP-B on folds seed 2026 (B2) |
""")
code("""
run_cv("xgb_pl", fit_xgb(**XGB_TUNED), XT, pseudo=True)
run_cv("xgb_tuned_f33", fit_xgb(**XGB_TUNED, random_state=33), XT, folds=folds_for(33), fold_seed=33)
run_cv("realmlp_fe_f33", fit_nn(seed=33), X_fe, folds=folds_for(33), fold_seed=33)
run_cv("realmlp_pl", fit_nn(seed=42), X_fe, pseudo=True)
run_cv("realmlp_fe_f2026", fit_nn(seed=2026), X_fe, folds=folds_for(2026), fold_seed=2026)
dump_results()
print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items()}, "| total", round((time.time() - T_START) / 60, 1), "min")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_5B_Members.ipynb"))
print("written")
