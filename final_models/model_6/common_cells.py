"""Shared notebook text for Model 6B/6C. Provides head(title, intro) and COMMON (code cell text)."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "model_5/stage_b/build_notebook.py"


def head(title, intro):
    s = SRC.read_text(encoding="utf-8")
    s = s[:s.index('md("## 4. Features, pseudo-labels, runner")')]
    i = s.index('md("""\n# Final Model 5B'); j = s.index('code("""\nimport os, subprocess')
    s = s[:i] + f'md("""\n# {title}\n\n{intro}\n""")\n\n' + s[j:]
    s = s.replace("Builds Final_Model_5B_Members.ipynb", "Builds a Model 6 notebook")
    # the head ends with the end of the pytabkit-import/route-feature cells; builder helpers (nbf, md, code) are defined in it
    return s


COMMON = r'''
import gc, traceback
OOF, TEST, RESULTS = {}, {}, {}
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
FOLDS10 = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(NTR), y))
RESFILE = "results.json"

def dump_results(extra=None):
    json.dump(dict(results=RESULTS, extra=extra or {}, total_seconds=round(time.time() - T_START, 1)),
              open(OUT / RESFILE, "w"), indent=1, default=str)

def run_cv(name, fit_fn, X, folds=None, te_flag=True, extra=None, only_fold=None):
    """fit_fn(Xa, ya, Xb, yb) -> predict(X). Saves vectors immediately; never crashes the notebook.
    only_fold=k: screen on that fold only, nothing is saved as a member; returns (auc, seconds) or None."""
    try:
        folds = folds or FOLDS10
        Xtr, Xte = X.iloc[:NTR], X.iloc[NTR:]
        oof, tst, t0, fl = np.zeros(NTR), np.zeros(len(Xte)), time.time(), []
        for k, (a, b) in enumerate(folds):
            if only_fold is not None and k != only_fold:
                continue
            tf = time.time()
            Xa, Xb, Xt = Xtr.iloc[a], Xtr.iloc[b], Xte
            if te_flag:
                Xa, (Xb, Xt) = add_te(Xa, y[a], [Xb, Xt])
            if extra is not None:
                Xa, (Xb, Xt) = extra(Xa, y[a], [Xb, Xt])
            predict = fit_fn(Xa, y[a], Xb, y[b])
            oof[b] = predict(Xb)
            if only_fold is None:
                tst += predict(Xt) / len(folds)
            fl.append(dict(fold=k, auc=float(roc_auc_score(y[b], oof[b])), seconds=round(time.time() - tf, 1)))
            print(f"  {name} fold {k}: {fl[-1]['auc']:.6f} ({fl[-1]['seconds']}s)", flush=True)
            del predict, Xa; gc.collect()
        if only_fold is not None:
            RESULTS[f"screen_{name}"] = dict(auc=fl[0]["auc"], seconds=fl[0]["seconds"], fold=only_fold); dump_results()
            return fl[0]["auc"], fl[0]["seconds"]
        OOF[name], TEST[name] = oof, tst
        RESULTS[name] = dict(oof_auc=float(roc_auc_score(y, oof)), folds=fl, seconds=round(time.time() - t0, 1), k=len(folds),
                             fold_auc_std=float(np.std([f["auc"] for f in fl])))
        np.save(OUT / f"oof_{name}.npy", oof.astype(np.float32)); np.save(OUT / f"test_{name}.npy", tst.astype(np.float32))
        print(f"{name}: OOF AUC {RESULTS[name]['oof_auc']:.6f} ({RESULTS[name]['seconds']}s)", flush=True)
        dump_results()
    except Exception:
        (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return None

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
def fit_nn(seed=42, n_epochs=6, cats=None):
    def fit(Xa, ya, Xb, yb):
        m = RealMLP_TD_Classifier(**{**REALMLP, "n_epochs": n_epochs}, device=DEVICE, random_state=seed,
                                  val_metric_name="1-auc_ovr", verbosity=0)
        m.fit(Xa, ya, X_val=Xb, y_val=yb, cat_col_names=cats if cats is not None else nn_cats)
        return lambda X: m.predict_proba(X)[:, 1]
    return fit
def cat_str(X):
    X = X.copy(); X[CATS] = X[CATS].astype(str); return X
def fit_cat(Xa, ya, Xb, yb):
    Xa, Xb = cat_str(Xa), cat_str(Xb)
    m = CatBoostClassifier(iterations=N_EST, learning_rate=0.05, depth=8, l2_leaf_reg=3.0, border_count=254, task_type="GPU",
                           eval_metric="Logloss", early_stopping_rounds=ES, random_seed=42, cat_features=CATS, verbose=0,
                           allow_writing_files=False)
    m.fit(Xa, ya, eval_set=(Xb, yb))
    return lambda X: m.predict_proba(cat_str(X))[:, 1]
'''
