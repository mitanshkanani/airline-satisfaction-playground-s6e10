"""Builds Final_Model_6C_TabM.ipynb. Run: python build_notebook.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common_cells as cc

exec(cc.head("Final Model 6C — new deep-learning families: TabM, TabR and retrieval (kNN) features",
             "Members that learn differently from GBDTs and RealMLP, all on 10 folds (`StratifiedKFold(10, shuffle=True, random_state=42)`): "
             "an XGBoost with in-route nearest-neighbour label features (no leaks: neighbours come from the fold's training rows, inner 5-fold for training rows), "
             "**TabM** (Gorishniy et al., ICLR 2025, parameter-efficient ensemble of MLPs, via pytabkit) and optionally **TabR** (retrieval-augmented network). "
             "Credits: pytabkit (Holzmueller et al.), TabM and TabR authors, goodpjw2008 (features/teacher ideas), teejmahal20 (original data)."))

md("## 4. Common code (features, 10-fold runner, fit functions)")
code(cc.COMMON + '\nRESFILE = "results_m6c.json"\n')

md("""
## 5. Retrieval features: in-route k nearest labelled neighbours
Space: Age, log1p delays, 13 ratings, Class / Type of Travel / Customer Type codes, standardised. Neighbours are searched **within the same Flight Distance (route)**;
routes with fewer than 30 labelled rows use a random 60k global pool. Features: label mean of the 5 / 20 / 100 nearest, and the distance to the nearest.
""")
code("""
import torch
sp = pd.DataFrame({"age": full["Age"].astype(float), "dd": np.log1p(full["Departure Delay in Minutes"].fillna(0).astype(float)),
                   "ad": np.log1p(full["Arrival Delay in Minutes"].fillna(0).astype(float))})
for c in RATINGS:
    sp[c] = full[c].astype(float)
for c in ["Class", "Type of Travel", "Customer Type"]:
    sp[c] = full[c].astype("category").cat.codes.astype(float)
sp = (sp - sp.mean()) / sp.std()
P_all = torch.tensor(sp.values, dtype=torch.float32, device="cuda")
R_all = full[FD].values
KS = (5, 20, 100); KNN_NAMES = ["knn5", "knn20", "knn100", "knn_d1"]

def knn_feats(idx_tr, ytr, idx_q, min_route=30, pool_n=60000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((len(idx_q), len(KS) + 1), np.float32)
    gtr = pd.Series(np.arange(len(idx_tr))).groupby(R_all[idx_tr]).indices
    gq = pd.Series(np.arange(len(idx_q))).groupby(R_all[idx_q]).indices
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device="cuda")
    Ptr = P_all[torch.as_tensor(idx_tr, device="cuda")]; Pq = P_all[torch.as_tensor(idx_q, device="cuda")]
    def do(qpos, tpos):
        d = torch.cdist(Pq[qpos], Ptr[tpos])
        k = min(max(KS), d.shape[1]); v, ind = d.topk(k, dim=1, largest=False)
        lab = ytr_t[tpos][ind]
        return torch.stack([lab[:, :min(kk, k)].mean(1) for kk in KS] + [v[:, 0]], 1).cpu().numpy()
    small = []
    for r, qi in gq.items():
        ti = gtr.get(r)
        if ti is None or len(ti) < min_route:
            small.append(qi); continue
        ti_t = torch.as_tensor(ti, device="cuda")
        for s in range(0, len(qi), 4096):
            part = qi[s:s + 4096]; out[part] = do(torch.as_tensor(part, device="cuda"), ti_t)
    if small:
        qi = np.concatenate(small); pool_t = torch.as_tensor(rng.choice(len(idx_tr), min(pool_n, len(idx_tr)), replace=False), device="cuda")
        for s in range(0, len(qi), 4096):
            part = qi[s:s + 4096]; out[part] = do(torch.as_tensor(part, device="cuda"), pool_t)
    return out

def add_knn(Xa, ya, others, seed=0):
    Xa, others = Xa.copy(), [o.copy() for o in others]
    ia = Xa.index.values
    f = np.zeros((len(ia), len(KNN_NAMES)), np.float32)
    for i, j in KFold(5, shuffle=True, random_state=seed).split(ia):
        f[j] = knn_feats(ia[i], ya[i], ia[j])
    for c, nme in enumerate(KNN_NAMES):
        Xa[nme] = f[:, c]
    for o in others:
        g = knn_feats(ia, ya, o.index.values)
        for c, nme in enumerate(KNN_NAMES):
            o[nme] = g[:, c]
    return Xa, others

# quick sanity: kNN label mean should be informative on its own
try:
    ia = np.arange(NTR)[FOLDS10[0][0]]; ib = np.arange(NTR)[FOLDS10[0][1]][:20000]
    g = knn_feats(ia, y[ia], ib)
    print("kNN sanity AUC (knn20, 20k val rows):", round(roc_auc_score(y[ib], g[:, 1]), 5))
except Exception:
    (OUT / "error_knn_sanity.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
run_cv("xgb_knn_k10", fit_xgb(**XGB_TUNED), XT, extra=add_knn)
""")

md("## 6. TabM (fold-0 screen, then 10-fold members)")
code("""
import inspect
try:
    try:
        from pytabkit import TabM_D_Classifier
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "pytabkit"], check=False)
        from pytabkit import TabM_D_Classifier
    (OUT / "tabm_signature.txt").write_text(str(inspect.signature(TabM_D_Classifier.__init__)))
    def fit_tabm(seed=0, n_epochs=None):
        def fit(Xa, ya, Xb, yb):
            kw = dict(device="cuda", random_state=seed, verbosity=0, val_metric_name="1-auc_ovr")
            if n_epochs:
                kw["n_epochs"] = n_epochs
            try:
                m = TabM_D_Classifier(**kw)
            except TypeError:                       # API differs: fall back to the bare defaults (plan section 5.1)
                m = TabM_D_Classifier(device="cuda", random_state=seed)
            m.fit(Xa, ya, X_val=Xb, y_val=yb, cat_col_names=nn_cats)
            return lambda X: m.predict_proba(X)[:, 1]
        return fit
    scr = {}
    for ne in (8, 16):
        r = run_cv(f"tabm_e{ne}", fit_tabm(n_epochs=ne), X_fe, only_fold=0)
        if r:
            scr[ne] = r
    print("TabM fold-0 screen (auc, seconds):", scr)
    if scr:
        best_ne = max(scr, key=lambda n: scr[n][0])
        run_cv("tabm_fe_k10_s0", fit_tabm(seed=0, n_epochs=best_ne), X_fe)
        if "tabm_fe_k10_s0" in RESULTS and RESULTS["tabm_fe_k10_s0"]["seconds"] < 70 * 60:
            run_cv("tabm_fe_k10_s1", fit_tabm(seed=1, n_epochs=best_ne), X_fe)
except Exception:
    (OUT / "error_tabm.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
""")

md("## 7. TabR (optional; only runs fully if the fold-0 screen is good and fast)")
code("""
try:
    from pytabkit import TabR_S_D_Classifier
    def fit_tabr(seed=0):
        def fit(Xa, ya, Xb, yb):
            sel = np.random.default_rng(seed).choice(len(Xa), min(200000, len(Xa)), replace=False)   # retrieval memory grows with rows
            m = TabR_S_D_Classifier(device="cuda", random_state=seed, verbosity=0, val_metric_name="1-auc_ovr")
            m.fit(Xa.iloc[sel], ya[sel], X_val=Xb, y_val=yb, cat_col_names=nn_cats)
            return lambda X: m.predict_proba(X)[:, 1]
        return fit
    r = run_cv("tabr_screen", fit_tabr(), X_fe, only_fold=0)
    print("TabR fold-0 screen:", r)
    if r and r[0] >= 0.9605 and r[1] < 900:
        run_cv("tabr_fe_k10", fit_tabr(), X_fe)
except Exception:
    (OUT / "error_tabr.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
dump_results()
print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items() if "oof_auc" in v}, "| total", round((time.time() - T_START) / 60, 1), "min")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_6C_TabM.ipynb"))
print("written")
