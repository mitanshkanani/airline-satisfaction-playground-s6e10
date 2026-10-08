"""Builds Final_Model_7B_OgNeighbours.ipynb. Run: python build_notebook.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model_6"))
import common_cells as cc

exec(cc.head("Final Model 7B — new information: nearest ORIGINAL rows inside each route",
             "The synthetic rows were generated from the 129,880 original survey rows, and `Flight Distance` was copied from them (a route ID). "
             "Inside a route, the original row a synthetic row came from should share many exact column values with it, and its **clean label** "
             "is information no public member uses directly (the `og_*` teachers are smooth models). These features use only the original labels, "
             "never competition labels, so they need no nesting. Members: tuned XGBoost (10 folds) and RealMLP-B (5 folds) with the new features. "
             "Credits: teejmahal20 (original data), pytabkit (Holzmueller et al.), goodpjw2008 / kratosyan (route-ID and teacher ideas)."))

md("## 4. Common code (features, runner, fit functions)")
code(cc.COMMON + '\nRESFILE = "results_m7b.json"\n')

md("""
## 5. Original-row neighbour features (label-free with respect to the competition)
* `ogr_n`, `ogr_y`: original rows on the route and their smoothed satisfied rate
* `ogk1_y`, `ogk1_d`, `ogk5_y`, `ogk20_y`: labels of the nearest original rows on the route (standardised Age, log delays, 13 ratings, 4 categoricals), distance to the nearest
* `ogm_max`, `ogm_y`, `ogm_cnt`: most exactly-equal columns (of 20) with any original row on the route, mean label of the rows reaching it, how many reach it
* `ogg10_y`, `ogg_d1`: label mean of the 10 nearest original rows anywhere, distance to the nearest
""")
code(r'''
import torch
t0 = time.time()
both = pd.concat([full[FEATS], og[FEATS]], ignore_index=True)
def space(df):
    sp = pd.DataFrame({"age": df["Age"].astype(float), "dd": np.log1p(df["Departure Delay in Minutes"].fillna(0).astype(float)),
                       "ad": np.log1p(df["Arrival Delay in Minutes"].fillna(0).astype(float))})
    for c in RATINGS:
        sp[c] = df[c].astype(float)
    for c in CATS:
        sp[c] = df[c].astype(float)
    return sp
for c in CATS:
    both[c] = both[c].astype("category").cat.codes
SP = space(both); SP = (SP - SP.iloc[:len(full)].mean()) / SP.iloc[:len(full)].std()
EXACT = ["Age", "Departure Delay in Minutes", "Arrival Delay in Minutes"] + RATINGS + CATS          # 20 columns
EM = both[EXACT].fillna(-1).astype(np.int32).values
NF = len(full)
Pf = torch.tensor(SP.values[:NF], dtype=torch.float32, device="cuda"); Po = torch.tensor(SP.values[NF:], dtype=torch.float32, device="cuda")
Mf = torch.tensor(EM[:NF], device="cuda"); Mo = torch.tensor(EM[NF:], device="cuda")
Yo = torch.tensor(og[TARGET].values, dtype=torch.float32, device="cuda")
PRIOR = float(og[TARGET].mean())
OGK_NAMES = ["ogr_n", "ogr_y", "ogk1_y", "ogk1_d", "ogk5_y", "ogk20_y", "ogm_max", "ogm_y", "ogm_cnt", "ogg10_y", "ogg_d1"]
F = np.zeros((NF, len(OGK_NAMES)), np.float32)
try:
    g_o = pd.Series(np.arange(len(og))).groupby(og[FD].values).indices
    g_q = pd.Series(np.arange(NF)).groupby(full[FD].values).indices
    no_route = 0
    for r, qi in g_q.items():
        ti = g_o.get(r)
        if ti is None:
            no_route += len(qi); F[qi, 0] = 0; F[qi, 1] = PRIOR; F[qi, 2:9] = np.nan; continue
        ti_t = torch.as_tensor(ti, device="cuda"); T, TM, TY = Po[ti_t], Mo[ti_t], Yo[ti_t]
        F[qi, 0] = len(ti); F[qi, 1] = (float(TY.sum()) + 5 * PRIOR) / (len(ti) + 5)
        for s in range(0, len(qi), 2048):
            part = qi[s:s + 2048]; pt = torch.as_tensor(part, device="cuda")
            d = torch.cdist(Pf[pt], T); k = min(20, T.shape[0]); v, ind = d.topk(k, dim=1, largest=False); lab = TY[ind]
            eq = (Mf[pt][:, None, :] == TM[None, :, :]).sum(-1)
            mx = eq.max(1).values; at = (eq == mx[:, None]).float()
            F[part, 2:9] = torch.stack([lab[:, 0], v[:, 0], lab[:, :min(5, k)].mean(1), lab.mean(1), mx.float(),
                                        (at * TY[None, :]).sum(1) / at.sum(1), at.sum(1)], 1).cpu().numpy()
    for s in range(0, NF, 2048):
        d = torch.cdist(Pf[s:s + 2048], Po); v, ind = d.topk(10, dim=1, largest=False)
        F[s:s + 2048, 9] = Yo[ind].mean(1).cpu().numpy(); F[s:s + 2048, 10] = v[:, 0].cpu().numpy()
    OGK = pd.DataFrame(F, columns=OGK_NAMES)
    OGK = OGK.fillna(OGK.median())
    print(f"original-neighbour features in {time.time() - t0:.0f}s | rows without an original row on their route: {no_route}")
    DIAG = {c: float(roc_auc_score(y, OGK[c].values[:NTR])) for c in OGK_NAMES}
    DIAG.update({f"teacher_{c}": float(roc_auc_score(y, OG[c].values[:NTR])) for c in OG.columns})
    print("single-feature AUC on train (AUC<0.5 means inverse):", {k: round(v, 5) for k, v in DIAG.items()})
    MATCH = OGK["ogm_max"].values[:NTR].astype(int)
    MTAB = pd.DataFrame({"m": MATCH, "y": y}).groupby("m")["y"].agg(["size", "mean"])
    print("rows by max exact-equal columns with an original row on the route (of 20), and their satisfied rate:")
    print(MTAB.tail(12).to_string())
    RESULTS["diagnostics"] = dict(single_auc=DIAG, match_table={int(k): [int(v["size"]), float(v["mean"])] for k, v in MTAB.iterrows()},
                                  seconds=round(time.time() - t0, 1), no_route=int(no_route))
    dump_results()
except Exception:
    (OUT / "error_ogk_features.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
del Pf, Po, Mf, Mo; torch.cuda.empty_cache()
''')

md("""
## 6. Members with the new features
Fold-0 check first (tuned XGB, 10 folds): with the features vs our existing `xgb_tuned_k10` OOF on the same fold. Then full members.
""")
code(r'''
XT2 = pd.concat([XT, OGK], axis=1)
X_fe2 = pd.concat([X_fe, OGK.astype(np.float32)], axis=1)
try:
    base = np.load(glob.glob("/kaggle/input/**/oof_xgb_tuned_k10.npy", recursive=True)[0])
    b0 = FOLDS10[0][1]; base_f0 = float(roc_auc_score(y[b0], base[b0]))
except Exception:
    base_f0 = None
run_cv("xgb_ogknn_k10", fit_xgb(**XGB_TUNED), XT2)
if "xgb_ogknn_k10" in RESULTS:
    RESULTS["xgb_ogknn_k10"]["fold0_vs_base"] = dict(new=RESULTS["xgb_ogknn_k10"]["folds"][0]["auc"], base_xgb_tuned_k10=base_f0)
    print("fold 0: new", round(RESULTS["xgb_ogknn_k10"]["folds"][0]["auc"], 6), "| base xgb_tuned_k10", base_f0)
    dump_results()
run_cv("realmlp_ogknn", fit_nn(seed=0), X_fe2, folds=FOLDS)
dump_results()
print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items() if "oof_auc" in v}, "| total", round((time.time() - T_START) / 60, 1), "min")
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("kaggle_push"); out.mkdir(exist_ok=True)
nbf.write(nb, out / "Final_Model_7B_OgNeighbours.ipynb")
nbf.write(nb, Path(__file__).with_name("Final_Model_7B_OgNeighbours.ipynb"))
print("written")
