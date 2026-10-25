"""Builds Final_Model_18B_AucDirect.ipynb (CPU only, 0 GPU hours).
Idea (S6E9 2nd place): the LR stack minimises log-loss, but the metric is AUC. Start from the LR weights and
climb a smooth AUC (sigmoid of pairwise score gaps, computed with FFT histograms so all 560k x 560k pairs count).
Judged on the same 3 meta-fold seeds (7/11/23) as Models 12/13B. Members: Model 11 matrix without stack-of-stack columns.
Run: python build_aucdirect.py  ->  cd kaggle_push_18b && kaggle kernels push -p ."""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 18B - AUC-direct stack (CPU)
LR stack on the Model 11 members (no stack-of-stack columns), then the weights are refined by gradient ascent on a
smooth pairwise AUC. Every choice is scored on 3 meta-fold seeds.
""")
code(r'''
import os, glob, json, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from scipy.signal import fftconvolve
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")
def tick(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
def one(pat):
    h = glob.glob(f"/kaggle/input/**/{pat}", recursive=True); assert h, pat; return h[0]
COMP = str(Path(one("sample_submission.csv")).parent)
tr = pd.read_csv(f"{COMP}/train.csv", usecols=["id", "satisfaction"]); sample = pd.read_csv(f"{COMP}/sample_submission.csv")
y = tr["satisfaction"].astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "satisfied"]).astype(int).values
assert 0.3 < y.mean() < 0.6
NTR, NTE = len(y), len(sample)
Z = np.load(one("members_oof_m11.npy")).astype(np.float32); ZT = np.load(one("members_test_m11.npy")).astype(np.float32)
NAMES = json.load(open(one("members_names_m11.json")))
assert Z.shape == (NTR, len(NAMES)) and ZT.shape == (NTE, len(NAMES))
COLS = [i for i, n in enumerate(NAMES) if "stack" not in n]
Z = np.ascontiguousarray(Z[:, COLS]); ZT = np.ascontiguousarray(ZT[:, COLS])
MU, SD = Z.mean(0), Z.std(0) + 1e-6
Z = (Z - MU) / SD; ZT = (ZT - MU) / SD          # standardised so weight steps are comparable across members
RES = {"n_members": len(COLS)}
tick(f"{len(COLS)} members (stack-of-stack columns dropped)")
SPLITS = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(NTR), y)) for s in [7, 11, 23]}
''')

md("## 1. Tools: LR fit and smooth-AUC gradient (FFT histograms)")
code(r'''
def fit_lr(X, yy, C):
    m = LogisticRegression(C=C, max_iter=4000, tol=1e-8, solver="lbfgs")
    m.fit(X, yy); return m.coef_.ravel().astype(np.float64), float(m.intercept_[0])

def sauc_grad(s, yy, tau, B=16384):
    """smooth AUC = mean over (pos, neg) pairs of sigmoid((s_pos - s_neg) / tau), and its gradient w.r.t. each score."""
    lo, hi = float(s.min()), float(s.max()); h = (hi - lo) / (B - 1)
    idx = np.clip(np.rint((s - lo) / h).astype(np.int64), 0, B - 1)
    pos = yy == 1; P = float(pos.sum()); N = float(len(yy) - P)
    Hp = np.bincount(idx[pos], minlength=B).astype(np.float64); Hn = np.bincount(idx[~pos], minlength=B).astype(np.float64)
    d = np.clip(np.arange(-(B - 1), B) * h / tau, -60, 60)
    sg = 1.0 / (1.0 + np.exp(-d)); k1 = sg * (1 - sg) / tau
    Gn = fftconvolve(Hn, k1)[B - 1: 2 * B - 1]; Gp = fftconvolve(Hp, k1)[B - 1: 2 * B - 1]
    val = float(Hp @ fftconvolve(Hn, sg)[B - 1: 2 * B - 1]) / (P * N)
    g = np.where(pos, Gn[idx], -Gp[idx]) / (P * N)
    return val, g

CHECK = [0, 25, 50, 100, 200, 400]
def refine(X, yy, w0, tau_rel, eta, Xv=None, iters=max(CHECK)):
    """normalised gradient ascent on the sphere |w| = |w0| (AUC ignores scale). Returns weights at each checkpoint."""
    w = w0.copy(); R = np.linalg.norm(w0); outs = {}
    for it in range(iters + 1):
        if it in CHECK: outs[it] = w.copy()
        if it == iters: break
        s = X @ w.astype(np.float32)
        tau = tau_rel * float(s.std())
        _, g = sauc_grad(s.astype(np.float64), yy, tau)
        gw = (X.T @ g.astype(np.float32)).astype(np.float64)
        gw -= (gw @ w) / (w @ w) * w                    # tangent to the sphere
        w = w + eta * R * gw / (np.linalg.norm(gw) + 1e-30)
        w *= R / np.linalg.norm(w)
    return outs
CONFIGS = {"tau0.10_eta0.001": (0.10, 0.001), "tau0.03_eta0.001": (0.03, 0.001), "tau0.10_eta0.003": (0.10, 0.003)}
''')

md("## 2. Pick C for the LR start (seed 7), then 3 seeds: LR vs AUC-direct")
code(r'''
CV = {}
try:
    best_c, best_v = None, -1
    for C in [0.001, 0.003, 0.01]:
        o = np.zeros(NTR)
        for a, b in SPLITS[7]:
            w, b0 = fit_lr(Z[a], y[a], C); o[b] = Z[b] @ w
        v = float(roc_auc_score(y, o)); RES[f"lr_seed7_C{C}"] = v; tick(f"LR C={C}: seed-7 nested AUC {v:.6f}")
        if v > best_v: best_c, best_v = C, v
    RES["C"] = best_c
except Exception:
    (OUT / "error_lr_grid.txt").write_text(traceback.format_exc()); print(traceback.format_exc()); best_c = 0.003

OOF = {}
for seed in [7, 11, 23]:
    o_lr = np.zeros(NTR); o_ad = {(k, it): np.zeros(NTR) for k in CONFIGS for it in CHECK}
    for f, (a, b) in enumerate(SPLITS[seed]):
        try:
            w0, _ = fit_lr(Z[a], y[a], best_c); o_lr[b] = Z[b] @ w0
            for k, (tr_, eta) in CONFIGS.items():
                ws = refine(Z[a], y[a], w0, tr_, eta)
                for it, w in ws.items(): o_ad[(k, it)][b] = Z[b] @ w
            tick(f"seed {seed} fold {f} done")
        except Exception:
            (OUT / f"error_seed{seed}_f{f}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
    CV[("lr", seed)] = float(roc_auc_score(y, o_lr))
    for key, o in o_ad.items(): CV[(key, seed)] = float(roc_auc_score(y, o))
    if seed == 7: OOF["lr"] = o_lr; OOF.update({f"{k}_it{it}": o for (k, it), o in o_ad.items()})
    tick(f"seed {seed}: LR {CV[('lr', seed)]:.6f} | best AUC-direct " +
         f"{max(v for kk, v in CV.items() if kk[1] == seed and kk[0] != 'lr'):.6f}")
    json.dump({str(k): v for k, v in CV.items()}, open(OUT / "cv_m18b.json", "w"), indent=1)

TAB = {}
for key in ["lr"] + [(k, it) for k in CONFIGS for it in CHECK]:
    vals = [CV.get((key, s)) for s in [7, 11, 23]]
    if None in vals: continue
    TAB[key if key == "lr" else f"{key[0]}_it{key[1]}"] = dict(mean=float(np.mean(vals)), seeds=vals, up_vs_lr=int(sum(v > CV[("lr", s)] for v, s in zip(vals, [7, 11, 23]))))
RES["table"] = TAB
print(pd.DataFrame(TAB).T.sort_values("mean", ascending=False).to_string())
json.dump(RES, open(OUT / "results_m18b.json", "w"), indent=1, default=str)
''')

md("## 3. Full fits and submissions")
code(r'''
try:
    lr_mean = TAB["lr"]["mean"]
    cand = {k: v for k, v in TAB.items() if k != "lr" and v["up_vs_lr"] == 3}
    best = max(cand, key=lambda k: cand[k]["mean"]) if cand else None
    RES["best"] = best; RES["best_gain"] = (cand[best]["mean"] - lr_mean) if best else 0.0
    w0, b0 = fit_lr(Z, y, best_c)
    files = {"lr": ZT @ w0}
    if best:
        cfg, it = best.rsplit("_it", 1); tr_, eta = CONFIGS[cfg]
        ws = refine(Z, y, w0, tr_, eta, iters=int(it)); files["aucdirect"] = ZT @ ws[int(it)]
    summary = []
    for i, (k, t) in enumerate(files.items()):
        sub = sample[["id"]].copy(); sub["satisfaction"] = 1 / (1 + np.exp(-(t + b0))); fn = f"submission_18b_{k}.csv"
        sub.to_csv(OUT / fn, index=False); np.save(OUT / f"test_stack18b_{k}.npy", t.astype(np.float32))
        summary.append(dict(file=fn, cv=TAB["lr"]["mean"] if k == "lr" else cand[best]["mean"]))
    np.save(OUT / "oof_stack18b_lr_seed7.npy", OOF["lr"].astype(np.float32))
    if best: np.save(OUT / "oof_stack18b_aucdirect_seed7.npy", OOF[best].astype(np.float32))
    RES["submissions"] = summary
except Exception:
    (OUT / "error_final.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
RES["total_minutes"] = round((time.time() - T0) / 60, 1)
json.dump(RES, open(OUT / "results_m18b.json", "w"), indent=1, default=str)
print(json.dumps({k: RES.get(k) for k in ["C", "best", "best_gain", "submissions", "total_minutes"]}, indent=1, default=str))
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push_18b").mkdir(exist_ok=True)
nbf.write(nb, HERE / "kaggle_push_18b" / "Final_Model_18B_AucDirect.ipynb"); nbf.write(nb, HERE / "Final_Model_18B_AucDirect.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-18b-aucdirect", "title": "S6E10 Final Model 18B AucDirect",
        "code_file": "Final_Model_18B_AucDirect.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_internet": False, "competition_sources": ["playground-series-s6e10"], "dataset_sources": [],
        "kernel_sources": ["mitanshkanani/s6e10-final-model-11-megastack"]}
(HERE / "kaggle_push_18b" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
