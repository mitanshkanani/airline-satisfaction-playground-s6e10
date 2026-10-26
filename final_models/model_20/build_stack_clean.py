"""Builds Final_Model_20B_CleanStack.ipynb (CPU only, 0 GPU hours).
Idea: ~3.5% of train labels look like random flips. The LR stacker treats them as truth, and log-loss gives the
confidently-wrong rows the largest gradients. Here, inside each meta fold, the LR is fitted on the training part,
rows whose label strongly disagrees with that fit are dropped / down-weighted / soft-labelled, the LR is refitted,
and the held-out meta fold is scored with its ORIGINAL labels (never cleaned). 3 meta seeds (7/11/23) as Models 12/13B/18B.
Run: python build_stack_clean.py  ->  cd kaggle_push_20b && kaggle kernels push -p ."""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 20B - noise-cleaned LR stack (CPU)
Inside each meta fold: LR on the training part -> find confidently-wrong rows -> refit without / with less weight /
with soft labels -> score the held-out fold with its original labels. 3 meta seeds.
""")
code(r'''
import os, glob, json, time, traceback, warnings, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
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
Z = (Z - MU) / SD; ZT = (ZT - MU) / SD
C = float(os.environ.get("M20_C", "0.01"))       # best C of the 18B grid (0.001/0.003/0.01)
SEEDS = [7, 11, 23]
RES = {"n_members": len(COLS), "C": C}
tick(f"{len(COLS)} members, C={C}")
''')

md("## 1. Variants")
code(r'''
def fit(X, yy, w=None):
    m = LogisticRegression(C=C, max_iter=3000, tol=1e-6, solver="lbfgs")
    m.fit(X, yy, sample_weight=w); return m
def fit_soft(X, q):
    """soft labels q in [0,1]: each row twice (label 1 weight q, label 0 weight 1-q)."""
    n = len(q)
    return fit(np.concatenate([X, X]), np.concatenate([np.ones(n, int), np.zeros(n, int)]), np.concatenate([q, 1 - q]))
# err = |y - p_in| from the LR fitted on the same training part (the held-out fold is never involved)
VARIANTS = {
    "drop_0.95": lambda X, yy, p, e: fit(X[e < 0.95], yy[e < 0.95]),
    "drop_0.90": lambda X, yy, p, e: fit(X[e < 0.90], yy[e < 0.90]),
    "drop_0.80": lambda X, yy, p, e: fit(X[e < 0.80], yy[e < 0.80]),
    "weight_1-e2": lambda X, yy, p, e: fit(X, yy, 1.0 - e ** 2),
    "soft_0.2": lambda X, yy, p, e: fit_soft(X, 0.8 * yy + 0.2 * p),
    "soft_0.5": lambda X, yy, p, e: fit_soft(X, 0.5 * yy + 0.5 * p),
}
''')

md("## 2. Nested CV on 3 meta seeds")
code(r'''
CV = {}; OOF7 = {}
for seed in SEEDS:
    o = {k: np.zeros(NTR) for k in ["lr"] + list(VARIANTS)}
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(NTR), y)):
        try:
            Xa, ya = Z[a], y[a]
            m0 = fit(Xa, ya); o["lr"][b] = m0.decision_function(Z[b])
            p = m0.predict_proba(Xa)[:, 1]; e = np.abs(ya - p)
            if seed == SEEDS[0] and f == 0:
                RES["share_err_gt"] = {t: float((e > t).mean()) for t in [0.8, 0.9, 0.95]}
            for k, fn in VARIANTS.items():
                try:
                    o[k][b] = fn(Xa, ya, p, e).decision_function(Z[b])
                except Exception:
                    (OUT / f"error_{k}_s{seed}_f{f}.txt").write_text(traceback.format_exc()); print(traceback.format_exc()[-1500:])
            gc.collect()
            tick(f"seed {seed} fold {f}: lr {roc_auc_score(y[b], o['lr'][b]):.6f} " +
                 " ".join(f"{k} {roc_auc_score(y[b], o[k][b]) - roc_auc_score(y[b], o['lr'][b]):+.6f}" for k in VARIANTS))
        except Exception:
            (OUT / f"error_s{seed}_f{f}.txt").write_text(traceback.format_exc()); print(traceback.format_exc()[-1500:])
    for k, v in o.items(): CV[(k, seed)] = float(roc_auc_score(y, v))
    if seed == SEEDS[0]: OOF7 = o
    tick(f"seed {seed}: " + " ".join(f"{k} {CV[(k, seed)]:.6f}" for k in o))
    json.dump({str(k): v for k, v in CV.items()}, open(OUT / "cv_m20b.json", "w"), indent=1)
TAB = {}
for k in ["lr"] + list(VARIANTS):
    vals = [CV.get((k, s)) for s in SEEDS]
    if None in vals: continue
    TAB[k] = dict(mean=float(np.mean(vals)), delta=float(np.mean(vals) - np.mean([CV[("lr", s)] for s in SEEDS])), seeds=vals,
                  up_vs_lr=int(sum(v > CV[("lr", s)] for v, s in zip(vals, SEEDS))))
RES["table"] = TAB
print(pd.DataFrame(TAB).T.sort_values("mean", ascending=False).to_string())
json.dump(RES, open(OUT / "results_m20b.json", "w"), indent=1, default=str)
''')

md("## 3. Full fits and submissions (plain LR + best variant if it wins on all 3 seeds)")
code(r'''
try:
    cand = {k: v for k, v in TAB.items() if k != "lr" and v["up_vs_lr"] == 3 and v["delta"] > 0}
    best = max(cand, key=lambda k: cand[k]["mean"]) if cand else max((k for k in TAB if k != "lr"), key=lambda k: TAB[k]["mean"])
    RES["best"] = best; RES["best_wins_all_seeds"] = best in cand
    m0 = fit(Z, y); p = m0.predict_proba(Z)[:, 1]; e = np.abs(y - p)
    files = {"lr": m0.decision_function(ZT), best: VARIANTS[best](Z, y, p, e).decision_function(ZT)}
    summary = []
    for k, t in files.items():
        fn = f"submission_20b_{k}.csv"; sub = sample[["id"]].copy(); sub["satisfaction"] = 1 / (1 + np.exp(-t))
        sub.to_csv(OUT / fn, index=False); np.save(OUT / f"test_stack20b_{k}.npy", t.astype(np.float32))
        summary.append(dict(file=fn, cv_mean=TAB[k]["mean"], delta=TAB[k].get("delta", 0.0)))
    for k in ["lr", best]: np.save(OUT / f"oof_stack20b_{k}_seed7.npy", OOF7[k].astype(np.float32))
    RES["submissions"] = summary
except Exception:
    (OUT / "error_final.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
RES["total_minutes"] = round((time.time() - T0) / 60, 1)
json.dump(RES, open(OUT / "results_m20b.json", "w"), indent=1, default=str)
print(json.dumps({k: RES.get(k) for k in ["C", "share_err_gt", "best", "best_wins_all_seeds", "submissions", "total_minutes"]}, indent=1, default=str))
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push_20b").mkdir(parents=True, exist_ok=True)
nbf.write(nb, HERE / "kaggle_push_20b" / "Final_Model_20B_CleanStack.ipynb"); nbf.write(nb, HERE / "Final_Model_20B_CleanStack.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-20b-cleanstack", "title": "S6E10 Final Model 20B CleanStack",
        "code_file": "Final_Model_20B_CleanStack.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_internet": False, "competition_sources": ["playground-series-s6e10"], "dataset_sources": [],
        "kernel_sources": ["mitanshkanani/s6e10-final-model-11-megastack"]}
(HERE / "kaggle_push_20b" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
