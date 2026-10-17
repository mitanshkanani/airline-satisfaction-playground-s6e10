"""Builds Final_Model_12_RobustStack.ipynb: robust re-stacking of the Model 11 member matrix (272 members, saved float16 logits).
Model 11 picked C=0.1 from one meta split (CV 0.962337) but scored LB 0.96187 (LB-CV -0.00047, worse than the usual -0.00035):
the C choice was noise. Model 12 (a) scores every C on 3 meta-fold seeds, (b) drops stack-of-stack members, (c) greedy source
selection chosen on seed 7 and checked on seeds 11/23, (d) adds the 10A TabPFN route-local member when attached,
(e) writes several near-equal submissions (different stackers) for the public board.
Run: python build_notebook.py"""
import json
from pathlib import Path
import nbformat as nbf

import sys
HERE = Path(__file__).resolve().parent
EXTRA_KERNELS = [a for a in sys.argv[1:]]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 13B — robust stack + new members (13A route-token Transformer, 10A TabPFN route-local)
Members: the 272 cleaned logit columns saved by Model 11 (+ Model 10A TabPFN route-local seeds when attached).
Every choice (C, member subset) is scored on 3 different meta-fold splits so that a lucky split cannot pick it.
""")
code(r'''
import os, glob, json, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")
def tick(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
def one(pat):
    h = glob.glob(f"/kaggle/input/**/{pat}", recursive=True); assert h, pat; return h[0]
COMP = str(Path(one("sample_submission.csv")).parent)
tr = pd.read_csv(f"{COMP}/train.csv", usecols=["id", "satisfaction"]); sample = pd.read_csv(f"{COMP}/sample_submission.csv")
y = tr["satisfaction"].astype(int).values; NTR, NTE = len(y), len(sample)
Z = np.load(one("members_oof_m11.npy")).astype(np.float32); ZT = np.load(one("members_test_m11.npy")).astype(np.float32)
NAMES = json.load(open(one("members_names_m11.json")))
MEM = pd.read_csv(one("members_m11.csv")).set_index("member").loc[NAMES].reset_index()
SRC = list(MEM["source"])
assert Z.shape == (NTR, len(NAMES)) and ZT.shape == (NTE, len(NAMES))
# Model 10A seeds (if attached): one logit-averaged member
seeds = sorted(glob.glob("/kaggle/input/**/oof_pfnloc_s*.npy", recursive=True))
RES = {"m10_seeds": len(seeds)}
if seeds:
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    o = np.mean([lg(np.load(p).astype(np.float64)) for p in seeds], 0)
    t = np.mean([lg(np.load(p.replace("oof_pfnloc_s", "test_pfnloc_s")).astype(np.float64)) for p in seeds], 0)
    RES["m10_auc"] = float(roc_auc_score(y, o)); tick(f"10A: {len(seeds)} seeds, OOF AUC {RES['m10_auc']:.6f}")
    Z = np.hstack([Z, o[:, None].astype(np.float32)]); ZT = np.hstack([ZT, t[:, None].astype(np.float32)])
    NAMES.append("m10_pfnloc_all"); SRC.append("m10 tabpfn local")
for p in sorted(glob.glob("/kaggle/input/**/oof_extra_*.npy", recursive=True)):   # new members (Model 13A transformer, ...)
    nm = Path(p).stem[4:]; o = np.load(p).astype(np.float64); t = np.load(p.replace("oof_extra_", "test_extra_")).astype(np.float64)
    if o.min() >= 0 and o.max() <= 1: o, t = np.log(np.clip(o, 1e-7, 1 - 1e-7) / (1 - np.clip(o, 1e-7, 1 - 1e-7))), np.log(np.clip(t, 1e-7, 1 - 1e-7) / (1 - np.clip(t, 1e-7, 1 - 1e-7)))
    RES[nm + "_auc"] = float(roc_auc_score(y, o)); tick(f"{nm}: OOF AUC {RES[nm + '_auc']:.6f}")
    Z = np.hstack([Z, o[:, None].astype(np.float32)]); ZT = np.hstack([ZT, t[:, None].astype(np.float32)])
    NAMES.append(nm); SRC.append("m13 " + nm)
SRC = np.array(SRC)
tick(f"{Z.shape[1]} members")
''')

md("## 1. LR stack scored on 3 meta-fold seeds")
code(r'''
from cuml.linear_model import LogisticRegression as cuLR
def lr(C): return cuLR(penalty="l2", C=C, fit_intercept=True, solver="qn", max_iter=5000, tol=1e-8, output_type="numpy", verbose=False)
def marg(m, X):
    p = np.clip(np.asarray(m.predict_proba(X))[:, 1].astype(np.float64), 1e-12, 1 - 1e-12); return np.log(p / (1 - p))
SPLITS = {s: list(StratifiedKFold(5, shuffle=True, random_state=s).split(np.zeros(NTR), y)) for s in [7, 11, 23]}
CACHE = {}
def nested(cols, C, seed):
    X = Z[:, cols]; o = np.zeros(NTR)
    for a, b in SPLITS[seed]:
        o[b] = marg(lr(C).fit(X[a], y[a]), X[b])
    return o
def cv3(cols, C, tag, seeds=(7, 11, 23)):
    out = {}
    for s in seeds:
        o = nested(cols, C, s); out[s] = float(roc_auc_score(y, o)); CACHE[(tag, s)] = o
    m = float(np.mean(list(out.values()))); RES[tag] = dict(C=C, n=len(cols), cv=out, mean=m)
    tick(f"{tag:34s} mean {m:.6f} | " + " ".join(f"{v:.6f}" for v in out.values())); return m
ALL = list(range(Z.shape[1]))
NOSTACK = [i for i in ALL if "stack" not in NAMES[i]]
GRID = {}
for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
    for nm, cols in [("all", ALL), ("nostack", NOSTACK)]:
        try: GRID[(nm, C)] = cv3(cols, C, f"lr_{nm}_C{C}")
        except Exception: (OUT / f"error_lr_{nm}_{C}.txt").write_text(traceback.format_exc())
json.dump(RES, open(OUT / "results_m13b.json", "w"), indent=1, default=str)
''')

md("## 2. Greedy source selection (chosen on seed 7, judged on seeds 11 and 23)")
code(r'''
try:
    bestset, C0 = max(GRID, key=GRID.get); base = NOSTACK if bestset == "nostack" else ALL
    srcs = sorted(set(SRC[base])); chosen = []; cur = -1
    def cols_of(ss): return [i for i in base if SRC[i] in ss]
    # start with the strongest single source, add sources while seed-7 CV improves by > 2e-6
    for _round in range(10):
        cand = {}
        for s in srcs:
            if s in chosen: continue
            cand[s] = float(roc_auc_score(y, nested(cols_of(chosen + [s]), C0, 7)))
        if not cand: break
        s, v = max(cand.items(), key=lambda kv: kv[1])
        if v <= cur + 2e-6: break
        chosen.append(s); cur = v; tick(f"greedy + {s:24s} seed7 {v:.6f}")
    RES["greedy_sources"] = chosen
    GRID[("greedy", C0)] = cv3(cols_of(chosen), C0, f"lr_greedy_C{C0}")
    GREEDY_COLS = cols_of(chosen)
except Exception:
    (OUT / "error_greedy.txt").write_text(traceback.format_exc()); print(traceback.format_exc()); GREEDY_COLS = None
NEWS = [i for i in ALL if SRC[i].startswith("m13") or SRC[i].startswith("m10")]
RES["new_members"] = [NAMES[i] for i in NEWS]
if NEWS and GREEDY_COLS is not None:
    base_g = [i for i in GREEDY_COLS if i not in NEWS]
    GRID[("greedy_nonew", C0)] = cv3(base_g, C0, f"lr_greedy_nonew_C{C0}")
    GRID[("greedy_plusnew", C0)] = cv3(sorted(set(base_g) | set(NEWS)), C0, f"lr_greedy_plusnew_C{C0}")
    GREEDY_PLUS = sorted(set(base_g) | set(NEWS)); GREEDY_NONEW = base_g
json.dump(RES, open(OUT / "results_m13b.json", "w"), indent=1, default=str)
''')

md("## 3. Final fits, variants and submissions")
code(r'''
def fit_full(cols, C): return marg(lr(C).fit(Z[:, cols], y), ZT[:, cols])
VAR = {}
ranked = sorted(GRID.items(), key=lambda kv: -kv[1])
for (nm, C), m in ranked[:4]:
    cols = {"all": ALL, "nostack": NOSTACK, "greedy": GREEDY_COLS, "greedy_nonew": globals().get("GREEDY_NONEW"), "greedy_plusnew": globals().get("GREEDY_PLUS")}[nm]
    VAR[f"lr_{nm}_C{C}"] = (m, CACHE[(f"lr_{nm}_C{C}", 7)], fit_full(cols, C))
# rank-average of the top 3 stackers (oof judged on seed 7 split)
from scipy.stats import rankdata
k3 = list(VAR)[:3]
ro = np.mean([rankdata(VAR[k][1]) for k in k3], 0); rt = np.mean([rankdata(VAR[k][2]) for k in k3], 0)
VAR["rankavg_top3"] = (float(roc_auc_score(y, ro)), ro, rt)
# XGB-free: also keep the Model 11-style weak-C anchor for safety
summary = []
for i, (k, (m, o, t)) in enumerate(VAR.items()):
    p = t if k.startswith("rankavg") else 1 / (1 + np.exp(-t))
    if k.startswith("rankavg"): p = (p - p.min()) / (p.max() - p.min())
    sub = sample[["id"]].copy(); sub["satisfaction"] = p; fn = f"submission_{i}_{k}.csv"; sub.to_csv(OUT / fn, index=False)
    np.save(OUT / f"test_stack13b_{k}.npy", np.asarray(t, np.float32)); summary.append(dict(file=fn, variant=k, cv_mean=m))
    tick(f"{fn}: CV {m:.6f}")
RES["submissions"] = summary; RES["total_minutes"] = round((time.time() - T0) / 60, 1)
json.dump(RES, open(OUT / "results_m13b.json", "w"), indent=1, default=str)
print(pd.DataFrame(summary).to_string(index=False))
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push_13b").mkdir(exist_ok=True)
nbf.write(nb, HERE / "kaggle_push_13b" / "Final_Model_13B_Stack.ipynb"); nbf.write(nb, HERE / "Final_Model_13B_Stack.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-13b-stack", "title": "S6E10 Final Model 13B Stack",
        "code_file": "Final_Model_13B_Stack.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": False, "competition_sources": ["playground-series-s6e10"], "dataset_sources": [],
        "kernel_sources": ["mitanshkanani/s6e10-final-model-11-megastack"] + EXTRA_KERNELS}
(HERE / "kaggle_push_13b" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
