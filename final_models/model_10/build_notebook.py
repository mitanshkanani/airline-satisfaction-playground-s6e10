"""Builds the Model 10A and 10B notebooks: TabPFN-3.5 with the route declared categorical and a ROUTE-LOCAL context.
Same code, two kernels (different seeds) so 2 sessions x 2 T4 GPUs run seeds in parallel. 10A also runs a fold-0 screen
(route-local vs random context). Run: python build_notebook.py"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent

INTRO = """# Final Model 10{TAG}: TabPFN-3.5, route categorical, route-local context

**Why.** In the Model 8B stack the two most valuable sources (leave-one-source-out) are tabular foundation models:
abdullahsafwan333's TabPFN-3.5 with `Flight Distance` (the route ID) declared categorical (-0.000036 when removed) and
Chris Deotte's 9 full-context TFMs (-0.000032). All 123 other public members together are worth only -0.000025.
abdullah showed two levers for this member: the route as a category (+0.0004 to +0.0008) and more seeds (1 -> 3 seeds +0.00034).

**What is new here.** A T4 cannot hold TabPFN's full 560k-row context (about 20 GB of KV cache). A random 200k context costs
about -0.0006. Instead, routes are sorted by distance and cut into 3 chunks. A query row's context is **every** training row
of its own chunk (its route and the neighbouring routes), topped up with a random global sample to {CTX} rows. The model
always sees all same-route rows, which is what matters most, at a size a T4 can hold.

- Folds: `StratifiedKFold(5, shuffle=True, random_state=42)`, asserted against `fold_ids_m1.npy`.
- OOF: each fold's queries use only that fold's training rows as context. Test: all train rows as context (the full-data
  advantage), the same chunk rule.
- Seeds: one estimator per seed (its own feature/category shuffles); seeds run in parallel on every GPU of the session and are
  averaged on the logit scale. This kernel runs seeds {SEEDS}.
- Credits: Prior Labs (TabPFN-3.5, non-commercial licence, Kaggle use allowed), abdullahsafwan333 and goodpjw2008 (route
  categorical TabPFN recipe), Chris Deotte (TFM study).
"""

SETUP = r'''
import os, sys, gc, glob, json, time, subprocess, traceback
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
T_START = time.time(); OUT = Path("/kaggle/working")
def tick(s): print(f"[{(time.time() - T_START) / 60:6.1f} min] {s}", flush=True)
RES = {"tag": TAG, "ctx": CTX, "chunks": NCHUNK, "budget_h": BUDGET_H}
def dump(): json.dump(RES, open(OUT / f"results_m10{TAG.lower()}.json", "w"), indent=1)
try:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.1.0"], capture_output=True, text=True)
    print(r.stdout[-500:], r.stderr[-1500:])
    from huggingface_hub import hf_hub_download
    CKPT = hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-20260909.safetensors", local_dir=str(OUT / "tabpfn_ckpt"))
    (OUT / "ckpt_path.txt").write_text(CKPT)
    import torch
    NGPU = torch.cuda.device_count()
    RES["gpus"] = [torch.cuda.get_device_name(i) for i in range(NGPU)]
    tick(f"TabPFN ready, checkpoint {CKPT}, GPUs {RES['gpus']}")
except Exception:
    (OUT / "error_setup.txt").write_text(traceback.format_exc()); print(traceback.format_exc()); raise
dump()
'''

DATA = r'''
try:
    find = lambda n: sorted(glob.glob(f"/kaggle/input/**/{n}", recursive=True))
    tr = pd.read_csv([p for p in find("train.csv") if "playground-series-s6e10" in p][0])
    te = pd.read_csv([p for p in find("test.csv") if "playground-series-s6e10" in p][0])
    y = tr["satisfaction"].astype(int).values
    NUM = ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
    RATINGS = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking", "Gate location",
               "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment", "On-board service",
               "Leg room service", "Baggage handling", "Checkin service", "Cleanliness"]
    CATS = ["Gender", "Customer Type", "Type of Travel", "Class"]
    FEATS = NUM + RATINGS + CATS                     # abdullahsafwan333's column order (TabPFN's shuffles are seeded)
    full = pd.concat([tr[FEATS], te[FEATS]], ignore_index=True)
    for c in CATS:
        full[c] = full[c].map({v: i for i, v in enumerate(sorted(full[c].dropna().unique()))})
    full = full.astype(np.float32)
    full["fd_div10"] = (full["Flight Distance"] // 10).astype(np.float32)
    X = full.values; NTR = len(tr)
    CAT_IDX = [FEATS.index(c) for c in CATS] + [FEATS.index("Flight Distance"), X.shape[1] - 1]
    folds = np.full(NTR, -1)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y)):
        folds[va] = k
    assert (np.load(find("fold_ids_m1.npy")[0]) == folds).all(), "folds differ from fold_ids_m1.npy"
    # route chunks: routes sorted by distance, cut into NCHUNK groups with equal numbers of train rows
    fd_tr, fd_te = tr["Flight Distance"].values, te["Flight Distance"].values
    vals, cnt = np.unique(fd_tr, return_counts=True)
    cut = np.minimum((np.cumsum(cnt) - cnt / 2) / NTR * NCHUNK, NCHUNK - 1e-9).astype(int)
    ctr = cut[np.searchsorted(vals, fd_tr)]
    cte = cut[np.clip(np.searchsorted(vals, fd_te), 0, len(vals) - 1)]   # one unseen test route maps to its neighbour
    RES["chunk_rows_train"] = np.bincount(ctr).tolist(); RES["chunk_rows_test"] = np.bincount(cte).tolist()
    RES["chunk_bounds"] = [[int(vals[cut == c].min()), int(vals[cut == c].max())] for c in range(NCHUNK)]
    np.savez(OUT / "pfn_data.npz", Xtr=X[:NTR], Xte=X[NTR:], y=y, folds=folds, ctr=ctr, cte=cte, cat_idx=np.array(CAT_IDX))
    tick(f"data: train {X[:NTR].shape}, test {X[NTR:].shape}, categorical {CAT_IDX}, chunks {RES['chunk_bounds']} "
         f"train rows {RES['chunk_rows_train']}")
except Exception:
    (OUT / "error_data.txt").write_text(traceback.format_exc()); print(traceback.format_exc()); raise
dump()
'''

WORKER = r'''
WORKER_SRC = r"""
import os, sys, gc, json, time, traceback
import numpy as np
gpu, tag, mode, seeds, ctx0, ctx_min, deadline = sys.argv[1], sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4].split(",") if s], int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
OUT = "/kaggle/working"
LOG = open(f"{OUT}/worker_{tag}_{mode}_gpu{gpu}.log", "a")
def log(s):
    LOG.write(time.strftime("%H:%M:%S ") + s + "\n"); LOG.flush()
try:
    from sklearn.metrics import roc_auc_score
    D = np.load(f"{OUT}/pfn_data.npz")
    Xtr, Xte, y, folds, ctr, cte = D["Xtr"], D["Xte"], D["y"], D["folds"], D["ctr"], D["cte"]
    CAT_IDX = [int(i) for i in D["cat_idx"]]; NCH = int(ctr.max()) + 1
    CKPT = open(f"{OUT}/ckpt_path.txt").read().strip()
    import torch
    from tabpfn import TabPFNClassifier
    state = {"ctx": ctx0}
    def make(seed):
        return TabPFNClassifier(model_path=CKPT, device="cuda", random_state=seed, n_estimators=1,
                                categorical_features_indices=CAT_IDX, ignore_pretraining_limits=True,
                                fit_mode="fit_with_cache", kv_cache_precision="int8", inference_precision="autocast",
                                memory_saving_mode="auto")
    def context(T, c, rng):
        idx = np.flatnonzero(T) if c is None else np.flatnonzero(T & (ctr == c))
        n = state["ctx"]
        if len(idx) >= n:
            return np.sort(rng.choice(idx, n, replace=False))
        rest = np.flatnonzero(T & (ctr != c))
        return np.sort(np.concatenate([idx, rng.choice(rest, n - len(idx), replace=False)]))
    def fit_predict(seed, T, c, Q, rng_seed):
        while True:
            try:
                ci = context(T, c, np.random.default_rng(rng_seed))
                clf = make(seed); clf.fit(Xtr[ci], y[ci])
                out = np.concatenate([clf.predict_proba(Q[i:i + 16384])[:, 1] for i in range(0, len(Q), 16384)])
                del clf; gc.collect(); torch.cuda.empty_cache()
                return out
            except Exception as e:
                gc.collect(); torch.cuda.empty_cache()
                if "out of memory" not in str(e).lower() or state["ctx"] <= ctx_min:
                    raise
                state["ctx"] = max(ctx_min, int(state["ctx"] * 0.8)); log(f"OOM -> context {state['ctx']}")
    chunks = list(range(NCH)) if mode != "random" else [None]
    if mode.startswith("screen"):          # fold 0, fixed 40k validation subsample, one seed
        q = np.sort(np.random.default_rng(7).choice(np.flatnonzero(folds == 0), 40000, replace=False))
        loc = mode == "screen_local"; pred = np.zeros(len(q)); t0 = time.time()
        for c in (range(NCH) if loc else [None]):
            m = (ctr[q] == c) if loc else np.ones(len(q), bool)
            pred[m] = fit_predict(0, folds != 0, c, Xtr[q[m]], 11 + (c or 0))
        np.save(f"{OUT}/screen_{mode}.npy", pred)
        log(f"{mode}: AUC {roc_auc_score(y[q], pred):.6f} in {time.time() - t0:.0f}s, context {state['ctx']}")
        sys.exit(0)
    est = None
    for seed in seeds:
        if est and time.time() + est > deadline:
            log(f"budget: stop before seed {seed} (last seed took {est / 60:.0f} min)"); break
        t0 = time.time(); oof = np.full(len(y), np.nan); tst = np.full(len(Xte), np.nan)
        for f in range(5):
            for c in chunks:
                m = (folds == f) & ((ctr == c) if c is not None else True)
                t1 = time.time()
                oof[m] = fit_predict(seed, folds != f, c, Xtr[m], seed * 1000 + f * 10 + (c or 0))
                log(f"seed {seed} fold {f} chunk {c}: {m.sum()} rows, {time.time() - t1:.0f}s, context {state['ctx']}")
            log(f"seed {seed} fold {f}: AUC {roc_auc_score(y[folds == f], oof[folds == f]):.6f}")
            if time.time() > deadline + 1800:
                raise RuntimeError("past hard deadline inside a seed")
        for c in chunks:                    # test: every train row may serve as context (full-data advantage)
            m = (cte == c) if c is not None else np.ones(len(Xte), bool)
            tst[m] = fit_predict(seed, np.ones(len(y), bool), c, Xte[m], seed * 1000 + 900 + (c or 0))
        assert np.isfinite(oof).all() and np.isfinite(tst).all()
        np.save(f"{OUT}/oof_pfnloc_s{seed}.npy", oof.astype(np.float32)); np.save(f"{OUT}/test_pfnloc_s{seed}.npy", tst.astype(np.float32))
        est = time.time() - t0
        log(f"seed {seed} DONE: OOF AUC {roc_auc_score(y, oof):.6f} in {est / 60:.1f} min, context {state['ctx']}")
except SystemExit:
    raise
except Exception:
    open(f"{OUT}/error_worker_{tag}_{mode}_gpu{gpu}.txt", "w").write(traceback.format_exc()); log("ERROR " + traceback.format_exc())
"""
(OUT / "pfn_worker.py").write_text(WORKER_SRC)

def launch(jobs, deadline):
    """jobs: list of (gpu, mode, seeds). One subprocess per GPU, all in parallel."""
    procs = []
    for gpu, mode, seeds in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen([sys.executable, str(OUT / "pfn_worker.py"), str(gpu), TAG, mode, ",".join(map(str, seeds)),
                                       str(CTX), str(CTX_MIN), str(deadline)], env=env, stdout=subprocess.DEVNULL, stderr=open(OUT / f"stderr_{mode}_gpu{gpu}.txt", "w")))
    last = 0
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        if time.time() - last > 600:     # progress every 10 min (kernel log only)
            last = time.time()
            for f in sorted(OUT.glob("worker_*.log")):
                lines = f.read_text().splitlines()
                print(f.name, "|", lines[-1] if lines else "", flush=True)
    for f in sorted(OUT.glob("worker_*.log")):
        print("=====", f.name); print("\n".join(f.read_text().splitlines()[-12:]))
    return [p.returncode for p in procs]
'''

SCREEN = r'''
# Fold-0 screen (40k validation rows, 1 seed): route-local context vs a random context of the same size
try:
    jobs = [(0, "screen_local", [0]), (1 % max(NGPU, 1), "screen_random", [0])]
    if NGPU >= 2:
        launch(jobs, time.time() + 3600)
    else:
        launch(jobs[:1], time.time() + 3600); launch(jobs[1:], time.time() + 3600)
    D = np.load(OUT / "pfn_data.npz"); yv, fv = D["y"], D["folds"]
    q = np.sort(np.random.default_rng(7).choice(np.flatnonzero(fv == 0), 40000, replace=False))
    a, b = np.load(OUT / "screen_screen_local.npy"), np.load(OUT / "screen_screen_random.npy")
    rng = np.random.default_rng(0); boots = []
    for _ in range(200):
        i = rng.integers(0, len(q), len(q)); boots.append(roc_auc_score(yv[q][i], a[i]) - roc_auc_score(yv[q][i], b[i]))
    RES["screen"] = dict(local=roc_auc_score(yv[q], a), random=roc_auc_score(yv[q], b), diff=roc_auc_score(yv[q], a) - roc_auc_score(yv[q], b),
                         diff_se=float(np.std(boots)), rank_corr=float(pd.Series(a).rank().corr(pd.Series(b).rank())))
    tick(f"screen: {RES['screen']}")
except Exception:
    (OUT / "error_screen.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
MODE = "local"
if "screen" in RES and RES["screen"]["diff"] < -2 * RES["screen"]["diff_se"]:
    MODE = "random"
RES["mode"] = MODE; dump(); tick(f"main mode: {MODE}")
'''

MAIN = r'''
try:
    deadline = T_START + BUDGET_H * 3600
    gpus = list(range(max(NGPU, 1)))
    jobs = [(g, MODE, SEEDS[i::len(gpus)]) for i, g in enumerate(gpus)]
    tick(f"main run: {jobs}, deadline in {(deadline - time.time()) / 3600:.2f} h")
    RES["returncodes"] = launch(jobs, deadline)
except Exception:
    (OUT / "error_main.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
# aggregate every finished seed into one member (logit average)
try:
    D = np.load(OUT / "pfn_data.npz"); yv = D["y"]
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    done = sorted(int(p.stem.split("_s")[-1]) for p in OUT.glob("oof_pfnloc_s*.npy"))
    RES["seeds_done"] = done
    RES["seed_auc"] = {s: roc_auc_score(yv, np.load(OUT / f"oof_pfnloc_s{s}.npy")) for s in done}
    if done:
        Lo = np.mean([lg(np.load(OUT / f"oof_pfnloc_s{s}.npy")) for s in done], 0)
        Lt = np.mean([lg(np.load(OUT / f"test_pfnloc_s{s}.npy")) for s in done], 0)
        np.save(OUT / f"oof_pfnloc_{TAG.lower()}avg.npy", (1 / (1 + np.exp(-Lo))).astype(np.float32))
        np.save(OUT / f"test_pfnloc_{TAG.lower()}avg.npy", (1 / (1 + np.exp(-Lt))).astype(np.float32))
        RES["avg_auc"] = roc_auc_score(yv, Lo)
    tick(f"seeds {done}: per seed {RES['seed_auc']}, averaged {RES.get('avg_auc')}")
except Exception:
    (OUT / "error_aggregate.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
for f in ["pfn_data.npz"]:
    try: (OUT / f).unlink()
    except Exception: pass
import shutil; shutil.rmtree(OUT / "tabpfn_ckpt", ignore_errors=True)
RES["total_minutes"] = round((time.time() - T_START) / 60, 1); dump(); print(json.dumps(RES, indent=1, default=str))
'''


def build(tag, seeds, screen, budget_h):
    cells = [nbf.v4.new_markdown_cell(INTRO.format(TAG=tag, CTX="250,000", SEEDS=seeds)),
             nbf.v4.new_code_cell(f'TAG = "{tag}"; SEEDS = {seeds}; CTX = 250000; CTX_MIN = 150000; NCHUNK = 3; BUDGET_H = {budget_h}'),
             nbf.v4.new_markdown_cell("## 1. Install TabPFN-3.5 (pinned 9.1.0) and fetch the checkpoint"),
             nbf.v4.new_code_cell(SETUP),
             nbf.v4.new_markdown_cell("## 2. Data, folds (asserted), route chunks"),
             nbf.v4.new_code_cell(DATA),
             nbf.v4.new_markdown_cell("## 3. GPU worker (one process per GPU; OOM lowers the context, never below 150k)"),
             nbf.v4.new_code_cell(WORKER)]
    if screen:
        cells += [nbf.v4.new_markdown_cell("## 4. Screen: route-local vs random context (fold 0, 40k rows, paired bootstrap)"),
                  nbf.v4.new_code_cell(SCREEN)]
    else:
        cells += [nbf.v4.new_code_cell('MODE = "local"; RES["mode"] = MODE; dump()')]
    cells += [nbf.v4.new_markdown_cell("## 5. Main run: seeds in parallel on every GPU, then the averaged member"),
              nbf.v4.new_code_cell(MAIN)]
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    name = f"Final_Model_10{tag}_TabPFNLocal.ipynb"
    d = HERE / f"stage_{tag.lower()}" / "kaggle_push"; d.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, d / name); nbf.write(nb, d.parent / name)
    meta = {"id": f"mitanshkanani/s6e10-final-model-10{tag.lower()}-tabpfnlocal", "title": f"S6E10 Final Model 10{tag} TabPFNLocal",
            "code_file": name, "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "competition_sources": ["playground-series-s6e10"],
            "dataset_sources": ["mitanshkanani/s6e10-final-model-outputs"], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("written", d / name)


build("A", [100, 101, 102, 103, 104, 105, 106, 107], screen=True, budget_h=6.0)
build("B", [200, 201, 202, 203, 204, 205, 206, 207], screen=False, budget_h=6.0)
