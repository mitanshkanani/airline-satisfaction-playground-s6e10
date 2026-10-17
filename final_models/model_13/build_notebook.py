"""Builds Final_Model_13A_RouteTransformer.ipynb: a new model family for the stack.
Small FT-Transformer trained from scratch on the RAW 21 columns only (no engineered features, so it is not a copy of the
GBDT/MLP members): one token per column = column embedding + value embedding (every Flight Distance seen >= 3 times gets its own
"route" vector; ages, ratings, categories, delay values too) + periodic numeric embedding for the 4 numeric columns; CLS token;
bidirectional attention. Idea from cdeotte's Q-FT (random-init backbone = pretrained, fold-0 0.9604) at 1/100 of the size.
2 x T4: one worker per GPU, folds split between them, 5-fold seeds run until the time budget is used.
Outputs: oof_seed_ftt_s<k>.npy / test_seed_ftt_s<k>.npy per finished seed, and oof_extra_ftt_avg.npy / test_extra_ftt_avg.npy
(logit average of all finished seeds) = the stacking member.
Run: python build_notebook.py"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 13A — route-token Transformer (new model family for the stack)
Raw columns only. One token per column (column + value embedding, periodic numeric embedding), CLS token, 6-layer pre-norm
Transformer, trained from scratch with AdamW + cosine schedule, fp16. Early stopping on a 4% inner holdout of each training fold.
Folds: StratifiedKFold(5, shuffle=True, random_state=42).
""")
code(r'''
import os, sys, glob, json, time, subprocess, traceback
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
T_START = time.time(); OUT = Path("/kaggle/working"); BUDGET_H = 4.3
def tick(m): print(f"[{(time.time() - T_START) / 60:6.1f} min] {m}", flush=True)
RES = {"budget_h": BUDGET_H}
def dump(): json.dump(RES, open(OUT / "results_m13a.json", "w"), indent=1, default=str)
COMP = str(Path(glob.glob("/kaggle/input/**/sample_submission.csv", recursive=True)[0]).parent)
tr, te = pd.read_csv(f"{COMP}/train.csv"), pd.read_csv(f"{COMP}/test.csv")
y = tr["satisfaction"].astype(int).values; NTR, NTE = len(tr), len(te)
folds = np.zeros(NTR, int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y)):
    folds[b] = k
full = pd.concat([tr.drop(columns=["satisfaction"]), te], ignore_index=True).drop(columns=["id"])
CAT, NUMI, offs, vocab = [], [], [], 0
NUMX = []
for j, c in enumerate(full.columns):
    s = full[c]
    if s.dtype == object or s.dtype == bool or s.nunique() <= 12:
        codes = pd.factorize(s.astype(str))[0]
    else:
        v = s.astype(float)
        vc = v.value_counts()
        keep = set(vc[vc >= 3].index)
        codes = pd.factorize(v.where(v.isin(keep), -1e9).fillna(-2e9))[0]   # rare -> one code, NaN -> one code
        x = np.log1p(v.clip(lower=0)) if v.min() >= 0 else v
        x = ((x - x.mean()) / (x.std() + 1e-9)).fillna(0).values.astype(np.float32)
        NUMI.append(j); NUMX.append(x)
    CAT.append(codes.astype(np.int64) + vocab); vocab += int(codes.max()) + 1
XC = np.stack(CAT, 1); XN = np.stack(NUMX, 1)
print("columns:", list(full.columns)); print("numeric:", [full.columns[j] for j in NUMI], "| vocab", vocab)
np.savez(OUT / "ftt_data.npz", XC=XC, XN=XN, y=y, folds=folds, numi=np.array(NUMI), vocab=vocab, ntr=NTR)
RES.update(columns=list(full.columns), numeric=[full.columns[j] for j in NUMI], vocab=vocab); dump()
import torch; NGPU = torch.cuda.device_count(); tick(f"train {NTR:,} test {NTE:,} | GPUs {NGPU}")
''')

md("## Worker (one process per GPU)")
code(r'''
WORKER = r"""
import os, sys, time, json, math, traceback
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
OUT = Path("/kaggle/working"); gpu, myfolds, seeds, deadline = int(sys.argv[1]), [int(f) for f in sys.argv[2].split(",")], [int(s) for s in sys.argv[3].split(",")], float(sys.argv[4])
LOG = open(OUT / f"worker_gpu{gpu}.log", "a")
def log(m): LOG.write(f"{time.strftime('%H:%M:%S')} {m}\n"); LOG.flush()
D = np.load(OUT / "ftt_data.npz"); NTR = int(D["ntr"]); numi = D["numi"].tolist(); vocab = int(D["vocab"])
dev = "cuda"
XC = torch.tensor(D["XC"], device=dev); XN = torch.tensor(D["XN"], device=dev); y = D["y"]; folds = D["folds"]
F, FN = XC.shape[1], XN.shape[1]
HP = dict(d=192, L=6, H=8, nf=24, drop=0.1, lr=7e-4, wd=1e-5, bs=1024, epochs=12, patience=3, sigma=2.0)

class Net(nn.Module):
    def __init__(s, d, L, H, nf, drop, sigma):
        super().__init__()
        s.val = nn.Embedding(vocab, d); nn.init.normal_(s.val.weight, std=0.02)
        s.col = nn.Parameter(torch.randn(F, d) * 0.02)
        s.freq = nn.Parameter(torch.randn(FN, nf) * sigma)
        s.W1 = nn.Parameter(torch.randn(FN, 2 * nf, d) / math.sqrt(2 * nf)); s.b1 = nn.Parameter(torch.zeros(FN, d))
        s.register_buffer("numi", torch.tensor(numi))
        s.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        s.tf = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d); s.head = nn.Linear(d, 1)
    def forward(s, xc, xn):
        t = s.val(xc) + s.col
        a = 2 * math.pi * xn[..., None] * s.freq
        e = torch.relu(torch.einsum("bfk,fkd->bfd", torch.cat([torch.sin(a), torch.cos(a)], -1), s.W1) + s.b1)
        t = t.index_add(1, s.numi, e)
        x = torch.cat([s.cls.expand(len(t), -1, -1), t], 1)
        return s.head(s.norm(s.tf(x)[:, 0])).squeeze(-1)

@torch.no_grad()
def predict(m, idx):
    m.eval(); out = []
    for i in range(0, len(idx), 16384):
        j = idx[i:i + 16384]
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(m(XC[j], XN[j]).float())
    return torch.cat(out).cpu().numpy()

te_idx = torch.arange(NTR, XC.shape[0], device=dev)
for seed in seeds:
    for f in myfolds:
        tag = f"s{seed}_f{f}"
        try:   # claim the task (both workers walk the same list; first one to create the file takes it)
            os.close(os.open(str(OUT / f"claim_{tag}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            t0 = time.time()
            est = json.load(open(OUT / f"fold_minutes_gpu{gpu}.json")) if (OUT / f"fold_minutes_gpu{gpu}.json").exists() else 0
            if time.time() + est * 60 * 1.1 > deadline:
                log(f"{tag}: skipped, not enough time"); continue
            torch.manual_seed(seed * 100 + f); rng = np.random.default_rng(seed * 100 + f)
            tr_idx = np.flatnonzero(folds != f); va_idx = np.flatnonzero(folds == f)
            rng.shuffle(tr_idx); nin = int(len(tr_idx) * 0.04); inner, fit = tr_idx[:nin], tr_idx[nin:]
            fit_t = torch.tensor(fit, device=dev); inner_t = torch.tensor(inner, device=dev)
            yt = torch.tensor(y, device=dev, dtype=torch.float32)
            m = Net(HP["d"], HP["L"], HP["H"], HP["nf"], HP["drop"], HP["sigma"]).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
            steps = HP["epochs"] * math.ceil(len(fit) / HP["bs"]); warm = int(0.03 * steps)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
            scaler = torch.cuda.amp.GradScaler(); lossf = nn.BCEWithLogitsLoss()
            best, best_state, bad = -1, None, 0
            for ep in range(HP["epochs"]):
                m.train(); perm = fit_t[torch.randperm(len(fit_t), device=dev)]
                for i in range(0, len(perm), HP["bs"]):
                    j = perm[i:i + HP["bs"]]
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = lossf(m(XC[j], XN[j]).float(), yt[j])
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
                auc = roc_auc_score(y[inner], predict(m, inner_t))
                log(f"{tag} ep{ep} inner AUC {auc:.6f} ({(time.time() - t0) / 60:.1f} min)")
                if auc > best:
                    best, bad = auc, 0; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= HP["patience"]: break
            m.load_state_dict(best_state)
            o = predict(m, torch.tensor(va_idx, device=dev)); t = predict(m, te_idx)
            np.save(OUT / f"part_oof_{tag}.npy", o.astype(np.float32)); np.save(OUT / f"part_test_{tag}.npy", t.astype(np.float32))
            mins = (time.time() - t0) / 60; json.dump(max(est, mins), open(OUT / f"fold_minutes_gpu{gpu}.json", "w"))
            log(f"{tag} DONE fold AUC {roc_auc_score(y[va_idx], o):.6f} best inner {best:.6f} in {mins:.1f} min")
        except Exception:
            (OUT / f"error_{tag}.txt").write_text(traceback.format_exc()); log(f"{tag} ERROR"); torch.cuda.empty_cache()
log("worker finished")
"""
(OUT / "ftt_worker.py").write_text(WORKER)
''')

md("## Run: folds split over the GPUs, 5-fold seeds until the budget is used")
code(r'''
try:
    deadline = T_START + BUDGET_H * 3600
    gpus = list(range(max(NGPU, 1)))
    SEEDS = [0, 1, 2, 3, 4, 5]
    fsplit = {g: "0,1,2,3,4" for g in gpus}
    procs = [subprocess.Popen([sys.executable, str(OUT / "ftt_worker.py"), str(g), fsplit[g], ",".join(map(str, SEEDS)), str(deadline)],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=subprocess.DEVNULL,
                              stderr=open(OUT / f"stderr_gpu{g}.txt", "w")) for g in gpus]
    last = 0
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        if time.time() - last > 900:
            last = time.time()
            for f in sorted(OUT.glob("worker_gpu*.log")):
                L = f.read_text().splitlines(); print(f.name, "|", L[-1] if L else "", flush=True)
    for f in sorted(OUT.glob("worker_gpu*.log")):
        print("=====", f.name); print("\n".join(f.read_text().splitlines()[-25:]))
except Exception:
    (OUT / "error_launch.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
''')

md("## Aggregate finished seeds into the stacking member")
code(r'''
try:
    done = []
    for s in range(10):
        parts = [OUT / f"part_oof_s{s}_f{f}.npy" for f in range(5)]
        if not all(p.exists() for p in parts): continue
        o = np.zeros(NTR, np.float32); t = np.zeros(NTE, np.float64)
        for f in range(5):
            o[folds == f] = np.load(OUT / f"part_oof_s{s}_f{f}.npy"); t += np.load(OUT / f"part_test_s{s}_f{f}.npy") / 5
        np.save(OUT / f"oof_seed_ftt_s{s}.npy", o); np.save(OUT / f"test_seed_ftt_s{s}.npy", t.astype(np.float32)); done.append(s)
        RES[f"auc_s{s}"] = float(roc_auc_score(y, o)); tick(f"seed {s}: OOF AUC {RES[f'auc_s{s}']:.6f}")
    RES["seeds_done"] = done
    if done:
        o = np.mean([np.load(OUT / f"oof_seed_ftt_s{s}.npy") for s in done], 0); t = np.mean([np.load(OUT / f"test_seed_ftt_s{s}.npy") for s in done], 0)
        np.save(OUT / "oof_extra_ftt_avg.npy", o.astype(np.float32)); np.save(OUT / "test_extra_ftt_avg.npy", t.astype(np.float32))
        RES["auc_avg"] = float(roc_auc_score(y, o)); tick(f"average of {len(done)} seeds: OOF AUC {RES['auc_avg']:.6f}")
        sub = pd.read_csv(f"{COMP}/sample_submission.csv"); sub["satisfaction"] = 1 / (1 + np.exp(-t)); sub.to_csv(OUT / "submission_ftt.csv", index=False)
except Exception:
    (OUT / "error_aggregate.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
for p in list(OUT.glob("part_*.npy")) + [OUT / "ftt_data.npz"]:
    try: p.unlink()
    except Exception: pass
RES["total_minutes"] = round((time.time() - T_START) / 60, 1); dump(); print(json.dumps(RES, indent=1))
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(HERE / "kaggle_push").mkdir(exist_ok=True)
nbf.write(nb, HERE / "kaggle_push" / "Final_Model_13A_RouteTransformer.ipynb"); nbf.write(nb, HERE / "Final_Model_13A_RouteTransformer.ipynb")
meta = {"id": "mitanshkanani/s6e10-final-model-13a-routetransformer", "title": "S6E10 Final Model 13A RouteTransformer",
        "code_file": "Final_Model_13A_RouteTransformer.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": False, "competition_sources": ["playground-series-s6e10"], "dataset_sources": [], "kernel_sources": []}
(HERE / "kaggle_push" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written")
