"""Builds Final_Model_9_FMStack.ipynb: Factorization-Machine members on an ALL-CATEGORICAL view (new family / new view,
trained in this kernel on folds seed 42) + the Model 8B whole-board stack (7A sources + 8A TabICL) + najiama's newest blends.
Run: python build_notebook.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parent / "model_7/stage_a/build_notebook.py").read_text(encoding="utf-8")

FM_MD = """
## 0. New members: Factorization Machines on an all-categorical view (Model 9)
Every column becomes a category: 13 ratings (0-5), Age (75 values), route (`Flight Distance`, rare routes pooled), binned delays and
their difference, and the 4 categoricals. FM / FFM / DeepFM learn an embedding for each value and score every PAIR of values.
No public library uses this view, so it is the one kind of member that might still add to the saturated stack.
Folds = `StratifiedKFold(5, shuffle=True, random_state=42)`; early stopping on 10% of each training part only (validation fold untouched).
"""

FM_CODE = r'''
import torch, torch.nn as nn
FMR = {}
def fm_view():
    full = pd.concat([tr.drop(columns=["satisfaction"]), te], ignore_index=True)
    R = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking", "Gate location", "Food and drink",
         "Online boarding", "Seat comfort", "Inflight entertainment", "On-board service", "Leg room service", "Baggage handling",
         "Checkin service", "Cleanliness"]
    F = pd.DataFrame({c: full[c].astype(str) for c in R + ["Gender", "Customer Type", "Type of Travel", "Class", "Age"]})
    rc = full["Flight Distance"].map(full["Flight Distance"].value_counts())
    F["route"] = np.where(rc >= 5, full["Flight Distance"].astype(str), "rare")
    edges = [-1, 0, 1, 2, 3, 5, 7, 10, 14, 20, 30, 45, 60, 90, 130, 200, 1e9]
    dep, arr = full["Departure Delay in Minutes"], full["Arrival Delay in Minutes"]
    F["dep"] = pd.cut(dep, edges, labels=False).astype(str)
    F["arr"] = pd.cut(arr, edges, labels=False).astype(str).where(arr.notna(), "nan")
    F["dd"] = pd.cut((arr - dep).clip(-60, 60), [-61, -15, -5, -1, 0, 1, 5, 15, 61], labels=False).astype(str).where(arr.notna(), "nan")
    X, off = np.zeros(F.shape, np.int64), 0
    for j, c in enumerate(F.columns):
        codes, uniq = pd.factorize(F[c]); X[:, j] = codes + off; off += len(uniq)
    return X[:NTR], X[NTR:], off

class FMNet(nn.Module):
    def __init__(s, n, nf, k, kind):
        super().__init__(); s.kind, s.nf, s.k = kind, nf, k
        s.w = nn.Embedding(n, 1); s.b = nn.Parameter(torch.zeros(1))
        s.v = nn.Embedding(n, nf * k if kind == "ffm" else k)
        nn.init.zeros_(s.w.weight); nn.init.normal_(s.v.weight, std=0.01)
        if kind == "deepfm":
            s.mlp = nn.Sequential(nn.Linear(nf * k, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        if kind == "ffm":
            s.register_buffer("tri", torch.triu(torch.ones(nf, nf), diagonal=1))
    def forward(s, x):
        out = s.b + s.w(x).sum((1, 2)); v = s.v(x)
        if s.kind == "ffm":
            V = v.view(-1, s.nf, s.nf, s.k)                      # V[:, i, j] = embedding of field i used against field j
            out = out + ((V * V.transpose(1, 2)).sum(-1) * s.tri).sum((1, 2))
        else:
            out = out + 0.5 * (v.sum(1) ** 2 - (v ** 2).sum(1)).sum(1)
            if s.kind == "deepfm":
                out = out + s.mlp(v.flatten(1)).squeeze(1)
        return out, v

def fm_fit_predict(Xa, ya, Xs, kind, k, l2, seed, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    p = rng.permutation(len(ya)); cut = int(len(p) * 0.9); ti, ei = p[:cut], p[cut:]
    net = FMNet(NFEAT, Xa.shape[1], k, kind).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    Xt, yt = torch.tensor(Xa, device=dev), torch.tensor(ya, dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss()
    def pred(Xn):
        net.eval(); outs = []
        with torch.no_grad():
            Xg = torch.tensor(Xn, device=dev)
            for i in range(0, len(Xn), 65536):
                outs.append(net(Xg[i:i + 65536])[0].float().cpu().numpy())
        net.train(); return np.concatenate(outs)
    best, best_state, bad = -1, None, 0
    for ep in range(30):
        perm = torch.tensor(ti[rng.permutation(len(ti))], device=dev)
        for i in range(0, len(perm), 2048):
            bi = perm[i:i + 2048]; out, v = net(Xt[bi])
            loss = lossf(out, yt[bi]) + l2 * (v ** 2).sum() / len(bi)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        auc = roc_auc_score(ya[ei], pred(Xa[ei]))
        if auc > best + 1e-6:
            best, bad, best_state = auc, 0, {kk: vv.detach().clone() for kk, vv in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(best_state)
    return [pred(X_) for X_ in Xs], best, ep + 1

try:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    XF, XFT, NFEAT = fm_view()
    tick(f"FM view: {XF.shape[1]} fields, {NFEAT} category values, device {dev}")
    CONFIGS = {"fm_k16": ("fm", 16, 1e-5), "ffm_k6": ("ffm", 6, 1e-5), "deepfm_k16": ("deepfm", 16, 1e-5)}
    for name, (kind, k, l2) in CONFIGS.items():
        try:
            o, t, info = np.zeros(NTR), np.zeros(NTE), []
            for f in range(5):
                a, b = FOLDS42 != f, FOLDS42 == f
                for seed in [0, 1]:   # 2 seeds per fold, averaged on the logit scale
                    (pb, pt), es_auc, eps = fm_fit_predict(XF[a], y[a], [XF[b], XFT], kind, k, l2, seed + 10 * f, dev)
                    o[b] += pb / 2; t += pt / 10; info.append((f, seed, round(es_auc, 6), eps))
                tick(f"  {name} fold {f}: AUC {roc_auc_score(y[b], o[b]):.6f}  {info[-2:]}")
            FMR[name] = dict(oof_auc=float(roc_auc_score(y, o)), runs=info)
            np.save(OUT / f"oof_{name}.npy", o.astype(np.float32)); np.save(OUT / f"test_{name}.npy", t.astype(np.float32))
            tick(f"{name}: OOF AUC {FMR[name]['oof_auc']:.6f}")
        except Exception:
            (OUT / f"error_{name}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
        json.dump(FMR, open(OUT / "results_m9fm.json", "w"), indent=1)
except Exception:
    (OUT / "error_fm_view.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
if torch.cuda.is_available():
    torch.cuda.empty_cache()
'''

# --- 8B: replace the 7B loader with the 8A TabICL loader, add the FM members and najiama's newest blends --------------
old_loader = src[src.index("def l_m7b():"):src.index("for tag, fn in [")]
new_loader = '''def l_m8a():    # Final Model 8A (our own TabICL v2 members on the full feature view)
    hits = glob.glob("/kaggle/input/**/results_m8a.json", recursive=True)
    assert hits, "8A output not attached"
    d = Path(hits[0]).parent
    for p in sorted(d.glob("oof_icl*.npy")):
        m = p.name[4:-4]; add("m8a_" + m, np.load(p), np.load(d / f"test_{m}.npy"), "m8a tabicl")
def l_m9fm():   # Model 9 FM members trained above in this kernel
    ps = sorted(OUT.glob("oof_*fm_k*.npy"))
    assert ps, "no FM member was produced"
    for p in ps:
        m = p.name[4:-4]; add("m9_" + m, np.load(p), np.load(OUT / f"test_{m}.npy"), "m9 fm")
def l_nj_new(): # najiama dataset v2026-10-07 23:42 (blends 01 and 04 are new)
    d = find_dir("s6e10-oof")
    for k in ["01", "04"]:
        try:
            add("nj_" + k, by_id(pd.read_csv(f"{d}/{k}_blend_oof.csv"), tr["id"], "satisfaction"),
                by_id(pd.read_csv(f"{d}/{k}_submission.csv"), te["id"], "satisfaction"), "najiama new")
        except Exception as e:
            SKIPPED["nj_" + k] = repr(e)[:200]

'''
src = src.replace(old_loader, new_loader).replace('("m7b", l_m7b)', '("m8a", l_m8a), ("m9fm", l_m9fm), ("najiama_new", l_nj_new)')
src = src.replace('md("## 1. Load every library")', 'md(FM_MD)\ncode(FM_CODE)\nmd("## 1. Load every library")', 1)
src = src.replace("# Final Model 7A — whole-board stack: every public OOF library + 9 tabular foundation models + ours",
                  "# Final Model 9 — FM/FFM/DeepFM members on an all-categorical view + the Model 8B whole-board stack")
src = src.replace("Nothing is trained here except the stackers.", "Only the 3 FM members (section 0) and the stackers are trained here.")
src = src.replace('Final_Model_7A_WholeBoard.ipynb', 'Final_Model_9_FMStack.ipynb')
src = src.replace('results_m7a.json', 'results_m9.json').replace('members_m7a.csv', 'members_m9.csv').replace('stack7a_', 'stack9_')
src = src.replace('Path(__file__).with_name("kaggle_push")', 'HERE / "kaggle_push"').replace(
    'Path(__file__).with_name("Final_Model_9_FMStack.ipynb")', 'HERE / "Final_Model_9_FMStack.ipynb"')
assert "l_m8a" in src and "l_m7b" not in src and "code(FM_CODE)" in src and "HERE / \"kaggle_push\"" in src
exec(compile(src, "model_9_builder", "exec"), {"FM_MD": FM_MD, "FM_CODE": FM_CODE, "HERE": HERE, "__name__": "__main__"})
