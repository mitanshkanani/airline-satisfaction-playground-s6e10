"""Builds Final_Model_7A_WholeBoard.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 7A — whole-board stack: every public OOF library + 9 tabular foundation models + ours

**Playground S6E10 · ROC AUC.** Nothing is trained here except the stackers. All members are out-of-fold predictions on the train rows.
Stackers are scored by a **nested** CV (meta folds `StratifiedKFold(5, shuffle=True, random_state=7)`), so every reported CV is leak-free.

## Credits (almost every member is other people's public work; please upvote them)
**Chris Deotte** (124-pair snapshot and the 9 TFM members: TabPFN-3.5, TabICL-2, Mitra-2, LimiX-2, TabFM, KumoRFM small/large, Exaone, Causilo),
**Prabhav Semwal** (*Secrets to Satisfaction*: loaders for the newer libraries, strong-L2 LR + GBDT meta-learner idea), **kratosyan** (original loader set),
**Aman Atar** (forge pairs, original-prior stack), **goodpjw2008**, **sachith7**, **megayak**, **dariushafshar**, **arhancanli12**, **najiama**,
**hemingweb**, **samanyu1808**, **mitudru**, **wangxintong111**, **thisray**, **busyaprime**, **abdullahsafwan333**, **sadamtorres**, **hermengardo**,
**denpugovkin**, **yekenot**, **kagankoral**; original data by **teejmahal20**. Our own members come from Final Models 1-6.
""")

code(r'''
import glob, json, os, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")
def tick(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)

def find_dir(slug):
    # works with /kaggle/input/<slug> and /kaggle/input/{datasets,notebooks,competitions}/<owner>/<slug>
    hits = [p for p in glob.glob(f"/kaggle/input/**/{slug}", recursive=True) if os.path.isdir(p)]
    assert hits, f"input not attached: {slug}"
    return sorted(hits, key=len)[0]

COMP = find_dir("playground-series-s6e10")
tr, te = pd.read_csv(f"{COMP}/train.csv"), pd.read_csv(f"{COMP}/test.csv")
y = tr["satisfaction"].astype(int).values
NTR, NTE = len(y), len(te)
FOLDS42 = np.zeros(NTR, int)
for k, (_, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y)):
    FOLDS42[b] = k
OURS_DIR = Path(glob.glob("/kaggle/input/**/fold_ids_m1.npy", recursive=True)[0]).parent
assert (np.load(OURS_DIR / "fold_ids_m1.npy") == FOLDS42).all(), "fold ids differ from Model 1 - STOP"
META = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(NTR), y))
tick(f"train {NTR:,} | test {NTE:,} | folds verified")

OOF, TEST, SRC, SKIPPED = {}, {}, {}, {}
def add(name, o, t, src):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel()
    assert o.shape == (NTR,) and t.shape == (NTE,), (name, o.shape, t.shape)
    if not (np.isfinite(o).all() and np.isfinite(t).all()):
        SKIPPED[name] = "non-finite"; return
    if name in OOF:
        name = name + "_dup"
    OOF[name], TEST[name], SRC[name] = o, t, src
def by_id(df, ids, col):
    return df.set_index("id")[col].loc[ids].values
def safe(tag, fn):
    n0 = len(OOF)
    try:
        fn(); tick(f"{tag}: +{len(OOF) - n0}")
    except Exception as e:
        SKIPPED[tag] = repr(e)[:300]; (OUT / f"error_load_{tag}.txt").write_text(traceback.format_exc()); tick(f"{tag}: SKIPPED ({repr(e)[:120]})")
''')

md("## 1. Load every library")
code(r'''
def npy_dir(slug, prefix, src):
    def f():
        d = find_dir(slug)
        for p in sorted(glob.glob(f"{d}/**/oof_*.npy", recursive=True)):
            m = os.path.basename(p)[4:-4]
            add(prefix + m, np.load(p), np.load(p.replace("oof_" + m, "test_" + m)), src)
    return f

def l_gp():   # goodpjw2008 Part 8, live version
    d = find_dir("s6e10-tabpfn-route-categories-lb-0-96160")
    go, gt = pd.read_csv(f"{d}/oof_members.csv"), pd.read_csv(f"{d}/test_members.csv")
    assert (go["id"].values == tr["id"].values).all() and (gt["id"].values == te["id"].values).all()
    for c in go.columns[1:]:
        add("gp_" + c, go[c].values, gt[c].values, "goodpjw live")
def l_sa():   # sachith7, live version
    d = find_dir("s6e10-stack-oof-predictions")
    for f in sorted(glob.glob(f"{d}/**/*.npz", recursive=True)):
        z = np.load(f)
        if "oof" in z and "test" in z:
            add("sa_" + os.path.basename(f)[:-4], z["oof"], z["test"], "sachith7 live")
def l_ab():   # abdullahsafwan333: 15-fold x 3-seed TabPFN-3.5 variants + CatBoost/XGB
    d = find_dir("oof-dataset")
    for m in ["tabpfn_catfd10", "tabpfn_raw", "tabpfn_te_cnt", "cat_v3", "xgb_v3"]:
        add("ab_" + m, by_id(pd.read_csv(f"{d}/{m}_oof.csv"), tr["id"], "pred"),
            by_id(pd.read_csv(f"{d}/{m}_test.csv"), te["id"], "pred"), "abdullah")
def l_kx():   # kratosyan 10-fold route + original-teacher + aux members
    d = find_dir("s6e10-xgboost-realmlp-route-id-teacher")
    for f in sorted(glob.glob(f"{d}/**/*_route_ogaux.npz", recursive=True)):
        z = np.load(f); add("kx_" + os.path.basename(f)[:-4], z["oof"], z["test"], "kratosyan10f")
def l_hg():
    d = find_dir("single-catboost-eda-ps6e10")
    add("hg_cat", np.load(glob.glob(f"{d}/**/oof_train.npy", recursive=True)[0]),
        np.load(glob.glob(f"{d}/**/oof_test.npy", recursive=True)[0]), "hermengardo")
def l_dp():
    d = find_dir("s6e10-numeric-keys-catboost-ctr")
    o = pd.read_csv(glob.glob(f"{d}/**/oof_predictions.csv", recursive=True)[0])
    tp, n = np.zeros(NTE), 0
    for f in sorted(glob.glob(f"{d}/**/catboost_numeric_ctr_fold*.npz", recursive=True)):
        z = np.load(f); assert (z["test_ids"] == te["id"].values).all(); tp += z["test_pred"]; n += 1
    assert n == 5, n
    add("dp_catctr", by_id(o, tr["id"], "catboost_numeric_ctr"), tp / n, "denpugovkin")
def l_yk():
    d = find_dir("ps-s6-e10-realmlp-pytabkit")
    add("yk_realmlp", by_id(pd.read_csv(f"{d}/oof_preds.csv"), tr["id"], "satisfaction"),
        by_id(pd.read_csv(f"{d}/submission.csv"), te["id"], "satisfaction"), "yekenot")
def l_st():   # sadamtorres artifacts + 2 original-data teacher predictions
    d = find_dir("ps-s6e10-airline-satisfaction-artifacts")
    for f in sorted(glob.glob(f"{d}/**/preds_*.npz", recursive=True)):
        z = np.load(f); add("st_" + os.path.basename(f)[6:-4], z["oof"], z["test"], "sadamtorres")
    for f in ["orig_cat_pred", "orig_model_pred"]:
        z = np.load(glob.glob(f"{d}/**/{f}.npz", recursive=True)[0]); add("st_" + f, z["train"], z["test"], "orig teacher")
def l_am():
    d = find_dir("s6e10-the-original-prior-stack-v5")
    z = np.load(glob.glob(f"{d}/**/oof_artifacts.npz", recursive=True)[0])
    for k in ["lgbm_champion", "lgbm_te", "lgbm_te_rows", "xgb_gpu", "catboost_gpu"]:
        add("am_" + k, z["oof_" + k], z["test_" + k], "amanatar v5")
def l_kk():
    d = find_dir("s6e10-encodings-catboost-realmlp-lb-0-961")
    o, t = pd.read_csv(f"{d}/oof_members.csv"), pd.read_csv(f"{d}/test_members.csv")
    assert (o["id"].values == tr["id"].values).all() and (t["id"].values == te["id"].values).all()
    for c in o.columns[1:]:
        add("kk_" + c, o[c].values, t[c].values, "kagankoral")
def l_stacklevel():
    d = find_dir("s6e10-route-or-distance-both-lb-0-96169")
    z = np.load(glob.glob(f"{d}/**/oof_stacks.npz", recursive=True)[0]); add("bp_stack53", z["oof53"], z["test53"], "stacklevel")
    d = find_dir("s6e10-oof")
    for k in ["02", "03"]:
        add("nj_" + k, by_id(pd.read_csv(f"{d}/{k}_blend_oof.csv"), tr["id"], "satisfaction"),
            by_id(pd.read_csv(f"{d}/{k}_submission.csv"), te["id"], "satisfaction"), "stacklevel")
def l_ours():   # Final Models 1-6; pseudo-label members (*_pl) leak and stack OOFs are skipped
    for p in sorted(OURS_DIR.glob("oof_*.npy")):
        m = p.name[4:-4]
        if m.endswith("_pl") or m.startswith("stack"):
            continue
        tp = OURS_DIR / f"test_{m}.npy"
        if tp.exists():
            add("our_" + m, np.load(p), np.load(tp), "ours")
def l_m7b():    # Final Model 7B (original-row neighbour members), only when its output is attached
    hits = glob.glob("/kaggle/input/**/results_m7b.json", recursive=True)
    assert hits, "7B output not attached (fine for v1)"
    d = Path(hits[0]).parent
    for p in sorted(d.glob("oof_*.npy")):
        m = p.name[4:-4]; add("m7b_" + m, np.load(p), np.load(d / f"test_{m}.npy"), "m7b")

for tag, fn in [("cdeotte124", npy_dir("s6e10-124-public-oof-and-test-predictions", "c124_", "cdeotte124")),
                ("cdeotte_tfm", npy_dir("s6e10-tfm-oof-and-test-predictions", "tfm_", "cdeotte tfm")),
                ("forge", npy_dir("s6e10-forge-own-pairs", "fg_", "forge")),
                ("goodpjw_live", l_gp), ("sachith7_live", l_sa), ("abdullah", l_ab), ("kratosyan10f", l_kx), ("hermengardo", l_hg),
                ("denpugovkin", l_dp), ("yekenot", l_yk), ("sadamtorres", l_st), ("amanatar_v5", l_am), ("kagankoral", l_kk),
                ("stacklevel", l_stacklevel), ("ours", l_ours), ("m7b", l_m7b)]:
    safe(tag, fn)
tick(f"{len(OOF)} raw members | " + str(pd.Series(SRC).value_counts().to_dict()))
''')

md("""
## 2. Logits, sanity checks, de-duplication
Probabilities become clipped logits; pairs that are already logits/margins are used as they are (clipped at ±30).
A member is dropped if its OOF AUC is below 0.90 (misaligned/broken) or if its test logits correlate below 0.90 with the median member's
test logits (wrong test row order). Pairs with OOF correlation above 0.99999 are duplicates (the 124 snapshot overlaps the live libraries): the weaker one goes.
""")
code(r'''
def to_z(o, t):
    if o.min() >= 0 and o.max() <= 1 and t.min() >= 0 and t.max() <= 1:
        o, t = np.clip(o, 1e-6, 1 - 1e-6), np.clip(t, 1e-6, 1 - 1e-6)
        o, t = np.log(o / (1 - o)), np.log(t / (1 - t))
    return np.clip(o, -30, 30).astype(np.float32), np.clip(t, -30, 30).astype(np.float32)

names = list(OOF)
Z = np.empty((NTR, len(names)), np.float32); ZT = np.empty((NTE, len(names)), np.float32)
for i, n in enumerate(names):
    Z[:, i], ZT[:, i] = to_z(OOF[n], TEST[n])
del OOF, TEST
SINGLE = np.array([roc_auc_score(y, Z[:, i]) for i in range(len(names))])
med_t = np.median((ZT - ZT.mean(0)) / (ZT.std(0) + 1e-9), axis=1)
TCORR = np.array([np.corrcoef(ZT[:, i], med_t)[0, 1] for i in range(len(names))])
DROP = {}
for i, n in enumerate(names):
    if SINGLE[i] < 0.90:   # weak-but-diverse members (e.g. small foundation models) stay; misaligned ones score ~0.5
        DROP[n] = f"oof auc {SINGLE[i]:.5f}"
    elif not TCORR[i] >= 0.90:
        DROP[n] = f"test corr {TCORR[i]:.3f}"
print("dropped by sanity:", DROP)
keep = [i for i, n in enumerate(names) if n not in DROP]

# exact / near duplicates: correlation of standardised OOF logits
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
A = torch.tensor(Z[:, keep], device=dev)
A = (A - A.mean(0)) / (A.std(0) + 1e-9)
CORR = ((A.T @ A) / (NTR - 1)).cpu().numpy(); del A
if dev == "cuda":
    torch.cuda.empty_cache()
order = sorted(range(len(keep)), key=lambda j: -SINGLE[keep[j]])
alive, DUP = [], {}
for j in order:
    hit = next((a for a in alive if CORR[j, a] > 0.99999), None)
    if hit is None:
        alive.append(j)
    else:
        DUP[names[keep[j]]] = names[keep[hit]]
cols = sorted(keep[j] for j in alive)
print(f"duplicates removed: {len(DUP)}")
NAMES = [names[i] for i in cols]
Z, ZT = np.ascontiguousarray(Z[:, cols]), np.ascontiguousarray(ZT[:, cols])
MEM = pd.DataFrame({"member": NAMES, "source": [SRC[n] for n in NAMES], "oof_auc": SINGLE[cols]})
print(len(NAMES), "members after cleaning |", MEM["source"].value_counts().to_dict())
print(MEM.sort_values("oof_auc", ascending=False).head(15).to_string(index=False))
tick("matrix ready")
''')

md("""
## 3. Logistic-regression stack, C measured by nested CV
cuML (GPU) when available, otherwise scikit-learn. Each row's stack value comes from a stacker that never saw that row.
""")
code(r'''
try:
    from cuml.linear_model import LogisticRegression as cuLR
    def make_lr(C):
        return cuLR(penalty="l2", C=C, fit_intercept=True, solver="qn", max_iter=3000, tol=1e-7, output_type="numpy", verbose=False)
    ENGINE = "cuml"
except Exception:
    from sklearn.linear_model import LogisticRegression as skLR
    def make_lr(C):
        return skLR(C=C, max_iter=3000)
    ENGINE = "sklearn"
def lr_margin(m, X):
    p = np.clip(np.asarray(m.predict_proba(X))[:, 1].astype(np.float64), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))

def score(o):
    return float(roc_auc_score(y, o)), [round(float(roc_auc_score(y[b], o[b])), 6) for _, b in META]
RES, STK_OOF, STK_TEST = {}, {}, {}
def lr_nested(cols_idx, C, tag):
    X = Z[:, cols_idx]; o = np.zeros(NTR); coefs = []
    for a, b in META:
        m = make_lr(C).fit(X[a], y[a]); o[b] = lr_margin(m, X[b]); coefs.append(np.ravel(m.coef_))
    cv, fl = score(o); RES[tag] = dict(cv=cv, folds=fl, C=C, n=len(cols_idx), engine=ENGINE)
    tick(f"{tag:28s} nested CV {cv:.6f}  folds {fl}")
    return o, np.mean(coefs, 0)

ALL = list(range(len(NAMES)))
GRID = {}
for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]:
    try:
        o, cf = lr_nested(ALL, C, f"lr_C{C}"); GRID[C] = (RES[f"lr_C{C}"]["cv"], o, cf)
    except Exception:
        (OUT / f"error_lr_C{C}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
BEST_C = max(GRID, key=lambda c: GRID[c][0])
STK_OOF["lr"] = GRID[BEST_C][1]
m = make_lr(BEST_C).fit(Z, y); STK_TEST["lr"] = lr_margin(m, ZT)
MEM["lr_coef"] = GRID[BEST_C][2]
RES["lr_best"] = dict(C=BEST_C, cv=GRID[BEST_C][0])
print(f"best C = {BEST_C} | CV {GRID[BEST_C][0]:.6f} | engine {ENGINE}")
print(MEM.reindex(MEM["lr_coef"].abs().sort_values(ascending=False).index).head(20).to_string(index=False))

# leave-one-source-out: which libraries carry the stack (diagnostic only, at the best C)
LOSO = {}
for s in (MEM["source"].unique() if ENGINE == "cuml" else []):   # 100 extra fits: only on the GPU solver
    idx = [i for i in ALL if MEM["source"].iloc[i] != s]
    try:
        o, _ = lr_nested(idx, BEST_C, f"loso_{s}"); LOSO[s] = RES[f"loso_{s}"]["cv"] - GRID[BEST_C][0]
    except Exception:
        pass
print("CV change when a source is removed (negative = the source helps):", {k: round(v, 6) for k, v in sorted(LOSO.items(), key=lambda kv: kv[1])})
json.dump(dict(results=RES, loso=LOSO), open(OUT / "results_m7a.json", "w"), indent=1, default=str)
''')

md("""
## 4. XGBoost meta-learner (logits only, and logits + 7 raw context columns)
Shallow, heavily regularised; early stopping uses a 10% split of each meta-training part only, so the meta-validation fold stays untouched.
Test = mean of the 5 fold models (margins).
""")
code(r'''
import xgboost as xgb
full = pd.concat([tr.drop(columns=["satisfaction"]), te], ignore_index=True)
ctx = pd.DataFrame({c: full[c].astype("category").cat.codes.astype(np.float32) for c in ["Type of Travel", "Class", "Customer Type"]})
for c in ["Online boarding", "Inflight wifi service", "Age"]:
    ctx[c] = full[c].astype(np.float32)
ctx["route_cnt"] = full["Flight Distance"].map(full["Flight Distance"].value_counts()).astype(np.float32)
CTX, CTXT = ctx.values[:NTR], ctx.values[NTR:]
XP = dict(n_estimators=4000, learning_rate=0.03, max_depth=4, min_child_weight=200, subsample=0.8, colsample_bytree=0.5,
          reg_lambda=10.0, reg_alpha=1.0, tree_method="hist", device="cuda", eval_metric="logloss", early_stopping_rounds=150,
          max_bin=256, random_state=0)
def xgb_nested(X, XT_, tag):
    o, t, its = np.zeros(NTR), np.zeros(NTE), []
    for a, b in META:
        ai = np.random.default_rng(0).permutation(a); cut = int(len(ai) * 0.9)
        m = xgb.XGBClassifier(**XP).fit(X[ai[:cut]], y[ai[:cut]], eval_set=[(X[ai[cut:]], y[ai[cut:]])], verbose=False)
        its.append(int(m.best_iteration))
        o[b] = m.predict(X[b], output_margin=True); t += m.predict(XT_, output_margin=True) / len(META)
    cv, fl = score(o); RES[tag] = dict(cv=cv, folds=fl, iterations=its)
    tick(f"{tag:28s} nested CV {cv:.6f}  folds {fl}  its {its}")
    STK_OOF[tag], STK_TEST[tag] = o, t
for tag, X, XT_ in [("xgb_meta", Z, ZT), ("xgb_meta_ctx", np.hstack([Z, CTX]), np.hstack([ZT, CTXT]))]:
    try:
        xgb_nested(X, XT_, tag)
    except Exception:
        (OUT / f"error_{tag}.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
json.dump(dict(results=RES, loso=LOSO), open(OUT / "results_m7a.json", "w"), indent=1, default=str)
''')

md("## 5. Blends, choice by nested CV, submissions")
code(r'''
BL = {"lr": (STK_OOF["lr"], STK_TEST["lr"])}
for g in [k for k in STK_OOF if k.startswith("xgb")]:
    for w in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]:
        BL[f"lr+{g}*{w}"] = ((1 - w) * STK_OOF["lr"] + w * STK_OOF[g], (1 - w) * STK_TEST["lr"] + w * STK_TEST[g])
CVS = {k: score(v[0])[0] for k, v in BL.items()}
for k, v in sorted(CVS.items(), key=lambda kv: -kv[1])[:12]:
    print(f"{k:28s} nested CV {v:.6f}")
BEST = max(CVS, key=CVS.get)
RES["choice"] = dict(best=BEST, best_cv=CVS[BEST], lr_cv=CVS["lr"], blends=CVS)
sample = pd.read_csv(f"{COMP}/sample_submission.csv")
assert (sample["id"].values == te["id"].values).all()
for fname, key in [("submission_best.csv", BEST), ("submission_lr.csv", "lr")]:
    p = 1 / (1 + np.exp(-BL[key][1]))
    sub = sample[["id"]].copy(); sub["satisfaction"] = p; sub.to_csv(OUT / fname, index=False)
    print(fname, key, f"CV {CVS[key]:.6f}", sub.shape, round(float(p.mean()), 5))
for k in STK_OOF:
    np.save(OUT / f"oof_stack7a_{k}.npy", STK_OOF[k].astype(np.float32)); np.save(OUT / f"test_stack7a_{k}.npy", STK_TEST[k].astype(np.float32))
MEM.to_csv(OUT / "members_m7a.csv", index=False)
json.dump(dict(results=RES, loso=LOSO, dropped=DROP, duplicates=DUP, skipped=SKIPPED, n_members=len(NAMES),
               sources=MEM["source"].value_counts().to_dict(), total_seconds=round(time.time() - T0, 1)),
          open(OUT / "results_m7a.json", "w"), indent=1, default=str)
tick(f"done | best {BEST} CV {CVS[BEST]:.6f} | pure LR CV {CVS['lr']:.6f}")
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("kaggle_push"); out.mkdir(exist_ok=True)
nbf.write(nb, out / "Final_Model_7A_WholeBoard.ipynb")
nbf.write(nb, Path(__file__).with_name("Final_Model_7A_WholeBoard.ipynb"))
print("written")
