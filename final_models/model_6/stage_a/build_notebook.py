"""Builds Final_Model_6A_Library.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 6A — our members + every public OOF library, nested-CV stack

**Playground S6E10 · metric ROC AUC.** Model 5 showed that more copies of our own members add nothing. The field has published many
out-of-fold libraries on the same folds (`StratifiedKFold(5, shuffle=True, random_state=42)`). This notebook stacks ours with all of them
using a logistic regression on logits, scored with a **nested** CV (meta folds `StratifiedKFold(5, shuffle=True, random_state=7)`), prunes sources
that hurt, and removes blends/duplicates. Nothing is trained here (CPU).

## Credits (almost all members are other people's public work; please upvote them)
The loader follows **kratosyan**'s *S6E10 | Stacking every public OOF library* (https://www.kaggle.com/code/kratosyan/s6e10-stacking-every-public-oof-library).
Sources: **goodpjw2008** Part 8 (48 members), **busyaprime** (5 members, via kratosyan's dataset), **megayak** (OOF library, honest stack),
**dariushafshar** (golem library), **arhancanli12**, **sachith7** (22 members, 10 on 10 folds), **hemingweb** and **samanyu1808** (TabPFN-3.5 outputs),
**mitudru**, **wangxintong111**, **thisray**; the original data by **teejmahal20**. Ours: 8 members from Models 1-3 and RealMLP-B on folds seed 2026.
najiama's blends are excluded (they are blends of other members).
""")

code("""
import glob, json, os, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
T0 = time.time(); OUT = Path("/kaggle/working")

def find_dir(slug):
    # works with /kaggle/input/<slug> and /kaggle/input/{datasets,notebooks,competitions}/<owner>/<slug>
    hits = [p for p in glob.glob(f'/kaggle/input/**/{slug}', recursive=True) if os.path.isdir(p)]
    assert hits, f'input not attached: {slug}'
    return sorted(hits, key=len)[0]

COMP = find_dir('playground-series-s6e10')
tr = pd.read_csv(f'{COMP}/train.csv', usecols=['id', 'satisfaction']); te = pd.read_csv(f'{COMP}/test.csv', usecols=['id'])
y = tr['satisfaction'].astype(int).values; NTR = len(y)
OOF, TEST, SRC, SKIPPED = {}, {}, {}, {}

def add(name, o, t, src):
    o, t = np.asarray(o, float), np.asarray(t, float)
    assert o.shape == (NTR,) and t.shape == (len(te),), (name, o.shape, t.shape)
    assert np.isfinite(o).all() and np.isfinite(t).all(), name
    OOF[name], TEST[name], SRC[name] = o, t, src

def by_id(df, ids, col):
    return df.set_index('id')[col].loc[ids].values

def safe(tag, fn):
    n0 = len(OOF)
    try:
        fn()
        print(f"{tag:28s} +{len(OOF) - n0} members", flush=True)
    except Exception:
        SKIPPED[tag] = traceback.format_exc().strip().splitlines()[-1]
        (OUT / f"error_load_{tag}.txt").write_text(traceback.format_exc()); print(f"{tag:28s} SKIPPED: {SKIPPED[tag]}", flush=True)
""")

md("## 1. Load every library (a failing library is skipped and recorded)")
code("""
def lib_goodpjw():
    d = find_dir('s6e10-tabpfn-route-categories-lb-0-96160')
    go, gt = pd.read_csv(f'{d}/oof_members.csv'), pd.read_csv(f'{d}/test_members.csv')
    assert (go['id'].values == tr['id'].values).all() and (gt['id'].values == te['id'].values).all()
    for c in go.columns[1:]:
        add('gp_' + c, go[c].values, gt[c].values, 'goodpjw P8')

def lib_megayak():
    d = find_dir('s6e10-oof-library')
    mo, mt = pd.read_parquet(f'{d}/oof_predictions.parquet'), pd.read_parquet(f'{d}/test_predictions.parquet')
    assert (mo['id'].values == tr['id'].values).all() and (mt['id'].values == te['id'].values).all()
    groups = {}
    for c in mo.columns:
        if c in ('id', 'fold', 'satisfaction'):
            continue
        groups.setdefault(c.rsplit('_s', 1)[0] if c.startswith('realmlp') else c, []).append(c)
    for g, cols in groups.items():
        add('mg_' + g, mo[cols].mean(1).values, mt[cols].mean(1).values, 'megayak')

def lib_golem():
    d = find_dir('s6e10-golem-oof-library')
    for k in 'abcdefghijklmn':
        add('gl_' + k, np.load(f'{d}/oof_{k}.npy'), np.load(f'{d}/test_{k}.npy'), 'golem')

def lib_arhan():
    d = find_dir('s6e10-oof-test-predictions')
    ao, at = pd.read_parquet(f'{d}/oof_predictions.parquet'), pd.read_parquet(f'{d}/test_predictions.parquet')
    assert (ao['id'].values == tr['id'].values).all() and (at['id'].values == te['id'].values).all()
    for c in ['lgb_5f', 'xgb_5f', 'cat_5f', 'realmlp_5f']:
        add('ar_' + c, ao[c].values, at[c].values, 'arhancanli12')

def lib_sachith():
    d = find_dir('s6e10-stack-oof-predictions')
    for f in sorted(glob.glob(f'{d}/*.npz')):
        z = np.load(f); add('sa_' + os.path.basename(f)[:-4], z['oof'], z['test'], 'sachith7')

def lib_tabpfn():
    for nm, slug in [('pfn_samanyu_route_og', 's6e10-tabpfn-route-og'), ('pfn_samanyu_seeds', 's6e10-tabpfn-seeds'),
                     ('pfn_hemingweb_raw', 's6e10-exp01-tabpfn35-full-context')]:
        try:
            d = find_dir(slug)
            add(nm, by_id(pd.read_csv(f'{d}/oof_exp01_tabpfn35.csv'), tr['id'], 'pred'),
                by_id(pd.read_csv(f'{d}/test_exp01_tabpfn35.csv'), te['id'], 'satisfaction'), 'TabPFN outputs')
        except Exception:
            SKIPPED[nm] = traceback.format_exc().strip().splitlines()[-1]; print(nm, "SKIPPED", SKIPPED[nm])

def lib_mitudru():
    d = find_dir('s6e10-analysis-first-equality-blocks-stack')
    mo2 = pd.read_parquet(f'{d}/oof_predictions.parquet').set_index('id').loc[tr['id']]
    mt2 = pd.read_parquet(f'{d}/test_predictions.parquet').set_index('id').loc[te['id']]
    for c in mo2.columns:
        add('mi_' + c, mo2[c].values, mt2[c].values, 'mitudru')

def lib_wang():
    for slug, c in [('s6e10-catboost-rating-crosses-cv-0-96080', 'rating_segments'), ('s6e10-lightgbm-context-stats-cv-0-96065', 'context_numeric')]:
        try:
            d = find_dir(slug)
            add('wx_' + c, by_id(pd.read_parquet(f'{d}/oof_predictions.parquet'), tr['id'], c),
                by_id(pd.read_parquet(f'{d}/test_predictions.parquet'), te['id'], c), 'wangxintong111')
        except Exception:
            SKIPPED['wx_' + c] = traceback.format_exc().strip().splitlines()[-1]; print(c, "SKIPPED", SKIPPED['wx_' + c])

def lib_thisray_honest():
    for slug, tag in [('s6e10-xgb-realmlp-catboost-lb-0-96123', 'thisray'), ('s6e10-honest-oof-stack', 'megayak honest')]:
        try:
            d = find_dir(slug)
            o = pd.read_csv(f'{d}/oof_members.csv').set_index('id').loc[tr['id']]
            t = pd.read_csv(f'{d}/test_members.csv').set_index('id').loc[te['id']]
            for c in t.columns:
                add(f'{tag.split()[0][:2]}{"h" if "honest" in tag else ""}_{c}', o[c].values, t[c].values, tag)
        except Exception:
            SKIPPED[tag] = traceback.format_exc().strip().splitlines()[-1]; print(tag, "SKIPPED", SKIPPED[tag])

def lib_busyaprime():
    d = find_dir('s6e10-busyaprime-five-members-oof')
    for f in sorted(glob.glob(f'{d}/bp_*.npz')):
        z = np.load(f); add(os.path.basename(f)[:-4], z['oof'], z['test'], 'busyaprime')

def lib_ours():
    d = Path(glob.glob('/kaggle/input/**/fold_ids_m1.npy', recursive=True)[0]).parent
    for n in ["xgb_m1", "realmlp_pub", "realmlp_fe", "lgb_m3", "cat_m3", "xgb_bin4096", "xgb_d10", "xgb_tuned", "realmlp_fe_f2026"]:
        add(f"our_{n}", np.load(d / f"oof_{n}.npy"), np.load(d / f"test_{n}.npy"), "ours")

for tag, fn in [("goodpjw", lib_goodpjw), ("megayak", lib_megayak), ("golem", lib_golem), ("arhancanli12", lib_arhan), ("sachith7", lib_sachith),
                ("tabpfn_outputs", lib_tabpfn), ("mitudru", lib_mitudru), ("wangxintong111", lib_wang), ("thisray_honest", lib_thisray_honest),
                ("busyaprime", lib_busyaprime), ("ours", lib_ours)]:
    safe(tag, fn)
print(len(OOF), "members |", pd.Series(SRC).value_counts().to_dict(), "| skipped:", list(SKIPPED))
""")

md("## 2. Clean the pool: blends and duplicates out")
code("""
SINGLE = {n: float(roc_auc_score(y, OOF[n])) for n in OOF}
blends = [n for n in OOF if SINGLE[n] > 0.9618]            # a single model above 0.9618 is a blend/stack, not a base member
for n in blends:
    print("drop blend:", n, round(SINGLE[n], 6), SRC[n]); SKIPPED["blend:" + n] = round(SINGLE[n], 6)
pool = [n for n in OOF if n not in blends]
R = np.column_stack([rankdata(OOF[n]).astype(np.float32) for n in pool]); R = (R - R.mean(0)) / R.std(0)
CORR = (R.T @ R) / len(R); del R
dups = set()
order = sorted(range(len(pool)), key=lambda i: -SINGLE[pool[i]])
for a_i, i in enumerate(order):
    if pool[i] in dups: continue
    for j in order[a_i + 1:]:
        if pool[j] not in dups and CORR[i, j] > 0.9995:
            dups.add(pool[j]); print("duplicate:", pool[j], "~", pool[i], round(float(CORR[i, j]), 5))
KEEP = [n for n in pool if n not in dups]
print("pool", len(pool), "-> keep", len(KEEP))
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
Z, ZT = {}, {}
for n in KEEP:
    if OOF[n].min() >= 0 and OOF[n].max() <= 1:
        Z[n], ZT[n] = logit(OOF[n]).astype(np.float32), logit(TEST[n]).astype(np.float32)
    else:
        m, s = OOF[n].mean(), OOF[n].std(); Z[n], ZT[n] = ((OOF[n] - m) / s).astype(np.float32), ((TEST[n] - m) / s).astype(np.float32)
""")

md("## 3. Nested-CV stacks, leave-one-source-out, pruning")
code("""
META = list(StratifiedKFold(5, shuffle=True, random_state=7).split(np.zeros(NTR), y))
def mk(C):
    try:
        return LogisticRegression(C=C, max_iter=500, solver="newton-cholesky")
    except Exception:
        return LogisticRegression(C=C, max_iter=3000)
def nested(cols, C):
    A = np.column_stack([Z[c] for c in cols]); out = np.zeros(NTR)
    for a, b in META:
        out[b] = mk(C).fit(A[a], y[a]).decision_function(A[b])
    return out
def score(o):
    return float(roc_auc_score(y, o)), [float(roc_auc_score(y[b], o[b])) for _, b in META]

RES = {}
ours64 = [n for n in KEEP if SRC[n] in ("ours", "goodpjw P8", "busyaprime") and n != "our_realmlp_fe_f2026"]
for tag, cols, C in [("ours_gp_ba", ours64, 0.05), ("all_C1", KEEP, 1.0), ("all_C0.1", KEEP, 0.1), ("all_C0.02", KEEP, 0.02)]:
    t = time.time(); o = nested(cols, C); cv, fl = score(o)
    RES[tag] = dict(cv=cv, folds=fl, n=len(cols), C=C, oof=o); print(f"{tag:12s} n={len(cols):3d} nested CV {cv:.6f}  folds {np.round(fl, 5).tolist()} ({time.time() - t:.0f}s)", flush=True)
bestC = max(("all_C1", "all_C0.1", "all_C0.02"), key=lambda k: RES[k]["cv"]); C_BEST = RES[bestC]["C"]
print("best C:", C_BEST)
LOSO = []
for s in sorted(set(SRC[n] for n in KEEP)):
    cols = [n for n in KEEP if SRC[n] != s]
    cv = score(nested(cols, C_BEST))[0]; LOSO.append(dict(source=s, members=sum(SRC[n] == s for n in KEEP), delta=cv - RES[bestC]["cv"]))
    print(f"  leave out {s:18s} ({LOSO[-1]['members']:3d}) delta {LOSO[-1]['delta']:+.6f}", flush=True)
drop = [r["source"] for r in LOSO if r["delta"] >= 0.00001]
PRUNED = [n for n in KEEP if SRC[n] not in drop]
print("sources dropped (removal improves CV):", drop)
o = nested(PRUNED, C_BEST); cv, fl = score(o)
RES["pruned"] = dict(cv=cv, folds=fl, n=len(PRUNED), C=C_BEST, oof=o); print(f"pruned n={len(PRUNED)} nested CV {cv:.6f} folds {np.round(fl, 5).tolist()}")
""")

md("## 4. Save")
code("""
def fit_test(cols, C):
    A = np.column_stack([Z[c] for c in cols]); AT = np.column_stack([ZT[c] for c in cols])
    m = mk(C).fit(A, y); return m.decision_function(AT), dict(zip(cols, m.coef_[0].round(4).tolist()))
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, "satisfaction": pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub["satisfaction"].between(0, 1).all() and not sub["satisfaction"].isna().any()
    sub.to_csv(OUT / fname, index=False)
best = max(("all_C1", "all_C0.1", "all_C0.02", "pruned"), key=lambda k: RES[k]["cv"])
cols_best = PRUNED if best == "pruned" else KEEP
tb, wb = fit_test(cols_best, RES[best]["C"])
write_sub(1 / (1 + np.exp(-tb)), "submission.csv"); write_sub(1 / (1 + np.exp(-tb)), f"sub_6A_{best}.csv")
np.save(OUT / "oof_6A_best.npy", RES[best]["oof"].astype(np.float32)); np.save(OUT / "test_6A_best.npy", tb.astype(np.float32))
wsrc = {}
for n, w in wb.items(): wsrc[SRC[n]] = wsrc.get(SRC[n], 0) + w
json.dump(dict(members=len(OOF), kept=len(KEEP), sources=pd.Series(SRC).value_counts().to_dict(), skipped=SKIPPED, blends_dropped=blends,
               stacks={k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in RES.items()}, best=best, best_C=RES[best]["C"], loso=LOSO,
               dropped_sources=drop, weight_by_source=wsrc, single={n: SINGLE[n] for n in KEEP}, seconds=round(time.time() - T0, 1)),
          open(OUT / "results_m6a.json", "w"), indent=1, default=str)
json.dump(dict(members={n: SRC[n] for n in cols_best}, best=best, C=RES[best]["C"]), open(OUT / "member_list_6a.json", "w"), indent=1)
print("best:", best, round(RES[best]["cv"], 6), "| total", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_6A_Library.ipynb"))
print("written")
