"""Builds Final_Model_6D_FinalStack.ipynb. Run: python build_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Final Model 6D — final stack: Model 6A's library stack + 10-fold members (6B) + TabM / kNN members (6C)

Same members as 6A (from `member_list_6a.json`), plus the new members, added greedily by nested CV (gain >= +0.00001 and up in >= 4 of 5 meta folds).
Credits as in 6A: kratosyan (loader), goodpjw2008, busyaprime, megayak, dariushafshar, arhancanli12, sachith7, hemingweb, samanyu1808, mitudru, wangxintong111, thisray, teejmahal20.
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

md("## 2. Restrict to 6A's member list and add the 6B / 6C members")
code("""
ML = json.load(open(glob.glob('/kaggle/input/**/member_list_6a.json', recursive=True)[0]))
KEEP = [n for n in ML["members"] if n in OOF]
missing = [n for n in ML["members"] if n not in OOF]
print("6A members:", len(ML["members"]), "| loaded:", len(KEEP), "| missing:", missing)
d = Path(glob.glob('/kaggle/input/**/fold_ids_m1.npy', recursive=True)[0]).parent
NEW_B = ["xgb_tuned_k10", "cat_k10", "realmlp_fe_k10_s0", "realmlp_fe_k10_s1", "realmlp_pub_k10"]
NEW_C = ["xgb_knn_k10", "tabm_fe_k10_s0"]
NEW = []
for n in NEW_B + NEW_C:
    try:
        add(f"m6_{n}", np.load(d / f"oof_{n}.npy"), np.load(d / f"test_{n}.npy"), "m6b" if n in NEW_B else "m6c"); NEW.append(f"m6_{n}")
    except Exception:
        (OUT / f"error_load_{n}.txt").write_text(traceback.format_exc()); print("missing", n)
SINGLE = {n: float(roc_auc_score(y, OOF[n])) for n in KEEP + NEW}
print({n: round(SINGLE[n], 6) for n in NEW})
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
Z, ZT = {}, {}
for n in KEEP + NEW:
    if OOF[n].min() >= 0 and OOF[n].max() <= 1:
        Z[n], ZT[n] = logit(OOF[n]).astype(np.float32), logit(TEST[n]).astype(np.float32)
    else:
        m, s = OOF[n].mean(), OOF[n].std(); Z[n], ZT[n] = ((OOF[n] - m) / s).astype(np.float32), ((TEST[n] - m) / s).astype(np.float32)
""")

md("## 3. Nested-CV stacks and greedy acceptance")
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
C0 = ML["C"]
RES, LOG = {}, []
o = nested(KEEP, C0); cv, fl = score(o); RES["base_6A"] = dict(cv=cv, folds=fl, n=len(KEEP), C=C0, oof=o)
print(f"base_6A n={len(KEEP)} CV {cv:.6f} (6A reported ~0.962055)", flush=True)

cur, best = list(KEEP), RES["base_6A"]
for n in sorted(NEW, key=lambda n: -SINGLE[n]):
    o = nested(cur + [n], C0); cv, fl = score(o)
    gain = cv - best["cv"]; up = int((np.array(fl) > np.array(best["folds"])).sum()); ok = gain >= 0.00001 and up >= 4
    LOG.append(dict(member=n, single=SINGLE[n], gain=gain, folds_up=up, accepted=ok))
    print(f"  + {n:26s} single {SINGLE[n]:.6f} gain {gain:+.6f} folds up {up}/5 -> {'ACCEPT' if ok else 'reject'}", flush=True)
    if ok:
        cur = cur + [n]; best = dict(cv=cv, folds=fl, n=len(cur), C=C0, oof=o)
ACCEPT = [n for n in cur if n not in KEEP]
print("accepted:", ACCEPT)

# lever checks (forced, not gated)
for tag, add_ in [("lever_b", [n for n in NEW if SRC[n] == "m6b"]), ("lever_c", [n for n in NEW if SRC[n] == "m6c"]), ("all_new", NEW)]:
    o = nested(KEEP + add_, C0); cv, fl = score(o); RES[tag] = dict(cv=cv, folds=fl, n=len(KEEP) + len(add_), C=C0, oof=o, members=add_)
    print(f"{tag:10s} CV {cv:.6f} ({cv - RES['base_6A']['cv']:+.6f} vs base)", flush=True)

# final: accepted set, small C grid
for C in (1.0, 0.1, 0.02):
    o = nested(cur, C); cv, fl = score(o); RES[f"final_C{C}"] = dict(cv=cv, folds=fl, n=len(cur), C=C, oof=o, members=ACCEPT)
    print(f"final C={C}: CV {cv:.6f} folds {np.round(fl, 5).tolist()}", flush=True)
FINAL = max([k for k in RES if k.startswith("final_")], key=lambda k: RES[k]["cv"])
print("final:", FINAL, round(RES[FINAL]["cv"], 6))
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
WEIGHTS = {}
for tag, cols, C in [("final", cur, RES[FINAL]["C"]), ("lever_b", KEEP + RES["lever_b"]["members"], C0), ("lever_c", KEEP + RES["lever_c"]["members"], C0),
                     ("all_new", KEEP + NEW, C0), ("base_6A", KEEP, C0)]:
    t, w = fit_test(cols, C); WEIGHTS[tag] = w
    write_sub(1 / (1 + np.exp(-t)), f"sub_6D_{tag}.csv")
write_sub(pd.read_csv(OUT / "sub_6D_final.csv")["satisfaction"].values, "submission.csv")
newW = {k: v for k, v in WEIGHTS["all_new"].items() if k in NEW}
json.dump(dict(base_cv=RES["base_6A"]["cv"], n_base=len(KEEP), missing=missing, single={n: SINGLE[n] for n in NEW}, greedy=LOG, accepted=ACCEPT, final=FINAL,
               stacks={k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in RES.items()}, weights_new_in_all_new=newW,
               spearman_vs_our_xgb={n: float(pd.Series(OOF[n]).corr(pd.Series(OOF["our_xgb_m1"]), method="spearman")) for n in NEW},
               seconds=round(time.time() - T0, 1)), open(OUT / "results_m6d.json", "w"), indent=1, default=str)
print("total", round(time.time() - T0), "s")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_6D_FinalStack.ipynb"))
print("written")
