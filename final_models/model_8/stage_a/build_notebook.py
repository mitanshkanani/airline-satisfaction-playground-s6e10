"""Builds Final_Model_8A_TabICL.ipynb. Run: python build_notebook.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model_6"))
import common_cells as cc

exec(cc.head("Final Model 8A — our own foundation-model member: TabICL on the full Model 1-6 feature view",
             "In Model 7A the tabular foundation models were the most valuable source of the whole stack (removing them costs 0.00004 nested CV), "
             "because they are pretrained in-context learners and make different errors than trees and MLPs. Public TabICL members use raw or route columns; "
             "this one sees our full feature view (route profile, value counts, in-fold target encodings, original-data teacher logits). "
             "TabICL v2 is run with the whole fold-training part as context and a KV cache (as goodpjw2008 did on a T4), falling back to 250k / 100k rows if needed. "
             "Credits: TabICL (Qu et al., ICML 2025, soda-inria/tabicl), pytabkit, goodpjw2008 / kratosyan (route-ID and teacher ideas), teejmahal20 (original data)."))

md("## 4. Common code (features, runner)")
code(cc.COMMON + '\nRESFILE = "results_m8a.json"\n')

md("## 5. TabICL: install, feature view, fit function")
code(r'''
import inspect
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tabicl"], check=False)
from tabicl import TabICLClassifier
import tabicl
(OUT / "tabicl_signature.txt").write_text(getattr(tabicl, "__version__", "?") + "\n" + str(inspect.signature(TabICLClassifier.__init__)))
print("tabicl", getattr(tabicl, "__version__", "?"))

XI = base_frame(route=True, teachers=True)
for c in CATS:
    XI[c] = XI[c].astype("category").cat.codes
for c in [c for c in XI.columns if c.startswith("og_")]:
    q = XI[c].clip(1e-6, 1 - 1e-6); XI[c] = np.log(q / (1 - q))
XI = XI.astype(np.float32).fillna(0.0)
print("TabICL view:", XI.shape)

SIG = inspect.signature(TabICLClassifier.__init__).parameters
def make_icl(seed, n_est):
    kw = dict(n_estimators=n_est, random_state=seed, device="cuda", kv_cache=True, verbose=False)
    return TabICLClassifier(**{k: v for k, v in kw.items() if k in SIG})   # only arguments this tabicl version knows

def fit_icl(n_est=1, seed=0, n_ctx=None, batch=65536):
    """n_ctx=None: the whole fold-training part is the context (goodpjw2008 ran TabICL v2 this way on a T4, with kv_cache)."""
    def fit(Xa, ya, Xb, yb):
        A, yy = Xa.astype(np.float32).fillna(0.0).values, ya
        if n_ctx and n_ctx < len(A):
            idx = np.random.default_rng(seed).choice(len(A), n_ctx, replace=False); A, yy = A[idx], ya[idx]
        m = make_icl(seed, n_est); m.fit(A, yy)
        def predict(X):
            Q = X.astype(np.float32).fillna(0.0).values
            return np.concatenate([np.asarray(m.predict_proba(Q[s:s + batch]))[:, 1] for s in range(0, len(Q), batch)])
        return predict
    return fit
''')

md("""
## 6. Fold-0 screen, then the full 5-fold member
Context sizes tried in order: the whole fold-training part (560k rows), 250k, 100k; the first that runs and fits the time budget is used.
The screen predicts only the 140k validation rows; a full fold also predicts the 300k test rows (about 3.2x the query work).
""")
code(r'''
CHOSEN = None
for ctx in (None, 250000, 100000):
    r = run_cv(f"icl_screen_ctx{ctx or 'full'}", fit_icl(n_ctx=ctx), XI, folds=FOLDS, only_fold=0)
    print(f"TabICL fold-0 screen, context {ctx or 'full'}: (auc, seconds) = {r}", flush=True)
    if r and r[1] * 3.2 * 5 / 60 <= 240:
        CHOSEN = dict(ctx=ctx, screen_auc=r[0], screen_seconds=r[1], est_minutes=round(r[1] * 3.2 * 5 / 60, 1)); break
RESULTS["plan"] = CHOSEN; dump_results(); print("chosen:", CHOSEN)
if CHOSEN:
    run_cv("icl_fe", fit_icl(n_ctx=CHOSEN["ctx"], seed=0), XI, folds=FOLDS)
    if "icl_fe" in RESULTS and (time.time() - T_START) + RESULTS["icl_fe"]["seconds"] < 7.5 * 3600:
        run_cv("icl_fe_s1", fit_icl(n_ctx=CHOSEN["ctx"], seed=1), XI, folds=FOLDS)   # second seed (other feature shuffle); the stack decides
dump_results()
print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items() if "oof_auc" in v}, "| total", round((time.time() - T_START) / 60, 1), "min")
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("kaggle_push"); out.mkdir(exist_ok=True)
nbf.write(nb, out / "Final_Model_8A_TabICL.ipynb")
nbf.write(nb, Path(__file__).with_name("Final_Model_8A_TabICL.ipynb"))
print("written")
