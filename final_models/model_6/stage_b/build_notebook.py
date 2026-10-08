"""Builds Final_Model_6B_TenFold.ipynb. Run: python build_notebook.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common_cells as cc

exec(cc.head("Final Model 6B — 10-fold re-training of our strongest members",
             "Models trained on 90% of the rows per fold (instead of 80%) and averaged over 10 test predictions: the lever that gave sachith7's members about +0.0001 "
             "in kratosyan's study. Same features and teachers as Models 1-5; folds `StratifiedKFold(10, shuffle=True, random_state=42)`."))

md("## 4. Common code (features, 10-fold runner, fit functions)")
code(cc.COMMON + '\nRESFILE = "results_m6b.json"\n')

md("""
## 5. Members (cheapest first; each saved as soon as it finishes)
`xgb_tuned_k10`, `cat_k10`, `realmlp_fe_k10_s0`, `realmlp_fe_k10_s1`, `realmlp_pub_k10` (the public RealMLP recipe on raw columns + categorical twins).
""")
code("""
run_cv("xgb_tuned_k10", fit_xgb(**XGB_TUNED), XT)
run_cv("cat_k10", fit_cat, XT)
run_cv("realmlp_fe_k10_s0", fit_nn(seed=0), X_fe)
run_cv("realmlp_fe_k10_s1", fit_nn(seed=1), X_fe)
X_pub, cats_pub = nn_frame(base_frame())
for c in X_pub.columns:
    if X_pub[c].dtype == "float64":
        X_pub[c] = X_pub[c].astype(np.float32)
run_cv("realmlp_pub_k10", fit_nn(seed=42, n_epochs=3, cats=cats_pub), X_pub, te_flag=False)
dump_results()
print({k: round(v["oof_auc"], 6) for k, v in RESULTS.items() if "oof_auc" in v}, "| total", round((time.time() - T_START) / 60, 1), "min")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("Final_Model_6B_TenFold.ipynb"))
print("written")
