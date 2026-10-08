"""Run the notebook's data-validation and feature-building cells against the
REAL full-size local CSVs. No model is trained here -- this checks the facts
(row counts, positive rate, NaN counts, n_zero_digital distribution, the 128
column contract) that the notebook asserts.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

NB = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\Model 4\Model 4_MLP.ipynb"
LOCAL = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\data"

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

ns = {"__name__": "__main__"}
for i, src in enumerate(code_cells):
    if "CANDIDATE_ROOTS = [" in src:
        src = src.replace('CANDIDATE_ROOTS = [',
                          'CANDIDATE_ROOTS = [\n    r"%s",' % LOCAL, 1)
    if i == 0:
        src = src.replace("import torch\n    import torch.nn as nn", "raise ImportError")
    print("\n## CELL %d" % i)
    try:
        exec(compile(src, "<cell %d>" % i, "exec"), ns)
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nFAILED at cell %d" % i)
        sys.exit(1)
    # stop after the feature matrix is built
    if "XTE" in ns and "FEATURES" in ns and i >= 5:
        break

print("\nFEATURE CHECK OK")
print("n_features:", len(ns["FEATURES"]))
print("X:", ns["X"].shape, ns["X"].dtype)
print("nan:", np.isnan(ns["X"]).sum(), "inf:", np.isinf(ns["X"]).sum())
print("mean/std of raw X: %.4f / %.4f" % (ns["X"].mean(), ns["X"].std()))