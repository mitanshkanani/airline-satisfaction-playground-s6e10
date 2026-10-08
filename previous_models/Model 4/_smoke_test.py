"""End-to-end smoke test: run every code cell against the REAL local data.

Scale is reduced (fewer folds / seeds / epochs) purely for runtime, but the
folds, fold-scoped scaler, LR benchmark, numpy MLP training loop, OOF
assembly, calibration, npy saving and submission writing are all the real code
paths from the notebook -- only the constants are trimmed.

Usage: python _smoke_test.py [folds] [seeds] [epochs]
"""
import json
import sys
import time

import numpy as np
import pandas as pd

NB = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\Model 4\Model 4_MLP.ipynb"
LOCAL = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\data"

N_FOLDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 1
N_EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 2

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

ns = {"__name__": "__main__"}
t0 = time.time()

for i, src in enumerate(code_cells):
    if "CANDIDATE_ROOTS = [" in src:
        src = src.replace('CANDIDATE_ROOTS = [',
                          'CANDIDATE_ROOTS = [\n    r"%s",' % LOCAL, 1)
    if i == 0:
        src = src.replace("N_SPLITS   = 5", "N_SPLITS   = %d" % N_FOLDS)
        src = src.replace("SEEDS      = [42, 1337]", "SEEDS      = %s" % ([42, 1337][:N_SEEDS]))
        src = src.replace("EPOCHS     = 40", "EPOCHS     = %d" % N_EPOCHS)
        src = src.replace("ES_PATIENCE= 10", "ES_PATIENCE= %d" % max(N_EPOCHS, 2))
    print("\n" + "#" * 72)
    print("## CELL %d" % i)
    print("#" * 72)
    sys.stdout.flush()
    try:
        exec(compile(src, "<cell %d>" % i, "exec"), ns)
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nSMOKE TEST FAILED at cell %d" % i)
        sys.exit(1)
    sys.stdout.flush()

print("\n" + "=" * 72)
print("SMOKE TEST PASSED — all %d code cells ran, in %.1f min"
      % (len(code_cells), (time.time() - t0) / 60))