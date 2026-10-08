"""Targeted test of the three cells changed after the last full smoke run:
the LightGBM-diversity cell, the submission-writing cell, and the summary cell.

Exercised with a mocked namespace (including a real sample_submission.csv) so
the branches that only fire when oof_lgb.npy exists are actually covered.
"""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

NB = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\Model 4\Model 4_MLP.ipynb"
LOCAL = r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\data"

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)
code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

N = 5000
rng = np.random.default_rng(0)
y = (rng.random(N) < 0.4436).astype(np.int8)
oof_mlp = np.clip(0.44 + (y - 0.44) * 0.9 + rng.normal(0, 0.05, N), 1e-6, 1 - 1e-6)
oof_lgb = np.clip(0.44 + (y - 0.44) * 1.0 + rng.normal(0, 0.05, N), 1e-6, 1 - 1e-6)
test_final = np.clip(0.44 + rng.normal(0, 0.1, 3000), 1e-6, 1 - 1e-6)

tmp = tempfile.mkdtemp()
# a real sample_submission, deliberately SHUFFLED id order to exercise the
# realign branch that used to be an assert
ids = np.arange(3000)
shuffled = rng.permutation(3000)
ref = pd.DataFrame({"id": ids[shuffled], "satisfaction": 0.44357272006117476})
SUB = os.path.join(tmp, "sample_submission.csv")
ref.to_csv(SUB, index=False)

np.save(os.path.join(tmp, "oof_lgb.npy"), oof_lgb.astype(np.float32))

from sklearn.metrics import roc_auc_score, log_loss, accuracy_score
EPS = 1e-7
OOF = np.clip(oof_mlp, EPS, 1 - EPS)
auc_oof = roc_auc_score(y, OOF)
ll_oof = log_loss(y, OOF)
ll_cal = log_loss(y, OOF)
acc_oof = accuracy_score(y, (oof_mlp >= 0.5).astype(int))
LR_BASELINE, LR_LOGLL, LR_ACC = 0.9493, 0.2692, 0.9110

ns = dict(
    __name__="__main__", np=np, pd=pd, os=os, y=y, oof_mlp=oof_mlp,
    roc_auc_score=roc_auc_score, log_loss=log_loss, accuracy_score=accuracy_score,
    OOF=OOF, EPS=EPS, test_final=test_final, SUB_PATH=SUB,
    ID_COL="id", TARGET="satisfaction",
    test=pd.DataFrame({"id": ids}),
    BACKEND="numpy", DEVICE="cpu", N_IN=128, N_SPLITS=5, SEED=42,
    TRAIN_ROWS=N, TEST_ROWS=3000,
    SEEDS=[42, 1337], auc_oof=auc_oof, ll_oof=ll_oof, ll_cal=ll_cal,
    acc_oof=acc_oof, LR_BASELINE=LR_BASELINE, LR_LOGLL=LR_LOGLL, LR_ACC=LR_ACC,
)
# point the /kaggle/working paths at the temp dir
patched = []
for src in code_cells:
    s = src.replace('WORK = "/kaggle/working"', 'WORK = %r' % tmp)
    s = s.replace('WORK_LGB = "/kaggle/working/oof_lgb.npy"',
                  'WORK_LGB = %r' % os.path.join(tmp, "oof_lgb.npy"))
    patched.append(s)

targets = [i for i, s in enumerate(code_cells)
           if "WORK_LGB" in s or 'WORK = "/kaggle/working"' in s
           or "MODEL 4 — MLP — FINAL SUMMARY" in s]
print("testing cells:", targets)
for i in targets:
    print("\n## CELL %d" % i)
    exec(compile(patched[i], "<cell %d>" % i, "exec"), ns)

sub = ns["sub"]
assert list(sub.columns) == ["id", "satisfaction"]
assert len(sub) == 3000
# the notebook realigns to sample_submission's id order, which is shuffled here
assert (sub["id"].to_numpy() == np.arange(3000)[shuffled]).all(), \
    "ids not realigned to sample_submission order"
assert sub["id"].is_unique
assert sub["satisfaction"].between(0, 1, inclusive="neither").all()
for f in ("oof_mlp.npy", "test_mlp.npy", "y_train.npy", "submission.csv"):
    p = os.path.join(tmp, f)
    assert os.path.exists(p) and os.path.getsize(p) > 0, f
# the real submission name, per INTERFACE.md
assert not os.path.exists(os.path.join(tmp, "submission_mlp.csv")), \
    "wrote a non-contract submission name"
assert np.load(os.path.join(tmp, "oof_mlp.npy")).shape == (N,)
assert np.load(os.path.join(tmp, "y_train.npy")).shape == (N,)
print("\nTAIL CELL TEST PASSED: id realignment, contract artifacts written, summary printed")