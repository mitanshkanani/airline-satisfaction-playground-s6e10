"""Smoke-test the Model 2 notebook locally against research/../data.

Runs the real notebook cells (env, features, load, preprocess, validation,
params) with a local data root injected, then runs a SHORT CatBoost CV to prove
the Pool/cat_features plumbing works and to get a rough AUC floor.

Run: python _smoke_model_2.py
"""
import os
import sys
import time

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, "Model 2", "Model_2_CatBoost.ipynb")
LOCAL_DATA = os.path.join(ROOT, "data")

nb = nbformat.read(NB, as_version=4)
code_cells = [c.source for c in nb.cells if c.cell_type == "code"]
G = {"__name__": "__main__"}

# ---- env (0) + shared features (1), then the loader pointed locally ------
exec(compile(code_cells[0], "<nb-env>", "exec"), G)
exec(compile(code_cells[1], "<nb-feat>", "exec"), G)

loader = code_cells[2].replace(
    '"/kaggle/input",',
    '"/kaggle/input",\n    %r,' % LOCAL_DATA,
)
exec(compile(loader, "<nb-loader>", "exec"), G)

exec(compile(code_cells[3], "<nb-prep>", "exec"), G)   # preprocessing
exec(compile(code_cells[4], "<nb-valid>", "exec"), G)  # assertions
exec(compile(code_cells[5], "<nb-params>", "exec"), G)  # params

# ---- short CV: same code path, fewer iterations ---------------------------
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss

train_f, test_f, y = G["train_f"], G["test_f"], G["y"]
CAT_IDX = G["CAT_IDX"]


def make_pool(frame, label=None):
    return Pool(frame, label=label, cat_features=CAT_IDX)


params = dict(G["PARAMS"])
params.update(iterations=400, learning_rate=0.2, early_stopping_rounds=60,
              verbose=100, task_type="CPU", thread_count=-1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = __import__("numpy").zeros(len(train_f))
t0 = time.time()
for fold, (tr, va) in enumerate(skf.split(train_f, y)):
    m = CatBoostClassifier(**params)
    m.fit(make_pool(train_f.iloc[tr], y[tr]),
          eval_set=make_pool(train_f.iloc[va], y[va]), use_best_model=True)
    p = m.predict_proba(make_pool(train_f.iloc[va]))[:, 1]
    oof[va] = p
    print(f"fold {fold}: auc={roc_auc_score(y[va], p):.5f} "
          f"ll={log_loss(y[va], p):.5f} best_iter={m.get_best_iteration()}")

print("\nSHORT-RUN OOF  auc=%.5f  logloss=%.5f  (%.0fs)"
      % (roc_auc_score(y, oof), log_loss(y, oof), time.time() - t0))
print("expected full-run AUC is higher; this only proves the plumbing works.")