r"""Execute every code cell of the Model 6 notebook against real Kaggle artifacts.

Model 6 trains nothing -- it blends vectors that already exist. That means it is the
one notebook in this repo whose full logic CAN be verified locally, using the committed
Kaggle outputs, with no training and no GPU. So there is no excuse for shipping it
unexecuted.

Harness substitutions (paths and nothing else -- no logic is edited):
  * the data resolver is pointed at ./data
  * WORK is pointed at a scratch dir seeded with the four committed Kaggle vectors

Run:  python research/_dryrun_m6.py
"""
import glob
import io
import os
import shutil
import sys
import time
import traceback

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, "Model 6", "Model_6_Ensemble.ipynb")
LOCAL_DATA = os.path.abspath(os.path.join(ROOT, "data"))
OUT = r"C:/tmp/m6_out"

# The four committed Kaggle runs. Same-directory pairing matters: Model 6 now
# requires each OOF vector's test partner to sit beside it.
ARTIFACTS = [
    ("Model 1/kaggle submission 1", ["oof_lgb.npy", "test_lgb.npy"], False),
    ("Model 2/kaggle submission 1", ["oof_catboost.npy", "test_catboost.npy"], False),
    ("Model 3/kaggle submission 1", ["oof_xgboost.npy", "test_xgboost.npy",
                                     "y_train.npy", "fold_ids_model3.npy"], False),
    ("Model 4/kaggle submission 1", ["oof_mlp.npy", "test_mlp.npy"], False),
    # Model 5 is optional: it is still running on Kaggle at the time of writing, and
    # Model 6 must work with any subset of >=2 members anyway.
    ("Model 5/kaggle submission 1", ["oof_extratrees.npy", "test_extratrees.npy"], True),
]

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
missing = []
skipped = []
for folder, files, optional in ARTIFACTS:
    src = os.path.join(ROOT, folder)
    absent = [f for f in files if not os.path.isfile(os.path.join(src, f))]
    if absent and optional:
        skipped.append(folder)
        continue
    missing += [os.path.join(folder, f) for f in absent]
    for f in files:
        p = os.path.join(src, f)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(OUT, f))
if skipped:
    print("optional members not on disk yet (skipped):", skipped)
if missing:
    print("REFUSING: these required Kaggle artifacts are not on disk yet:")
    for m in missing:
        print("   ", m)
    print("Run the missing model(s) on Kaggle first -- a dry run on a partial set")
    print("would exercise a different code path than the real one.")
    sys.exit(2)
print(f"seeded {OUT} with {len(os.listdir(OUT))} artifacts (all Kaggle outputs)")

nb = nbformat.read(NB, as_version=4)
srcs = [c.source for c in nb.cells if c.cell_type == "code"]
print(f"notebook: {len(srcs)} code cells\n" + "=" * 70, flush=True)

PATCHES = [
    ('WORK = "/kaggle/working"', 'WORK = %r' % OUT),
    ('    WORK = os.path.abspath("_smoke_working")', '    WORK = %r' % OUT),
    ('SEARCH_ROOTS = [WORK, "/kaggle/input"]',
     'SEARCH_ROOTS = [WORK]'),
    ('DATA_DIR = _find_data()', 'DATA_DIR = %r' % LOCAL_DATA),
    ('SUB_PATH   = _cand if os.path.isfile(_cand) else None',
     'SUB_PATH   = os.path.join(%r, "sample_submission.csv")' % LOCAL_DATA),
]

applied = set()
G = {"__name__": "__main__"}
failed = []
i = -1
for i, s in enumerate(srcs):
    for a, b in PATCHES:
        if a in s:
            s = s.replace(a, b)
            applied.add(a)
    t0 = time.time()
    try:
        exec(compile(s, f"<m6 cell {i}>", "exec"), G)
        print(f">>> cell {i:>2} OK   {time.time() - t0:6.1f}s", flush=True)
    except SystemExit as e:
        print(f">>> cell {i:>2} SystemExit: {str(e)[:300]}", flush=True)
        failed.append(i)
        break
    except Exception as e:  # noqa: BLE001
        print(f">>> cell {i:>2} FAIL {type(e).__name__}: {str(e)[:300]}", flush=True)
        traceback.print_exc()
        failed.append(i)
        break

missed = [a for a, _ in PATCHES if a not in applied]
print("=" * 70)
print("cells executed:", i + 1, "of", len(srcs))
print("FAILED cells :", failed or "none")
if missed:
    print("PATCHES THAT MATCHED NOTHING (harness is not testing what ships):")
    for m in missed:
        print("   ", repr(m[:70]))
print("outputs:")
for f in sorted(os.listdir(OUT)):
    print(f"    {f:<32} {os.path.getsize(os.path.join(OUT, f))/1e6:8.2f} MB")
print("DRY RUN", "COMPLETE" if not failed and not missed else "PROBLEM")
