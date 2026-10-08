"""Execute EVERY code cell of the Model 2 notebook against the real data.

Why this exists rather than _smoke_model_2.py: that script stops after the params
cell and then re-implements its own short CV, so the notebook's real CV loop, OOF
report, feature-importance cell, persist cell and preprocessing-dump cell are never
executed -- and it hardcodes task_type="CPU", so the GPU branch never runs either.
A section a dry run skips is a section it has not tested.

Modes:
  python _dryrun_m2.py            # smoke: every cell, few iterations
  python _dryrun_m2.py --full     # every cell, production iterations (the real number)

Both write to a scratch output dir, never to C:/kaggle/working, so the artifacts
already sitting there stay untouched.
"""
import io
import os
import sys
import time
import traceback

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, "Model 2", "Model_2_CatBoost.ipynb")
LOCAL_DATA = os.path.abspath(os.path.join(ROOT, "data"))
OUT = r"C:/tmp/m2_out"

FULL = "--full" in sys.argv
USE_GPU = "--cpu" not in sys.argv

os.makedirs(OUT, exist_ok=True)
nb = nbformat.read(NB, as_version=4)
srcs = [c.source for c in nb.cells if c.cell_type == "code"]
print(f"notebook: {len(srcs)} code cells | mode={'FULL' if FULL else 'SMOKE'} "
      f"| gpu={'on' if USE_GPU else 'forced off'}\n" + "=" * 70, flush=True)

# Patches applied to the notebook source before exec. Each one is a *test-harness*
# substitution (paths, iteration counts) -- never a logic change, so what runs is
# what ships.
PATCHES = [
    # 1. point the data resolver at the local CSVs
    ('    "/kaggle/input",\n]', '    "/kaggle/input",\n    %r,\n]' % LOCAL_DATA),
    # 2. redirect every artifact away from C:/kaggle/working
    ('WORK = "/kaggle/working"', 'WORK = %r' % OUT),
]
if not FULL:
    PATCHES += [
        ("iterations=2500,", "iterations=120,"),
        ("early_stopping_rounds=200,", "early_stopping_rounds=40,"),
        ("verbose=200,", "verbose=50,"),
    ]
if not USE_GPU:
    PATCHES.append(("PARAMS = PARAMS_GPU if DEVICE == 'cuda' else PARAMS_CPU",
                    "PARAMS = PARAMS_CPU"))

G = {"__name__": "__main__"}
applied = set()
failed = []
for i, s in enumerate(srcs):
    for a, b in PATCHES:
        if a in s:
            s = s.replace(a, b)
            applied.add(a)
    t0 = time.time()
    try:
        exec(compile(s, f"<m2 cell {i}>", "exec"), G)
        print(f">>> cell {i:>2} OK   {time.time() - t0:6.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f">>> cell {i:>2} FAIL {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        failed.append(i)
        break

# A patch that silently failed to match turns the dry run into a run of something
# other than what ships -- e.g. writing to C:/kaggle/working, or using production
# iteration counts. Assert each one landed on at least one cell.
missed = [a for a, _b in PATCHES if a not in applied]
if missed:
    print("\nPATCHES THAT MATCHED NOTHING (harness is not testing what ships):")
    for m in missed:
        print("   ", repr(m[:70]))

print("=" * 70)
print("cells executed:", i + 1, "of", len(srcs))
print("FAILED cells:", failed if failed else "none")
if os.path.isdir(OUT):
    print("artifacts in", OUT)
    for f in sorted(os.listdir(OUT)):
        print(f"    {f:<32} {os.path.getsize(os.path.join(OUT, f)) / 1e6:8.2f} MB")
print("DRY RUN", "COMPLETE" if not failed else "STOPPED EARLY")
sys.exit(1 if failed else 0)
