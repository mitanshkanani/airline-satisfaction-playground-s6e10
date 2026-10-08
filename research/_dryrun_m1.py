"""End-to-end dry run of the Model 1 notebook on local data.

Executes the notebook's code cells in order against ../data/, with the Kaggle
path resolver redirected to the local CSV dir. This is the check that catches
the failures a format validation cannot: name errors, wrong dtypes, fold bugs.
Writes nothing to /kaggle/working.
"""
import os, sys, json, glob, time
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "Model 1", "Model_1_LightGBM.ipynb")

nb = nbformat.read(NB, as_version=4)
src_cells = [c.source for c in nb.cells if c.cell_type == "code"]
print(f"notebook: {len(src_cells)} code cells\n" + "=" * 70, flush=True)

# local data shim: make find_data_dir() resolve to ../data
LOCAL = os.path.abspath(os.path.join(HERE, "..", "data"))

g = {"__name__": "__main__"}
# Cell 3 resolves the path; force it before running
for i, s in enumerate(src_cells):
    if "def find_data_dir" in s:
        # inject a local override right after DATA_DIR resolution
        s = s.replace(
            "DATA_DIR = find_data_dir()",
            f"def find_data_dir():\n    return {LOCAL!r}\nDATA_DIR = find_data_dir()",
        )
    try:
        exec(compile(s, f"<cell {i}>", "exec"), g)
    except SystemExit as e:
        print("SystemExit in cell", i, e)
        break
    except Exception as e:
        import traceback
        print(f"\n!!! FAILED in cell {i}: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)
    print(f"[cell {i} ok]  t={time.time()-g.get('T_START', time.time()):.0f}s", flush=True)
print("=" * 70)
print("DRY RUN COMPLETE")
