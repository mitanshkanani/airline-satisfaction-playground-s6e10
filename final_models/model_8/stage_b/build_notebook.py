"""Builds Final_Model_8B_Stack.ipynb from the Model 7A notebook: same loaders and stackers, plus the 8A TabICL members
(7B's original-neighbour members are left out: they did not help 7A2). Run: python build_notebook.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE.parents[1] / "model_7/stage_a/build_notebook.py").read_text(encoding="utf-8")

old_loader = src[src.index("def l_m7b():"):src.index("for tag, fn in [")]
new_loader = '''def l_m8a():    # Final Model 8A (our own TabICL v2 members on the full feature view)
    hits = glob.glob("/kaggle/input/**/results_m8a.json", recursive=True)
    assert hits, "8A output not attached"
    d = Path(hits[0]).parent
    for p in sorted(d.glob("oof_icl*.npy")):
        m = p.name[4:-4]; add("m8a_" + m, np.load(p), np.load(d / f"test_{m}.npy"), "m8a tabicl")

'''
src = src.replace(old_loader, new_loader).replace('("m7b", l_m7b)', '("m8a", l_m8a)')
src = src.replace("# Final Model 7A — whole-board stack: every public OOF library + 9 tabular foundation models + ours",
                  "# Final Model 8B — Model 7A whole-board stack + our own TabICL v2 members (Final Model 8A)")
src = src.replace('Builds Final_Model_7A_WholeBoard.ipynb', 'Builds Final_Model_8B_Stack.ipynb')
src = src.replace('Final_Model_7A_WholeBoard.ipynb', 'Final_Model_8B_Stack.ipynb')
src = src.replace('results_m7a.json', 'results_m8b.json').replace('members_m7a.csv', 'members_m8b.csv').replace('stack7a_', 'stack8b_')
# leave-one-source-out for the new source is the key diagnostic; it is already computed for every source
src = src.replace('Path(__file__).with_name("kaggle_push")', 'HERE / "kaggle_push"').replace('Path(__file__).with_name("Final_Model_8B_Stack.ipynb")', 'HERE / "Final_Model_8B_Stack.ipynb"')
assert "l_m8a" in src and "l_m7b" not in src
exec(compile(src, "model_8b_builder", "exec"))
