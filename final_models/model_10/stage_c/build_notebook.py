"""Builds Final_Model_10C_Stack.ipynb: the Model 8B whole-board stack (7A sources + 8A TabICL) + the Model 10A/10B TabPFN-3.5
route-local members (all seeds of both kernels averaged on the logit scale = one member, plus each kernel's average).
Also saves the cleaned member matrix (float16) so future stacks no longer depend on public kernels keeping their outputs.
Run: python build_notebook.py  (push only when 10A and 10B are COMPLETE)"""
import json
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
def l_m10():    # Final Model 10A/10B: TabPFN-3.5, route categorical, route-local context; every finished seed of both kernels
    seeds = sorted(glob.glob("/kaggle/input/**/oof_pfnloc_s*.npy", recursive=True))
    assert seeds, "no 10A/10B seed attached"
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    O = [lg(np.load(p).astype(np.float64)) for p in seeds]
    T = [lg(np.load(p.replace("oof_pfnloc_s", "test_pfnloc_s")).astype(np.float64)) for p in seeds]
    for p, o in zip(seeds, O):
        print(f"  10A/B seed {Path(p).stem}: OOF AUC {roc_auc_score(y, o):.6f}")
    add("m10_pfnloc_all", np.mean(O, 0), np.mean(T, 0), "m10 tabpfn local")
    for tag, hundred in [("a", 1), ("b", 2)]:   # 10A runs seeds 100-107, 10B seeds 200-207
        k = [i for i, p in enumerate(seeds) if int(Path(p).stem.split("_s")[-1]) // 100 == hundred]
        if len(k) >= 2 and len(k) < len(seeds):
            add(f"m10_pfnloc_{tag}avg", np.mean([O[i] for i in k], 0), np.mean([T[i] for i in k], 0), "m10 tabpfn local")
    print(f"  m10_pfnloc_all ({len(seeds)} seeds): OOF AUC {roc_auc_score(y, np.mean(O, 0)):.6f}")

'''
src = src.replace(old_loader, new_loader).replace('("m7b", l_m7b)', '("m8a", l_m8a), ("m10", l_m10)')
# keep the cleaned matrix (protects against upstream public kernels losing outputs, as denpugovkin's did on 10-07)
src = src.replace('tick("matrix ready")',
                  'np.save(OUT / "members_oof_m10c.npy", Z.astype(np.float16)); np.save(OUT / "members_test_m10c.npy", ZT.astype(np.float16))\n'
                  'json.dump(NAMES, open(OUT / "members_names_m10c.json", "w"))\ntick("matrix ready (saved as float16)")', 1)
src = src.replace("# Final Model 7A — whole-board stack: every public OOF library + 9 tabular foundation models + ours",
                  "# Final Model 10C — Model 8B whole-board stack + TabPFN-3.5 route-local members (10A/10B)")
src = src.replace('Final_Model_7A_WholeBoard.ipynb', 'Final_Model_10C_Stack.ipynb')
src = src.replace('results_m7a.json', 'results_m10c.json').replace('members_m7a.csv', 'members_m10c.csv').replace('stack7a_', 'stack10c_')
src = src.replace('Path(__file__).with_name("kaggle_push")', 'HERE / "kaggle_push"').replace(
    'Path(__file__).with_name("Final_Model_10C_Stack.ipynb")', 'HERE / "Final_Model_10C_Stack.ipynb"')
assert "l_m10" in src and "l_m7b" not in src and "members_oof_m10c" in src and 'HERE / "kaggle_push"' in src
exec(compile(src, "model_10c_builder", "exec"), {"HERE": HERE, "__name__": "__main__"})

meta = json.loads((HERE.parents[1] / "model_9/kaggle_push/kernel-metadata.json").read_text())
meta.update(id="mitanshkanani/s6e10-final-model-10c-stack", title="S6E10 Final Model 10C Stack", code_file="Final_Model_10C_Stack.ipynb")
meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d != "najiama/s6e10-oof"]
meta["kernel_sources"] = meta["kernel_sources"] + ["mitanshkanani/s6e10-final-model-10a-tabpfnlocal", "mitanshkanani/s6e10-final-model-10b-tabpfnlocal"]
(HERE / "kaggle_push" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("metadata written")
