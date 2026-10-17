"""Builds Final_Model_11_MegaStack.ipynb: the Model 8B/10C whole-board stack + every public OOF library released 10-08..10-17
(goodpjw2008 extra members, dariushafshar golem library, kagankoral ablation members, dmitriykolmikov all-categorical CatBoost,
koumeimaki TabPFN/TabICL/NN/GBDT, goodpjw2008 TabPFN member csvs) + Model 10A TabPFN route-local seeds when attached.
Run: python build_notebook.py [--with-m10]"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WITH_M10 = "--with-m10" in sys.argv
src = (HERE.parent / "model_7/stage_a/build_notebook.py").read_text(encoding="utf-8")

old_loader = src[src.index("def l_m7b():"):src.index("for tag, fn in [")]
new_loader = '''def l_m8a():    # Final Model 8A (our own TabICL v2 members on the full feature view)
    hits = glob.glob("/kaggle/input/**/results_m8a.json", recursive=True)
    assert hits, "8A output not attached"
    d = Path(hits[0]).parent
    for p in sorted(d.glob("oof_icl*.npy")):
        m = p.name[4:-4]; add("m8a_" + m, np.load(p), np.load(d / f"test_{m}.npy"), "m8a tabicl")
def l_m10():    # Final Model 10A: TabPFN-3.5, route categorical, route-local context; all finished seeds averaged (logit)
    seeds = sorted(glob.glob("/kaggle/input/**/oof_pfnloc_s*.npy", recursive=True))
    assert seeds, "no 10A seed attached"
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    O = [lg(np.load(p).astype(np.float64)) for p in seeds]
    T = [lg(np.load(p.replace("oof_pfnloc_s", "test_pfnloc_s")).astype(np.float64)) for p in seeds]
    for p, o in zip(seeds, O):
        print(f"  10A seed {Path(p).stem}: OOF AUC {roc_auc_score(y, o):.6f}")
    add("m10_pfnloc_all", np.mean(O, 0), np.mean(T, 0), "m10 tabpfn local")
def l_gp_tabpfn():   # goodpjw2008 TabPFN-3.5 / TabICL member csvs (id, pred)
    d = find_dir("s6e10-tabpfn-member")
    for p in sorted(glob.glob(f"{d}/**/oof_*.csv", recursive=True)):
        m = os.path.basename(p)[4:-4]
        o, t = pd.read_csv(p), pd.read_csv(p.replace("oof_" + m, "test_" + m))
        oc, tc = [c for c in o.columns if c != "id"][0], [c for c in t.columns if c != "id"][0]
        add("gpt_" + m, by_id(o, tr["id"], oc), by_id(t, te["id"], tc), "goodpjw tabpfn member")
def l_koumei():   # koumeimaki 7 members; rows follow its own id files
    d = find_dir("s6e10-route-tfm-nn-oof")
    tri = pd.read_csv(glob.glob(f"{d}/**/train_ids_folds.csv", recursive=True)[0])
    tei = pd.read_csv(glob.glob(f"{d}/**/test_ids.csv", recursive=True)[0])
    po = pd.Series(np.arange(len(tri)), index=tri["id"].values).loc[tr["id"].values].values
    pt = pd.Series(np.arange(len(tei)), index=tei["id"].values).loc[te["id"].values].values
    for p in sorted(glob.glob(f"{d}/**/oof_*.npy", recursive=True)):
        m = os.path.basename(p)[4:-4]
        add("km_" + m, np.load(p)[po], np.load(p.replace("oof_" + m, "test_" + m))[pt], "koumeimaki")

'''
NEW_SOURCES = '''("gp_extra", npy_dir("s6e10-goodpjw2008-extra-members-oof", "gx_", "goodpjw extra")),
                ("golem", npy_dir("s6e10-golem-oof-library", "gl_", "golem library")),
                ("kk_ablation", npy_dir("s6e10-ablation-members-oof", "ka_", "kagankoral ablation")),
                ("dk_allcat", npy_dir("s6e10-catboost-all-categorical-oof-and-test", "dk_", "dmitriy allcat")),
                ("gp_tabpfn", l_gp_tabpfn), ("koumeimaki", l_koumei),
                ("m8a", l_m8a), ("m10", l_m10)'''
src = src.replace(old_loader, new_loader).replace('("m7b", l_m7b)', NEW_SOURCES)
src = src.replace('tick("matrix ready")',
                  'np.save(OUT / "members_oof_m11.npy", Z.astype(np.float16)); np.save(OUT / "members_test_m11.npy", ZT.astype(np.float16))\n'
                  'json.dump(NAMES, open(OUT / "members_names_m11.json", "w"))\ntick("matrix ready (saved as float16)")', 1)
src = src.replace("# Final Model 7A — whole-board stack: every public OOF library + 9 tabular foundation models + ours",
                  "# Final Model 11 — whole-board mega stack: Model 8B/10C sources + every public OOF library released 10-08..10-17")
src = src.replace('Final_Model_7A_WholeBoard.ipynb', 'Final_Model_11_MegaStack.ipynb')
src = src.replace('results_m7a.json', 'results_m11.json').replace('members_m7a.csv', 'members_m11.csv').replace('stack7a_', 'stack11_')
src = src.replace('Path(__file__).with_name("kaggle_push")', 'HERE / "kaggle_push"').replace(
    'Path(__file__).with_name("Final_Model_11_MegaStack.ipynb")', 'HERE / "Final_Model_11_MegaStack.ipynb"')
assert "l_koumei" in src and "l_m7b" not in src and "members_oof_m11" in src and 'HERE / "kaggle_push"' in src
exec(compile(src, "model_11_builder", "exec"), {"HERE": HERE, "__name__": "__main__"})

meta = json.loads((HERE.parent / "model_9/kaggle_push/kernel-metadata.json").read_text())
meta.update(id="mitanshkanani/s6e10-final-model-11-megastack", title="S6E10 Final Model 11 MegaStack", code_file="Final_Model_11_MegaStack.ipynb")
meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d != "najiama/s6e10-oof"] + [
    "goodpjw2008/s6e10-goodpjw2008-extra-members-oof", "dariushafshar/s6e10-golem-oof-library",
    "kagankoral/s6e10-ablation-members-oof", "dmitriykolmikov/s6e10-catboost-all-categorical-oof-and-test",
    "goodpjw2008/s6e10-tabpfn-member", "koumeimaki/s6e10-route-tfm-nn-oof"]
if WITH_M10:
    meta["kernel_sources"] = meta["kernel_sources"] + ["mitanshkanani/s6e10-final-model-10a-tabpfnlocal"]
(HERE / "kaggle_push" / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("metadata written", "(with 10A)" if WITH_M10 else "(without 10A)")
