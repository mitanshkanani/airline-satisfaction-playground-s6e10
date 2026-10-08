r"""Static conformance checker for the six model notebooks.

Run:  python research/_verify_notebooks.py

Checks what can be checked WITHOUT executing a notebook, because these notebooks are
built to run on Kaggle and a defect that costs one session is expensive. This is not a
substitute for running them -- it is a filter for the classes of bug that reading the
code by eye demonstrably missed (Model 1 crashed on a line nobody noticed; Model 2 ran
on CPU for 30 minutes because of a device check that looked fine).

Every check is derived from research/INTERFACE.md or from a bug actually found in this
repo. Nothing here is speculative style policing.
"""
import ast
import builtins
import glob
import io
import os
import re
import sys
import tempfile

import nbformat

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOKS = sorted(glob.glob(os.path.join(REPO, "Model *", "*.ipynb")))

# Confirmed by Model 1's committed Kaggle run, which printed:
#   DATA_DIR: /kaggle/input/competitions/playground-series-s6e10
KAGGLE_MOUNT = "/kaggle/input/competitions/playground-series-s6e10"

# research/INTERFACE.md tag contract
EXPECTED_TAG = {"Model 1": "lgb", "Model 2": "catboost", "Model 3": "xgboost",
                "Model 4": "mlp", "Model 5": "extratrees"}
FOLD_SPEC = re.compile(r"StratifiedKFold\(\s*n_splits\s*=\s*N_SPLITS|StratifiedKFold\(\s*5")
SEED_OK = re.compile(r"(SEED\s*=\s*42|,\s*SEED\s*=\s*5,\s*42|random_state\s*=\s*42)")


def code_src(nb):
    return "\n".join(c.source for c in nb.cells if c.cell_type == "code")


def _string_consts(src):
    """Map simple `NAME = "literal"` / `NAME = os.path.join(W, "literal")` /
    `NAME = f"{W}/literal"` bindings so save lines that pass a variable can be
    resolved. Without this, `sub.to_csv(SUB_PATH)` reads as "writes nothing"."""
    out = {}
    for m in re.finditer(r'^\s*([A-Za-z_]\w*)\s*=\s*(.+)$', src, re.M):
        name, rhs = m.group(1), m.group(2).strip()
        lits = re.findall(r"[\"']([A-Za-z0-9_.\-/{}]+)[\"']", rhs)
        if not lits:
            continue
        fname = lits[-1] if ("/" not in lits[-1] or "WORK" in rhs or "OUT_DIR" in rhs) else lits[-1]
        base = os.path.basename(fname.replace("{WORK}", "").replace("{OUT_DIR}", ""))
        if base and base != fname and "{" in fname:
            out[name] = base
        elif re.search(r"^\w+\.(csv|npy|json)$", fname):
            out[name] = fname
    return out


def _dict_artifacts(src):
    """Filenames in a `{"a.npy": arr, "b.npy": arr}` literal saved in a loop."""
    names = set()
    for m in re.finditer(r"(\w+)\s*=\s*\{([^{}]*\.npy[^{}]*)\}", src, re.S):
        names.update(re.findall(r"[\"']([A-Za-z0-9_.\-]+\.npy)[\"']", m.group(2)))
    return names


def write_targets(src):
    """Filenames actually passed to np.save / to_csv -- not names merely mentioned."""
    consts = _string_consts(src)
    out = set()
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("#") or not ("np.save" in s or "to_csv" in s):
            continue
        for lit in re.findall(r"[\"']([A-Za-z0-9_.\-/{}]+\.(?:npy|csv|json))[\"']", s):
            out.add(os.path.basename(lit))
        for var in re.findall(r"\b([A-Za-z_]\w*)\b", s):
            if var in consts:
                out.add(consts[var])
    out |= _dict_artifacts(src)
    return {o for o in out if o and not o.startswith("{")}


def undefined_names(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"<unparseable>"}
    assigned = set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            assigned.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assigned.add(n.name)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assigned.update(a.arg for a in n.args.args)
                assigned.update(a.arg for a in n.args.kwonlyargs)
                for extra in (n.args.vararg, n.args.kwarg):
                    if extra is not None:
                        assigned.add(extra.arg)
                if n.args.posonlyargs:
                    assigned.update(a.arg for a in n.args.posonlyargs)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                assigned.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            assigned.add(n.name)
        elif isinstance(n, ast.arg):
            assigned.add(n.arg)
        elif isinstance(n, ast.comprehension):
            assigned.update(t.id for t in ast.walk(n.target) if isinstance(t, ast.Name))
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            assigned.update(t.id for t in ast.walk(n.target) if isinstance(t, ast.Name))
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return used - assigned


def resolver_reaches_mount(src):
    """Can this notebook's data resolver find the CONFIRMED Kaggle mount?"""
    if KAGGLE_MOUNT in src:
        return True, "explicit candidate"
    if re.search(r'glob\.glob\([^)]*\*\*', src) or '"**"' in src:
        return True, "recursive/wildcard glob under /kaggle/input"
    # Two-level directory walk by any of the three spellings actually used here:
    # os.walk, nested os.listdir (possibly on a variable), or glob("*/*").
    if re.search(r"os\.walk\(", src):
        return True, "os.walk scan"
    if len(re.findall(r"os\.listdir\(", src)) >= 2:
        return True, "nested os.listdir scan"
    if re.search(r'["\'/]*\*\s*/\s*\*', src) or '"*", "*"' in src:
        return True, "wildcard two-level scan"
    return False, "only fixed one-level candidate paths -- cannot reach the mount"


# Lines starting with % that are NOT IPython magics: a continuation of a %-format,
# e.g.   print("x %.5f"
#              % (y,))     <- this line starts with '%' but is ordinary Python.
MAGIC_NAMES = re.compile(r"^%\s*(matplotlib|time|timeit|env|who|pwd|cd|run|load|ls|px|pip|install|capture|store|bookmark|history|debug|lsmagic|autoreload|rerun)\b")


def real_magics(nb):
    return [l.strip()[:60] for c in nb.cells if c.cell_type == "code"
            for l in c.source.splitlines() if MAGIC_NAMES.match(l.strip())
            or re.match(r"^!\s*\w", l.strip())]


def code_lines_no_comments(src):
    return "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))


def check(path):
    nb = nbformat.read(path, as_version=4)
    src = code_src(nb)
    model = os.path.basename(os.path.dirname(path))
    fails, warns, oks = [], [], []

    # --- 1. every code cell compiles -------------------------------------
    err = []
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code":
            continue
        try:
            compile(c.source, f"<c{i}>", "exec")
        except SyntaxError as e:
            err.append((i, str(e)))
    (oks if not err else fails).append(("syntax", err or "all cells compile"))

    # --- 2. no notebook-only or script-only constructs -------------------
    mg = real_magics(nb)
    (oks if not mg else fails).append(("magics", mg or "none"))
    file_dupe = "__file__" in src
    (oks if not file_dupe else fails).append(("__file__ use", "absent" if not file_dupe else "present"))

    # --- 3. no local / host paths (comments excluded -- every notebook
    #         carries a "verbatim from research/_shared_features.py" note) ---
    code_only = code_lines_no_comments(src)
    local = [x for x in ("C:/", "C:\\", "Desktop", "../data", "/tmp/") if x in code_only]
    if re.search(r"^\s*(import|from)\s+_shared_features", code_only, re.M) or \
       re.search(r"(open|read_csv)\(\s*[\"']research/", code_only):
        local.append("imports/reads a repo file")
    (oks if not local else fails).append(("local paths", local or "none"))

    # --- 4. undefined names ----------------------------------------------
    un = undefined_names(src)
    (oks if not un else fails).append(("undefined names", sorted(un) or "none"))

    # --- 5. data resolver reaches the confirmed Kaggle mount -------------
    reach, why = resolver_reaches_mount(src)
    (oks if reach else fails).append(("kaggle data path", why))

    # --- 6. fold spec identical to every other model ---------------------
    if model != "Model 6":
        seed = bool(SEED_OK.search(src)) and bool(FOLD_SPEC.search(src))
        (oks if seed else fails).append(("seed 42 / 5-fold", "found" if seed else "NOT FOUND"))

    # --- 7. write targets: one oof, one test, submittable file -----------
    wt = write_targets(src)
    if model == "Model 6":
        bad = []
        if not any("submission" in w for w in wt):
            bad.append("writes no submission file")
        (oks if not bad else fails).append(("model6 outputs", bad or sorted(wt)))
    else:
        oofs = [w for w in wt if w.startswith("oof_")]
        tests = [w for w in wt if w.startswith("test_") and w.endswith(".npy")]
        if len(oofs) != 1:
            fails.append(("one OOF file", f"writes {sorted(oofs)} -- Model 6 globs oof_*.npy, "
                                          "so a second copy silently doubles this model's blend weight"))
        if len(tests) != 1:
            fails.append(("one test file", f"writes {sorted(tests)}"))
        if oofs and tests:
            tag = oofs[0][4:-4]
            if tag != EXPECTED_TAG.get(model, tag):
                fails.append(("tag contract", f"{oofs[0]} tag '{tag}' != INTERFACE.md '{EXPECTED_TAG.get(model)}'"))
            if not tests[0].startswith(f"test_{tag}"):
                fails.append(("oof/test tag mismatch", f"{oofs[0]} vs {tests[0]}"))
            oks.append(("tags", f"{oofs[0]} + {tests[0]}"))
        if "submission.csv" in wt:
            oks.append(("submittable", "submission.csv"))
        else:
            fails.append(("submittable", "does NOT write submission.csv -- Kaggle scores only that name"))
        if f"{model.replace(' ', '_')}_submission.csv" in wt:
            oks.append(("named copy", f"{model.replace(' ', '_')}_submission.csv"))
        else:
            warns.append(("named copy", f"missing {model.replace(' ', '_')}_submission.csv"))

    # --- 8. stale "metric unconfirmed" claims ----------------------------
    allsrc = "\n".join(c.source for c in nb.cells)
    stale = [p for p in ("not yet confirmed", "NOT confirmed", "not confirmed",
                         "unconfirmed") if p.lower() in allsrc.lower()]
    (oks if not stale else warns).append(("metric text", stale or "current"))

    # --- 9. markdown cells that lost their newlines ----------------------
    # A single-line heading is legitimately one line; a multi-paragraph cell that
    # collapsed into one line is the builder bug this check exists to catch.
    runon = [i for i, c in enumerate(nb.cells)
             if c.cell_type == "markdown" and c.source.count("\n") == 0
             and len(c.source) > 80 and not c.source.strip().startswith("#")]
    (oks if not runon else fails).append(
        ("markdown rendering", "ok" if not runon else f"{len(runon)} run-on cells: {runon}"))

    # --- 10. device detection must not depend on an unrelated library ----
    # Only a defect where the notebook actually has a GPU code path to lose.
    has_gpu_path = bool(re.search(r"task_type\s*=\s*[\"']GPU|device\s*=\s*[\"']cuda", src))
    torch_inferred = bool(re.search(r"=\s*[\"']cuda[\"']\s+if\s+torch\.cuda\.is_available", src))
    if torch_inferred and has_gpu_path:
        fails.append(("device detection", "infers GPU from torch.cuda.is_available() while a "
                                          "GPU code path exists -- wrong for libraries that do "
                                          "not use torch (this cost Model 2 a 30-min CPU timeout)"))
    elif torch_inferred and not has_gpu_path:
        warns.append(("device detection", "torch-based check present but no GPU path uses it (dead code, harmless)"))
    elif "_probe" in src or "build_info" in src:
        oks.append(("device detection", "probes the actual library"))
    else:
        oks.append(("device detection", "no GPU branch"))

    return model, oks, warns, fails


def main():
    if not NOTEBOOKS:
        print("no notebooks found from", REPO)
        return 1
    total_fail = 0
    for p in NOTEBOOKS:
        model, oks, warns, fails = check(p)
        rel = os.path.relpath(p, REPO)
        print("=" * 74)
        print(rel)
        print("=" * 74)
        for name, v in oks:
            print(f"  [ok]   {name:22s} {v}")
        for name, v in warns:
            print(f"  [warn] {name:22s} {v}")
        for name, v in fails:
            print(f"  [FAIL] {name:22s} {v}")
        total_fail += len(fails)
        print()
    print("=" * 74)
    print(f"{len(NOTEBOOKS)} notebooks checked | total FAILures: {total_fail}")
    print("=" * 74)
    return 1 if total_fail else 0


if __name__ == "__main__":
    sys.exit(main())
