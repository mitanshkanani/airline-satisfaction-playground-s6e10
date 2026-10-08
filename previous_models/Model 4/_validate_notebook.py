"""Structural validation of the built notebook.

nbformat is not installable in this environment, so this reproduces the checks
`nbformat.validate()` performs: schema version, required per-cell keys, unique
cell ids, source as a list of newline-terminated lines, plus a compile() of
every code cell so a SyntaxError can never reach Kaggle.
"""
import json
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\mitansh\Desktop\KAGGLE HACKATHONS\airline-satisfaction-playground-s6e10\Model 4\Model 4_MLP.ipynb"

with open(PATH, encoding="utf-8") as f:
    raw = f.read()
nb = json.loads(raw)   # must be valid JSON

errors = []

# --- notebook level ---------------------------------------------------
if nb.get("nbformat") != 4:
    errors.append("nbformat must be 4, got %r" % nb.get("nbformat"))
if not isinstance(nb.get("nbformat_minor"), int):
    errors.append("nbformat_minor must be an int")
for key in ("metadata", "cells"):
    if key not in nb:
        errors.append("missing top-level key %r" % key)

cells = nb["cells"]
ids = set()
n_code = n_md = 0

for i, c in enumerate(cells):
    tag = "cell[%d]" % i
    ct = c.get("cell_type")
    if ct not in ("code", "markdown", "raw"):
        errors.append("%s: bad cell_type %r" % (tag, ct))
        continue
    if "source" not in c:
        errors.append("%s: missing source" % tag)
        continue
    if "metadata" not in c or not isinstance(c["metadata"], dict):
        errors.append("%s: missing/invalid metadata" % tag)
    # nbformat 4.5 requires a unique string id
    if "id" not in c:
        errors.append("%s: missing id (nbformat_minor >= 5 requires it)" % tag)
    else:
        if c["id"] in ids:
            errors.append("%s: duplicate id %r" % (tag, c["id"]))
        ids.add(c["id"])
        if not isinstance(c["id"], str) or not c["id"]:
            errors.append("%s: id must be a non-empty string" % tag)

    src = c["source"]
    if not isinstance(src, list) or not all(isinstance(s, str) for s in src):
        errors.append("%s: source must be a list of strings" % tag)
    else:
        for s in src[:-1]:
            if not s.endswith("\n"):
                errors.append("%s: non-final source line lacks newline: %r" % (tag, s[:40]))

    if ct == "code":
        n_code += 1
        if "outputs" not in c or not isinstance(c["outputs"], list):
            errors.append("%s: code cell needs an outputs list" % tag)
        if "execution_count" not in c:
            errors.append("%s: code cell needs execution_count" % tag)
        elif c["execution_count"] is not None and not isinstance(c["execution_count"], int):
            errors.append("%s: execution_count must be int or null" % tag)
        # compile check -- the real payload of this validator
        code = "".join(src)
        try:
            compile(code, "%s (<cell %d>)" % (PATH, i), "exec")
        except SyntaxError as e:
            errors.append("%s: SYNTAX ERROR line %s: %s" % (tag, e.lineno, e.msg))
    elif ct == "markdown":
        n_md += 1

# --- every markdown cell must be non-empty ----------------------------
for i, c in enumerate(cells):
    if c.get("cell_type") == "markdown" and not "".join(c["source"]).strip():
        errors.append("cell[%d]: empty markdown cell" % i)

print("path      :", PATH)
print("nbformat  : %d.%d" % (nb["nbformat"], nb["nbformat_minor"]))
print("bytes     :", len(raw))
print("cells     : %d  (markdown %d, code %d)" % (len(cells), n_md, n_code))
print("unique ids: %d" % len(ids))

if errors:
    print("\nVALIDATION FAILED (%d problem(s)):" % len(errors))
    for e in errors:
        print("  -", e)
    sys.exit(1)

print("\nVALIDATION PASSED: JSON valid, nbformat-4 structure valid, "
      "all %d code cells compile." % n_code)