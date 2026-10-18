"""Model 15: CPU weight sweep of the Model 14 rank blend of our best stacks (Models 11/12/13B) with the strongest public files. Run: python build_notebook.py"""
import json
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent

INTRO = """# Final Model 17: rank continuation away from our stack (public-board probe) (CPU, no training)

**Why.** Our stack (Models 11/12/13B, public LB 0.96185-0.96187, nested CV ~0.96223) is saturated: new model families add < 0.00003.
The top public blend files (0.96193 / 0.96194) come from a different pool of members and weights. Their test-rank correlation
with ours is only 0.9993 (Den Pugovkin's file: 0.998), while public-file copies of each other sit at 0.9996+. Averaging two
equally strong but different rankings removes part of each one's error, so the blend should beat both.

**What.** Everything on percentile ranks (AUC only uses the order).
- `ours` = mean rank of M11 best (LB 0.96187), M12 rank-avg top3 (0.96185), M13B LR no-stack C=0.003 (0.96186).
- `pub` = nina2025 `0.96193.csv` (public blend, LB 0.96193). `den` = denpugovkin passenger-context ensemble (0.96183).
- `sam` = samanyu1808 rank continuation (0.96194), an extrapolation of the nina path: riskier.
Credits: nina2025, samanyu1808, denpugovkin and the authors they credit.
"""

CODE = r'''
import glob, os, numpy as np, pandas as pd
from scipy.stats import rankdata
def find(name, hint):
    hits = sorted(p for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if hint in p)
    assert hits, (name, hint); print(name, "->", hits[0]); return hits[0]
def load(p):
    d = pd.read_csv(p); d.columns = ["id", "p"]; return d.set_index("id").p
te = pd.read_csv(find("test.csv", "playground-series-s6e10"), usecols=["id"]).id.values
pct = lambda v: rankdata(v) / len(v)
src = {
    "m11":  find("submission_best.csv", "megastack"),
    "m12":  find("submission_4_rankavg_top3.csv", "robuststack"),
    "m13":  find("submission_2_lr_nostack_C0.003.csv", "13b-stack"),
    "pub":  find("0.96193.csv", "ps-s6e10-7"),
    "den":  find("submission.csv", "passenger-context"),
    "sam":  find("submission.csv", "rank-continuation"),
}
R = {}
for k, p in src.items():
    s = load(p).reindex(te); assert s.notna().all() and len(s) == 299_844, k; R[k] = pct(s.values)
R["ours"] = pct((R["m11"] + R["m12"] + R["m13"]) / 3)
ks = ["ours", "pub", "den", "sam"]
print(pd.DataFrame(np.corrcoef([R[k] for k in ks]), ks, ks).round(5))
blends = {   # continuation away from our stack: sam + T * (sam - ours)
    "x1_T020": {"sam": 1.20, "ours": -0.20},
    "x2_T035": {"sam": 1.35, "ours": -0.35},
    "x3_T050": {"sam": 1.50, "ours": -0.50},
    "x4_T080": {"sam": 1.80, "ours": -0.80},
    "x5_T110": {"sam": 2.10, "ours": -1.10},
    "x6_T150": {"sam": 2.50, "ours": -1.50},
}
for name, w in blends.items():
    v = pct(sum(c * R[k] for k, c in w.items()))
    pd.DataFrame({"id": te, "satisfaction": v}).to_csv(f"submission_{name}.csv", index=False)
    print(name, w, "corr ours %.5f pub %.5f" % (np.corrcoef(v, R["ours"])[0, 1], np.corrcoef(v, R["pub"])[0, 1]))
print(sorted(os.listdir(".")))
'''

nb = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_code_cell(CODE)],
                         metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
d = HERE / "kaggle_push"; d.mkdir(exist_ok=True)
name = "Final_Model_17_Continuation.ipynb"
nbf.write(nb, d / name); nbf.write(nb, HERE / name)
meta = {"id": "mitanshkanani/s6e10-final-model-17-continuation", "title": "S6E10 Final Model 17 Continuation", "code_file": name,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
        "competition_sources": ["playground-series-s6e10"], "dataset_sources": ["nina2025/ps-s6e10-7"],
        "kernel_sources": ["mitanshkanani/s6e10-final-model-11-megastack", "mitanshkanani/s6e10-final-model-12-robuststack",
                           "mitanshkanani/s6e10-final-model-13b-stack", "denpugovkin/s6e10-passenger-context-foundation-ensemble",
                           "samanyu1808/s6e10-rank-continuation-lb-0-96194"]}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("written", d / name)
