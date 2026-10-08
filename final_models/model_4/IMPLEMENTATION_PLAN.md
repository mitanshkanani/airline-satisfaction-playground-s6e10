# Final Model 4 — Community-member mega-stack (implementation plan for the implementing agent)

> **Read `CLAUDE.md` first, then this whole file, before writing any code.** Use the code here as
> written; where it says "copy", copy the existing file and change only what is listed.
> Today's budget: **6 submissions left (2026-10-06)**. This plan uses **at most 4** and keeps 2 spare.

---

## 0. Where we are and why Model 3 failed (from `Final_Model_3_Report.pdf`)

| | CV (5-fold OOF) | Public LB | Rank |
|---|---|---|---|
| Final Model 2: XGB + 2 RealMLP stack | 0.961428 | **0.96103** (our best) | #247/883 → now ~#254 |
| Final Model 3: + 5 GBDTs, hill-climb stack | 0.961462 | 0.96102 | #252/889 |

Leaderboard on 2026-10-06: #1 0.96177 · rank 10 0.96172 · rank 50 0.96167 · **rank 100 0.96160** ·
**rank 150 0.96140** · rank 200 0.96123 · rank 250 0.96103.

**Goal of Model 4: public LB ≥ 0.96160, i.e. top 100.**

Why we are stuck (measured):
1. Our 8 members are the same 2 ideas (route-ID features + original-data teacher) seen by trees and
   RealMLP. Tree members correlate at 0.985 to 0.991, and adding 5 of them gave +0.00003 CV.
2. Rank 100 needs **+0.00057** over us. No amount of tuning or new GBDT variants gives that.
3. The teams above us use **members we don't have**, all of them public:
   - **goodpjw2008, Part 8** ("TabPFN + Route Categories", LB 0.96160), Apache 2.0: **48 members**,
     with all out-of-fold and test predictions published as notebook output (`oof_members.csv`,
     `test_members.csv`). The members are 7 XGB, 5 LGB, 5 CatBoost, 19 RealMLP, 2 DeepFM, 2 GLM-margin,
     7 TabPFN-3.5 and 1 TabICL. They use **the same folds as us** (`StratifiedKFold(5, shuffle=True,
     random_state=42)`). The new ideas in them: auxiliary-task features ("predict each column from the
     other 20"), a second feature "view", and TabPFN/TabICL foundation models. Their stack alone: CV 0.961919.
   - **busyaprime** ("Route or distance? Both", **LB 0.96169**) = goodpjw2008's 48 + their own 5
     members, logistic stack: CV 0.961988. Their output has `oof_ours.npz` (5 members, folds seed 33)
     and `oof_stacks.npz`.
   - **najiama** dataset `najiama/s6e10-oof` (LB 0.96165, CV 0.96192): 3 blends
     (`0X_blend_oof.csv`, `0X_submission.csv`), seed-42 folds.
4. The public measurements (busyaprime) show that stacking these members moves the LB in the CV
   direction, with LB ≈ CV − 0.0003. That's the same offset we see.

**Model 4 = one logistic-regression stack over: our 8 members + goodpjw2008's 48 + busyaprime's 5
(+ najiama's blends as an experiment).** Nothing new is trained on GPU. It's a CPU notebook of about
10–20 minutes. Expected CV is about 0.96200 → LB about 0.96165–0.96172, which is top 100, probably top 60.

**Honesty rule:** most of these members are other people's public work. That's allowed and common in
Playground (the notebooks are public, Apache 2.0, and say they're meant for stacking). But the PDF and the
notebook must **credit them by name and link**, and must show what *our* members add on top.

---

## 1. Hard rules (same as CLAUDE.md, read twice)
1. Never train locally. The stack runs on Kaggle (a CPU kernel is enough). Local work is limited to file
   edits, light numpy checks of saved files, the PDF and the tracker.
2. Don't poll in short loops. After pushing, tell the user "it's running" and STOP.
3. Wrap every risky block in try/except that writes `/kaggle/working/error_<name>.txt`.
4. Always submit and always write the PDF, whatever the score (user rule). The PDF must explain the rank
   change and why.
5. Max **4 submissions** for Model 4 today. Submit in the order of §6. Stop early if a step clearly loses.
6. Windows: for `kaggle datasets version`, `cd` into the folder and use `-p .`. ASCII-only console prints.

---

## 2. Files to create
```
final_models/model_4/
  IMPLEMENTATION_PLAN.md            (this file)
  build_notebook.py                 writes Final_Model_4_MegaStack.ipynb
  Final_Model_4_MegaStack.ipynb
  kaggle_push/  (notebook copy + kernel-metadata.json)
  outputs/      (downloaded after the run)
  make_report.py   (copy of model_3/make_report.py, edited per §8)
  report_figures/
  Final_Model_4_Report.pdf          (after the first scored submission)
```

---

## 3. Step 1 — add Model 3's vectors to our private dataset

```bash
D="$TEMP/ds_outputs"; rm -rf "$D"; mkdir -p "$D"
R="C:/Users/mitansh/Desktop/KAGGLE HACKATHONS/airline-satisfaction-playground-s6e10/final_models"
cp "$R"/model_1/outputs/{oof_xgb_m1.npy,test_xgb_m1.npy,fold_ids_m1.npy} "$D/"
cp "$R"/model_2/outputs/{oof_realmlp_pub.npy,test_realmlp_pub.npy,oof_realmlp_fe.npy,test_realmlp_fe.npy} "$D/"
for n in lgb_m3 cat_m3 xgb_bin4096 xgb_d10 xgb_tuned; do cp "$R"/model_3/outputs/{oof_$n.npy,test_$n.npy} "$D/"; done
cp "$R"/model_3/outputs/og_features.npy "$D/"
echo '{"title": "s6e10-final-model-outputs", "id": "mitanshkanani/s6e10-final-model-outputs", "licenses": [{"name": "CC0-1.0"}]}' > "$D/dataset-metadata.json"
cd "$D" && kaggle datasets version -p . -m "add model 3 member vectors"
```
Then check once that `kaggle datasets files mitanshkanani/s6e10-final-model-outputs` lists 19 files
(`oof_`/`test_` for 8 members = 16, plus fold ids, og_features; a 2-minute wait is fine).

---

## 4. Step 2 — the notebook (`build_notebook.py`, new file, no GPU, no pip installs)

Same builder style as `model_3/build_notebook.py` (`md(...)` / `code(...)` helpers and nbformat).
Cells:

### 4.1 Title (markdown)
"Final Model 4 — mega-stack: our 8 members + goodpjw2008's 48 + busyaprime's 5 (+ najiama blends)".
Include a **Credits** list with links:
- goodpjw2008, *S6E10 | TabPFN + Route Categories | LB 0.96160*, https://www.kaggle.com/code/goodpjw2008/s6e10-tabpfn-route-categories-lb-0-96160 (Apache 2.0)
- busyaprime, *S6E10 | Route or distance? Both | LB 0.96169*, https://www.kaggle.com/code/busyaprime/s6e10-route-or-distance-both-lb-0-96169
- najiama, dataset *s6e10-oof*, https://www.kaggle.com/datasets/najiama/s6e10-oof
- teejmahal20, the original dataset.

### 4.2 Setup and data
```python
import glob, json, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
T0 = time.time(); OUT = Path("/kaggle/working")
def find(pattern, must=True):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits or not must, f"{pattern} not found"; return hits
TRAIN = [p for p in find("train.csv") if "playground-series-s6e10" in p][0]
TEST = [p for p in find("test.csv") if "playground-series-s6e10" in p][0]
tr, te = pd.read_csv(TRAIN), pd.read_csv(TEST)
TARGET = "satisfaction"; y = tr[TARGET].astype(int).values; NTR = len(tr)
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(NTR), y))
fold_ids = np.zeros(NTR, np.int8)
for k, (_, b) in enumerate(FOLDS): fold_ids[b] = k
FID = find("fold_ids_m1.npy")[0]
assert (np.load(FID) == fold_ids).all(), "fold ids differ from Model 1 - STOP"
OOF, TEST_P, SRC = {}, {}, {}      # name -> vector (probability, or logit when SRC says 'logit')
def add(name, oof, tst, src):
    oof, tst = np.asarray(oof, float), np.asarray(tst, float)
    assert len(oof) == NTR and len(tst) == len(te), f"{name}: wrong length"
    assert np.isfinite(oof).all() and np.isfinite(tst).all(), f"{name}: NaN/inf"
    OOF[name], TEST_P[name], SRC[name] = oof, tst, src
```

### 4.3 Load our 8 members
```python
d = Path(FID).parent
for n in ["xgb_m1", "realmlp_pub", "realmlp_fe", "lgb_m3", "cat_m3", "xgb_bin4096", "xgb_d10", "xgb_tuned"]:
    add(f"our_{n}", np.load(d / f"oof_{n}.npy"), np.load(d / f"test_{n}.npy"), "ours")
```

### 4.4 Load goodpjw2008's 48 (kernel output: `oof_members.csv` + `test_members.csv`, both with an `id` column)
```python
try:
    mo_path = find("oof_members.csv")
    assert len(mo_path) == 1, mo_path
    mo = pd.read_csv(mo_path[0]).set_index("id").reindex(tr["id"])
    mt = pd.read_csv(mo_path[0].replace("oof_members", "test_members")).set_index("id").reindex(te["id"])
    assert list(mo.columns) == list(mt.columns)
    assert not mo.isna().any().any() and not mt.isna().any().any(), "ids do not match"
    for c in mo.columns:
        add(f"gp_{c}", mo[c].values, mt[c].values, "goodpjw2008")
    print("goodpjw2008 members:", mo.shape[1])
except Exception:
    (OUT / "error_goodpjw.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
```

### 4.5 Load busyaprime's 5 (`oof_ours.npz`, `oof_stacks.npz`) — the format is unknown, so inspect first
```python
try:
    for f in find("oof_ours.npz") + find("oof_stacks.npz"):
        z = np.load(f, allow_pickle=True)
        print(f, {k: z[k].shape for k in z.files})          # PRINT the keys: needed to debug
    z = np.load(find("oof_ours.npz")[0], allow_pickle=True)
    # Expected: pairs like "<name>_oof" (len NTR) and "<name>_test" (len 299844), or arrays of shape (NTR, k)
    # with the test arrays in the same file. Add every pair whose lengths match; skip the rest.
    keys = z.files
    for k in keys:
        a = z[k]
        if a.ndim == 1 and len(a) == NTR:
            base = k.replace("oof_", "").replace("_oof", "")
            tk = [t for t in keys if t != k and base in t and z[t].ndim == 1 and len(z[t]) == len(te)]
            if tk:
                add(f"ba_{base}", a, z[tk[0]], "busyaprime")
    print("busyaprime members added:", [n for n in OOF if n.startswith("ba_")])
except Exception:
    (OUT / "error_busyaprime.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
```
If no `ba_` member could be paired, that's fine: carry on without them, and the PDF says so. Don't guess
the format in a second push unless the printed keys make it obvious.

### 4.6 Load najiama's blends (dataset files `0X_blend_oof.csv`, `0X_submission.csv`)
```python
try:
    for f in find("*_blend_oof.csv"):
        b = Path(f).name.split("_")[0]
        o = pd.read_csv(f); s = pd.read_csv(Path(f).with_name(f"{b}_submission.csv"))
        o = o.set_index("id").reindex(tr["id"]) if "id" in o.columns else o
        s = s.set_index("id").reindex(te["id"])
        add(f"nj_{b}", o[TARGET].values, s[TARGET].values, "najiama")
except Exception:
    (OUT / "error_najiama.txt").write_text(traceback.format_exc()); print(traceback.format_exc())
```
**Caution:** a blend's own weights may have been fitted on the full OOF, so its OOF is slightly
optimistic. That's why najiama is only an experiment (stack D in §4.8), judged on the LB.

### 4.7 Logit transform (handles members that are already logits or ranks)
```python
def to_logit(v):
    if v.min() >= 0 and v.max() <= 1:
        p = np.clip(v, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
    return (v - v.mean()) / v.std()     # already a score/logit: standardise only
Z = {n: to_logit(OOF[n]) for n in OOF}; ZT = {n: to_logit(TEST_P[n]) for n in OOF}
# Same transform for oof and test of one member: if min/max fall on different sides of [0,1], use the oof's rule for both.
SINGLE = {n: float(roc_auc_score(y, OOF[n])) for n in OOF}
print(pd.Series(SINGLE).sort_values(ascending=False).round(6).to_string())
```
(Implement the last comment properly: decide `is_prob = OOF[n].min()>=0 and OOF[n].max()<=1` once
per member and apply the same rule to its oof and test.)

### 4.8 Stacks (cross-validated on OUR folds, so the printed CV is honest)
```python
def stack_cv(names, C=1.0):
    A = np.column_stack([Z[n] for n in names]); AT = np.column_stack([ZT[n] for n in names])
    cv = np.zeros(NTR)
    for a, b in FOLDS:
        cv[b] = LogisticRegression(C=C, max_iter=3000).fit(A[a], y[a]).decision_function(A[b])
    lr = LogisticRegression(C=C, max_iter=3000).fit(A, y)
    pt = 1 / (1 + np.exp(-lr.decision_function(AT)))
    folds = [float(roc_auc_score(y[b], cv[b])) for _, b in FOLDS]
    return dict(cv=float(roc_auc_score(y, cv)), folds=folds, w=dict(zip(names, lr.coef_[0].round(4).tolist())), test=pt, oof=cv)

ours = [n for n in OOF if SRC[n] == "ours"]; gp = [n for n in OOF if SRC[n] == "goodpjw2008"]
ba = [n for n in OOF if SRC[n] == "busyaprime"]; nj = [n for n in OOF if SRC[n] == "najiama"]
PLAN = {
  "A_ours8":            ours,                  # sanity: about 0.96146
  "B_gp48":             gp,                    # sanity: about 0.96192 (their published number)
  "C_gp48_ours8":       gp + ours,             # main candidate 1
  "C2_gp48_ours8_ba":   gp + ours + ba,        # main candidate 2
  "D_all_plus_najiama": gp + ours + ba + nj,   # experiment
}
ST = {}
for k, names in PLAN.items():
    if not names: continue
    for C in ([1.0, 0.05] if k.startswith("C") else [1.0]):
        key = f"{k}_C{C}"
        try:
            ST[key] = stack_cv(names, C); print(f"{key:28s} n={len(names):3d} CV {ST[key]['cv']:.6f}", flush=True)
        except Exception:
            (OUT / f"error_{key}.txt").write_text(traceback.format_exc())
```
LR on about 60 columns × 630k rows × 6 fits takes about 1–2 min per stack on CPU. If it's much slower,
use `solver="newton-cholesky"`.

**Our members' marginal value** (for the PDF, cheap):
`ST["C_gp48_ours8_C1.0"]["cv"] - ST["B_gp48_C1.0"]["cv"]`, plus per-fold differences (how many folds go up).

### 4.9 Save
```python
def write_sub(pred, fname):
    sub = pd.DataFrame({"id": te["id"].values, TARGET: pred})
    assert len(sub) == 299844 and sub["id"].is_unique and sub[TARGET].between(0, 1).all() and not sub[TARGET].isna().any()
    sub.to_csv(OUT / fname, index=False)
for k, v in ST.items():
    write_sub(v["test"], f"sub_{k}.csv")
best = max([k for k in ST if not k.startswith("D")], key=lambda k: ST[k]["cv"])   # D is never auto-chosen
write_sub(ST[best]["test"], "submission.csv")
np.save(OUT / "stack_oof_best.npy", ST[best]["oof"].astype(np.float32))
json.dump(dict(model="Final Model 4 - mega-stack", single_auc=SINGLE, sources=SRC,
               stacks={k: dict(cv=v["cv"], folds=v["folds"], weights=v["w"]) for k, v in ST.items()},
               best=best, prev_best_cv=0.961462, prev_best_lb=0.96103,
               corr_to_our_xgb={n: float(pd.Series(OOF[n]).corr(pd.Series(OOF["our_xgb_m1"]), method="spearman")) for n in OOF},
               seconds=round(time.time() - T0, 1)), open(OUT / "results_m4.json", "w"), indent=1)
```
(Spearman of about 60 columns on 630k rows takes about 1 min. Fine.)

### 4.10 Kaggle push — `kaggle_push/kernel-metadata.json`
```json
{
  "id": "mitanshkanani/s6e10-final-model-4-megastack",
  "title": "S6E10 Final Model 4 MegaStack",
  "code_file": "Final_Model_4_MegaStack.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": false,
  "competition_sources": ["playground-series-s6e10"],
  "dataset_sources": ["mitanshkanani/s6e10-final-model-outputs", "najiama/s6e10-oof"],
  "kernel_sources": ["goodpjw2008/s6e10-tabpfn-route-categories-lb-0-96160", "busyaprime/s6e10-route-or-distance-both-lb-0-96169"]
}
```
No `machine_shape`. CPU only, so it doesn't use the 2-GPU-session limit.
```bash
cd final_models/model_4 && python build_notebook.py && cp Final_Model_4_MegaStack.ipynb kaggle_push/
cd kaggle_push && kaggle kernels push -p .
```
Then tell the user "it's running (about 15 min)" and STOP.

---

## 5. Step 3 — after the run
```bash
cd final_models/model_4 && rm -rf outputs && mkdir outputs
kaggle kernels output mitanshkanani/s6e10-final-model-4-megastack -p outputs -o -q
ls outputs; for f in outputs/error_*.txt; do [ -f "$f" ] && tail -5 "$f"; done
python -c "import json;r=json.load(open('outputs/results_m4.json'));print({k:round(v['cv'],6) for k,v in r['stacks'].items()}, r['best'])"
```
Sanity checks before submitting (if any fails, STOP and tell the user):
- `B_gp48` CV is within ±0.00005 of 0.961919. If it isn't, the ids or the logit transform are wrong.
- `A_ours8` CV is about 0.96146.
- The best C-stack CV is > 0.96192.

---

## 6. Step 4 — submissions (max 4 today, in this order; stop when a step loses)

| # | file | why | submit message |
|---|---|---|---|
| 1 | best of `C_*` (= `submission.csv`) | main candidate | `Final Model 4 \| gp48+ours8 stack \| CV <x>` |
| 2 | best of `C2_*` if it differs from #1 and its CV ≥ #1's CV + 0.00002 | adds busyaprime's 5 | `Final Model 4b \| +busyaprime5 \| CV <x>` |
| 3 | `D_all_plus_najiama_C1.0` | experiment; its CV may be optimistic, so the LB judges | `Final Model 4c \| +najiama blends \| CV <x>` |
| 4 | keep in reserve | only if #1–#3 show something to follow up | |

After each submission, check status once after about 60 s
(`kaggle competitions submissions playground-series-s6e10 -v --page-size 1`), then run
`python final_models/leaderboard_tracker.py`.

Expected: #1 LB about 0.96165 (CV − 0.0003), which is top ~70–100. #2 about +0.00005.
Public-LB noise between near-copies is about ±0.0001, so don't over-read a 0.00002 difference.

---

## 7. Step 5 — tracker
No code change. `label_for` takes the text before `|`, so the bars are "Final Model 4", "Final Model 4b",
"Final Model 4c". Run it after every submission.

---

## 8. Step 6 — the PDF (after the first scored submission; update it after the last)
Copy `model_3/make_report.py`, read `outputs/results_m4.json`, and keep the helpers. Sections:
1. **Executive summary:** Model 2 (best so far) vs every Model 4 submission (CV, LB, LB − CV, rank before → after).
2. **Why Model 4:** the Model 3 lesson (same-family members add ~0). The gap to rank 100 is +0.00057. The public members carry the information we lack: aux-task features, a second view, TabPFN/TabICL.
3. **Credits** (mandatory): goodpjw2008, busyaprime, najiama, teejmahal20, with links and licences. One paragraph that says plainly which part of the score is theirs and which is ours.
4. **Members table:** source, count, best/median single CV, Spearman vs our XGB (group summary; the full list goes in an appendix table).
5. **Stacks:** all A–D results with CV and per-fold AUC, plus a bar chart. **Our 8 members' marginal value** = C − B (CV and folds up/down).
6. **Leaderboard:** embed `rank_over_time.png` and `submissions_scores.png` (full width, separately).
7. **Rank change and why** (mandatory either way): compare with the rank 100 / rank 50 cutoffs from `history.csv`, and give LB − CV vs the usual −0.0003 to −0.0004.
8. **What went wrong / what we learned:** any error files and fixes, and whether najiama's blend helped or was optimistic.
9. **Next steps** (§10).

Check the PDF the cheap way: render 2 pages with pymupdf at dpi 45.

---

## 9. Done checklist
- [ ] dataset version with the Model 3 vectors (19 files)
- [ ] kernel run COMPLETE, `results_m4.json` downloaded, sanity checks passed
- [ ] submissions made (≤ 4), each COMPLETE with a public score, tracker run after each
- [ ] `Final_Model_4_Report.pdf` with credits and the rank-change explanation
- [ ] CLAUDE.md "Current state" + README updated; tell the user CV, LB, rank before → after, submissions used

## 10. After Model 4 (Model 5 ideas: our own new information, don't do now)
These are the ideas *inside* goodpjw2008's members. Re-implementing them ourselves makes our score less
dependent on others:
1. **Auxiliary-task features:** for each of the 13 ratings + Class, predict the column from the other 20
   (fold-safe). Use the expected value and the probability of the actual value as features
   (goodpjw2008 Part 4: XGB +0.00014 on fold 0).
2. **TabPFN-3.5 with Flight Distance declared categorical** (Part 8, the best single new member).
3. More RealMLP seeds, with the aux features (their Part 6 rule: give new features to the *most different* member).
4. Private-LB thinking: public LB is 20% of test. Pick the final 2 submissions by CV, not public rank.
