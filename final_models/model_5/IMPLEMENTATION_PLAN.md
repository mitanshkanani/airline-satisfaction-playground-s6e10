# Final Model 5 — Smarter stacker + pseudo-label students + new-seed RealMLPs (plan for the implementing agent)

> Read `CLAUDE.md`, then this whole file, before writing code. Code given here is meant to be used as
> written. Two Kaggle kernels (Stage A on CPU, Stage B on GPU) plus one final CPU stack kernel.
> **Submissions: at most 3 for Model 5.** Always submit the best, and always write the PDF (user rule).

---

## 0. Where we are

| | CV | Public LB | Rank |
|---|---|---|---|
| Model 4 = LR stack of 64 members (ours 8 + goodpjw2008 48 + busyaprime 5), C=0.05 | **0.961990** | **0.96169** | **#29 / 920** |
| Board 2026-10-06 13:52 UTC | | #1 0.96180 · #10 0.96172 · #29 0.96169 · #50 0.96168 · #100 0.96161 | |

**Goal: top 10, i.e. public LB ≥ 0.96172–0.96175.** That's only +0.00003 to +0.00006 on the LB, but it's
below the public-board noise (±0.0001–0.0002 between two stacks). So we aim for a **CV gain of at least
+0.00005, up in 5/5 folds**. That's a real improvement that also helps on the private board (80% of the
test set), which is the one that decides the final ranking.

### What Model 4 taught us (facts from `Final_Model_4_Report.pdf` and `outputs/results_m4.json`)
1. The stack gains only from members that carry **different information or different errors**. Our 8
   members added −0.00001 on top of goodpjw2008's 48 (Spearman vs our XGB is 0.97–0.99).
2. busyaprime's 5 members added **+0.00008**, almost all of it through their RealMLP (largest weight,
   +0.31), although its own CV (0.96122) is no better than ours. One explanation we can test: it was
   trained on **different folds (seed 33)**, so its out-of-fold errors are less correlated with the
   seed-42 members. That suggests *cheap diversity*: retrain our best members on new fold seeds.
3. The stacker is a plain logistic regression with one weight per member for every row. Its weights
   can't change by passenger segment (business vs personal travel, class), though members are better
   in different segments.
4. Exact copies of original rows are rare (0% of train rows match an original row on all 21 columns,
   checked locally). So the "snap to the original row" trick has nothing to snap to. **Skip it.**

### Model 5 = three cheap, independent ways to beat 0.961990, each gated by CV
| stage | what | where | expected gain | cost |
|---|---|---|---|---|
| **A** | better stacker on the same 64 members: segment-aware LR, LightGBM level-2, blend of the two | CPU kernel | +0.00002 to +0.00006 | ~20 min |
| **B1** | **pseudo-label students**: XGB + RealMLP trained on train + confidently labelled test rows (labels from the Model 4 stack) | GPU kernel | +0.00002 to +0.00008 | ~60 min |
| **B2** | **fold-seed diversity**: our RealMLP-B + XGB-tuned retrained on fold seeds 33 and 2026 | same GPU kernel | +0.00002 to +0.00005 | ~50 min |
| **C** | final stack = 64 + accepted B members, with the best stacker from A | CPU kernel | sum of the above | ~20 min |

A member or stacker is **accepted** only if it raises the stack CV by ≥ +0.00001 **and** is up in ≥ 4 of 5 folds.

---

## 1. Hard rules (CLAUDE.md, repeated)
- Never train locally. Don't poll: after each push say "it's running" and STOP.
- try/except around every block → `/kaggle/working/error_<name>.txt`.
- Max 2 GPU sessions at once. No `machine_shape`.
- **Folds:** all stacking is scored on `StratifiedKFold(5, shuffle=True, random_state=42)`. The B2
  members are trained on other fold seeds on purpose: their OOF predictions are still out-of-fold
  for every row, which is all the stacker needs (busyaprime did exactly this).
- Credit goodpjw2008, busyaprime and najiama in the notebook and the PDF, as in Model 4.

---

## 2. Files
```
final_models/model_5/
  IMPLEMENTATION_PLAN.md
  stage_a/  build_notebook.py -> Final_Model_5A_Stacker.ipynb, kaggle_push/, outputs/
  stage_b/  build_notebook.py -> Final_Model_5B_Members.ipynb, kaggle_push/, outputs/
  stage_c/  build_notebook.py -> Final_Model_5C_FinalStack.ipynb, kaggle_push/, outputs/
  make_report.py, report_figures/, Final_Model_5_Report.pdf
```

---

## 3. Stage A — better stacker (CPU kernel)

### 3.0 Prep: upload Model 4's stack to our dataset
Add to the private dataset `mitanshkanani/s6e10-final-model-outputs` (same procedure as before: copy all
existing files to `$TEMP/ds_outputs`, add the new ones, `cd` there, `kaggle datasets version -p .`):
- `final_models/model_4/outputs/stack_oof_best.npy` → rename to `oof_stack_m4.npy`
- `final_models/model_4/outputs/submission.csv` → save its `satisfaction` column as `test_stack_m4.npy` (float32, test order)

(Stage B needs these for the pseudo-labels. Stage A doesn't.)

### 3.1 Notebook
Copy `final_models/model_4/build_notebook.py` to `stage_a/build_notebook.py`. Keep cells 0–5 unchanged
(loading all members, the logit transform) and the same `kernel-metadata.json` sources (new id
`mitanshkanani/s6e10-final-model-5a-stacker`, CPU, internet off). **Drop the najiama members** (not used
in Model 5: the LB said they don't help). Replace the stacks section with the following.

```python
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
names = [n for n in OOF if SRC[n] != "najiama"]                       # the 64 of Model 4
A = np.column_stack([Z[n] for n in names]).astype(np.float32)
AT = np.column_stack([ZT[n] for n in names]).astype(np.float32)
# context columns: segments where members may deserve different weights
ctx_cols = ["Type of Travel", "Class", "Customer Type"]
seg_tr = tr[ctx_cols].astype(str).agg("|".join, axis=1).values
seg_te = te[ctx_cols].astype(str).agg("|".join, axis=1).values
RES = {}

def score(name, oof, tst):
    folds = [float(roc_auc_score(y[b], oof[b])) for _, b in FOLDS]
    RES[name] = dict(cv=float(roc_auc_score(y, oof)), folds=folds); TESTS[name] = tst; OOFS[name] = oof
    print(f"{name:24s} CV {RES[name]['cv']:.6f}  folds {np.round(folds, 6).tolist()}", flush=True)
TESTS, OOFS = {}, {}

# (1) baseline: Model 4 stacker (must reproduce ~0.961990)
def lr_stack(Atr, ytr, Ava, C=0.05):
    m = LogisticRegression(C=C, max_iter=3000).fit(Atr, ytr); return m.decision_function(Ava), m
oof = np.zeros(NTR)
for a, b in FOLDS: oof[b] = lr_stack(A[a], y[a], A[b])[0]
score("lr_global", oof, lr_stack(A, y, AT)[1].decision_function(AT))

# (2) segment-aware LR: global LR logit + a per-segment LR on the same members, blended 50/50 in logit space
#     (per-segment LR alone overfits the small segments; the global term keeps it stable)
def seg_lr(Atr, ytr, segtr, Ava, segva, C=0.05):
    g = LogisticRegression(C=C, max_iter=3000).fit(Atr, ytr)
    out = g.decision_function(Ava).copy()
    for s in np.unique(segva):
        itr, iva = segtr == s, segva == s
        if itr.sum() < 20000 or len(np.unique(ytr[itr])) < 2: continue
        m = LogisticRegression(C=C, max_iter=3000).fit(Atr[itr], ytr[itr])
        out[iva] = 0.5 * out[iva] + 0.5 * m.decision_function(Ava[iva])
    return out
oof = np.zeros(NTR)
for a, b in FOLDS: oof[b] = seg_lr(A[a], y[a], seg_tr[a], A[b], seg_tr[b])
score("lr_segment", oof, seg_lr(A, y, seg_tr, AT, seg_te))

# (3) LightGBM level-2 on member logits + raw context (small, strongly regularised)
CTX = pd.concat([tr, te], ignore_index=True)[["Type of Travel", "Class", "Customer Type", "Flight Distance", "Age"]].copy()
for c in ["Type of Travel", "Class", "Customer Type"]: CTX[c] = CTX[c].astype("category").cat.codes
L2 = np.column_stack([np.vstack([A, AT]), CTX.values.astype(np.float32)])
L2tr, L2te = L2[:NTR], L2[NTR:]
P2 = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_child_samples=2000, feature_fraction=0.5,
          bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, n_jobs=-1, seed=0)
oof, tst = np.zeros(NTR), np.zeros(len(te))
for a, b in FOLDS:
    m = lgb.train(P2, lgb.Dataset(L2tr[a], y[a]), 3000, valid_sets=[lgb.Dataset(L2tr[b], y[b])],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict(L2tr[b], raw_score=True); tst += m.predict(L2te, raw_score=True) / 5
score("lgb_l2", oof, tst)

# (4) blends of the stackers (rank-free: logit-scale average, weights chosen on folds)
from scipy.stats import rankdata
def z(v): return (v - v.mean()) / v.std()
for w in (0.3, 0.5, 0.7):
    score(f"blend_lr_lgb_{w}", w * z(OOFS["lr_global"]) + (1 - w) * z(OOFS["lgb_l2"]),
          w * z(TESTS["lr_global"]) + (1 - w) * z(TESTS["lgb_l2"]))
    score(f"blend_seg_lgb_{w}", w * z(OOFS["lr_segment"]) + (1 - w) * z(OOFS["lgb_l2"]),
          w * z(TESTS["lr_segment"]) + (1 - w) * z(TESTS["lgb_l2"]))
```
**Careful with the blend weight:** choosing `w` from 3 values on the same OOF is a tiny bit optimistic.
That's acceptable with 3 values. Never use a fine grid.

LightGBM level-2 note: early stopping on the scored fold makes it slightly optimistic (the same issue busyaprime
mentioned). That's acceptable for comparing stackers. If `lgb_l2` wins by < 0.00002, prefer the LR variants.

Save: for every entry in `RES`, write `sub_A_<name>.csv` (convert to probability with `1/(1+exp(-v))`
for raw scores, or `rankdata(v)/len(v)` for the z-blends; both are valid for AUC). Also write
`results_m5a.json` (RES + per-fold) and `oof_<name>.npy` for the best one.

**Decision A:** `best_A` = the highest CV among the stackers. If `best_A` − `lr_global` ≥ +0.00002 and it's
up in ≥ 4/5 folds → **submission #1** (`Final Model 5A | <name> | CV <x>`). Otherwise don't submit;
`lr_global` stays the stacker for Stage C.

---

## 4. Stage B — new members (GPU kernel)

Copy `final_models/model_3/build_notebook.py` (it has the features, the teachers, `run_cv`, `fit_xgb`,
and the RealMLP config via Model 2's cells) into `stage_b/build_notebook.py`. Keep everything up to and
including `run_cv` and the `XGB_BASE`/`fit_xgb` definitions. Delete Model 3's member runs and stack
cells. Kernel id: `mitanshkanani/s6e10-final-model-5b-members`, GPU, internet on (pytabkit), same
datasets as Model 3.

Keep `realmlp_fe`'s exact setup from Model 2 (the `REALMLP` dict, `nn_frame`, 6 epochs, the
`te_flag=True` path). Copy Model 2's RealMLP `run_cv` as `run_cv_nn` (it builds `RealMLP_TD_Classifier`
per fold), and add a `folds=` argument to both runners (see B2).

### B1. Pseudo-label students
Pseudo-labels come from the Model 4 stack's test predictions (`test_stack_m4.npy`, about 0.9617 LB
quality, clearly better than any single member):
```python
PT = np.load(find_one("test_stack_m4.npy")).astype(float)        # test-order probabilities
conf = (PT > 0.995) | (PT < 0.005)
print("pseudo rows:", conf.sum(), "of", len(PT))                   # expect roughly 40-60%
PX_idx = np.where(conf)[0]; PY = (PT[PX_idx] > 0.5).astype(int)
```
Inside each fold, append the pseudo rows to the **training part only** (never to the validation fold):
```python
def fit_with_pseudo(fit_fn):
    def fit(Xa, ya, Xb, yb):
        Xp = XT_test_te.iloc[PX_idx]           # test rows WITH this fold's target encoding (see below)
        return fit_fn(pd.concat([Xa, Xp]), np.r_[ya, PY], Xb, yb)
    return fit
```
Implement it inside `run_cv`. After `add_te` returns `(Xb, Xt)`, `Xt` is the test frame with this fold's
TE, so the pseudo rows are `Xt.iloc[PX_idx]`. Add a `pseudo=False` argument to `run_cv`/`run_cv_nn`:
```python
if pseudo:
    Xa = pd.concat([Xa, Xt.iloc[PX_idx]]); ya_fit = np.r_[y[a], PY]
else:
    ya_fit = y[a]
predict = fit_fn(Xa, ya_fit, Xb, y[b])
```
Members:
- `xgb_pl`: `fit_xgb(max_depth=9, min_child_weight=55, subsample=0.92, colsample_bytree=0.8, colsample_bynode=0.5, reg_lambda=3.55, reg_alpha=0.012, gamma=0.26)` (the `xgb_tuned` params), `pseudo=True`.
- `realmlp_pl`: RealMLP-B setup (6 epochs), `pseudo=True`.

**Leak warning (put it in the notebook and the PDF):** the stack that made the pseudo-labels was fitted
on all train rows, including each validation fold. So the students' OOF is slightly optimistic. That's
why B1 members always get their **own** submission (judged on the LB as well as CV), and are never
mixed silently into a stack.

### B2. Fold-seed diversity (what made busyaprime's RealMLP valuable)
Train the two strongest of our members again on **different fold splits**:
```python
def folds_for(seed):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(NTR), y))
```
Pass `folds=folds_for(33)` / `folds_for(2026)` into the runners (default = `FOLDS`). Members:
- `realmlp_fe_f33`, `realmlp_fe_f2026`: the RealMLP-B setup, model `random_state` = the fold seed.
- `xgb_tuned_f33`: the `xgb_tuned` params, fold seed 33, `random_state=33`.

Order in the notebook: `xgb_pl` → `xgb_tuned_f33` → `realmlp_fe_f33` → `realmlp_pl` → `realmlp_fe_f2026`
(cheap to expensive). Each is saved the moment it finishes (`run_cv` already does that), so a timeout
loses only the last one. Expected runtime: XGB ~3 min each, RealMLP-B ~15 min each, so about 65 min total.

Save `results_m5b.json` (per member: CV, folds, seconds, pseudo flag, fold seed).

---

## 5. Stage C — final stack (CPU kernel)

Copy the Stage A notebook. Add the Stage B outputs as an input: download `stage_b/outputs`, add the
`.npy` files to our dataset version, then attach as before. Members = the 64 + every B member that
loaded. Run:
1. `lr_global` on the 64 (reference, ~0.961990).
2. **Greedy acceptance:** for each B member in order of single CV, add it to the current set if it
   raises `lr_global` CV by ≥ +0.00001 and is up in ≥ 4/5 folds. Print each decision.
3. Do it twice: **C_clean** = only the B2 members (no pseudo-labels), and **C_pl** = B2 + B1.
4. Apply `best_A`'s stacker (if Stage A found one) to C_clean and C_pl as well.
5. Write `sub_C_clean.csv`, `sub_C_pl.csv` and `results_m5c.json` (all CVs, folds, accepted members, weights).

### Submissions (Model 5 total ≤ 3, including any from Stage A)
| # | what | submit if |
|---|---|---|
| 1 | Stage A best stacker | CV ≥ 0.961990 + 0.00002 and up in 4/5 folds |
| 2 | `C_clean` (best stacker) | CV ≥ best submitted CV + 0.00002 |
| 3 | `C_pl` | CV ≥ C_clean + 0.00003 (pseudo-labels must clearly pay, given the leak) |

Message format: `Final Model 5A | ...`, `Final Model 5 | clean stack | CV x`, `Final Model 5pl | pseudo-label stack | CV x`.
Run `python final_models/leaderboard_tracker.py` after each submission.

**Final-submission note for the end of the competition (write it in the PDF):** Kaggle picks the 2
submissions marked as final, and they're scored on the private 80%. Pick the best `C_clean` (no leak) and
the best overall by CV, **not** by public rank.

---

## 6. PDF (`Final_Model_5_Report.pdf`, after the first scored submission; update it after the last)
Copy `model_4/make_report.py` (helpers + style). Sections:
1. **Executive summary:** Model 4 vs each Model 5 submission (CV, LB, LB − CV, rank before #29 → after).
2. **Why Model 5:** the three Model 4 lessons (§0) and the reason for each stage.
3. **Stage A:** a table of all stackers (CV + 5 folds), and a bar chart. What segment-aware weights changed (the top 3 members per segment).
4. **Stage B:** a members table (single CV, fold seed, pseudo flag, runtime, Spearman vs `gp_realmlp_vb_aux` and vs `ba_realmlp`). Pseudo-label stats (rows used, share of positives, how accurate the pseudo-labels are against the stack's own OOF confidence on train: accuracy of `OOF>0.995 or <0.005` rows on train).
5. **Stage C:** the greedy acceptance log, final weights of the new members, C_clean vs C_pl.
6. **Leaderboard:** both tracker charts, each full width.
7. **Rank change and why** (mandatory either way, with the noise argument: top-10 spread vs ±0.0001–0.0002 public noise).
8. **What went wrong / lessons.** 9. **Credits.** 10. **Next steps.**

## 7. Done checklist
- [ ] dataset updated (`oof_stack_m4.npy`, `test_stack_m4.npy`)
- [ ] Stage A run, decision A made (submit or not)
- [ ] Stage B run, `results_m5b.json` downloaded, no unhandled errors
- [ ] Stage C run, submissions by the table (≤ 3 for Model 5), tracker after each
- [ ] PDF with the rank-change explanation and credits
- [ ] CLAUDE.md "Current state" + README updated; summary to the user (CV, LB, rank before → after, submissions used)

## 8. If Model 5 still isn't top 10 (Model 6 ideas, don't do now)
- Our own **TabPFN-3.5** member with Flight Distance categorical, trained on new fold seeds (the public TabPFN members carry big stack weights: +0.12, +0.09, +0.08).
- Aux-task features fed to the fold-seed RealMLPs.
- Multi-seed averaging of the whole stack's level-2 (bagged LR over bootstrap rows).
