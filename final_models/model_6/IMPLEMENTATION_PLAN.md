# Final Model 6 — "Everything public + more data per model + new deep-learning families"

> Read `CLAUDE.md`, then this whole file, before writing code. Three Kaggle kernels:
> **6A** (CPU: the library stack), **6B** (GPU: 10-fold re-training of our strongest members),
> **6C** (GPU: new deep-learning families, TabM first), then **6D** (CPU: the final stack).
> 6B and 6C can run **at the same time** (2 GPU sessions max). Submissions: **at most 4** for Model 6.
> Always submit the best and always write the PDF (user rule).

---

## 0. The situation, honestly

| | CV | Public LB | Rank |
|---|---|---|---|
| Our best: Model 4 (64 members) | 0.961990 | 0.96169 | #31 / 934 |
| Board 2026-10-06 15:23 UTC | | **#1 0.96180** · #5 0.96176 · **#10 0.96172** · #20 0.96171 · #30 0.96169 · #100 0.96162 | |

- **Top 10 = +0.00003 on the public LB; #1 = +0.00011.** The public LB uses ~20% of the test set
  (≈60k rows); the noise between two different strong stacks is about ±0.0001 (measured by thisray,
  kratosyan and busyaprime). So top-10 on the *public* board is partly luck. What we can control is a
  **real CV gain of about +0.0001 or more**, which wins on the *private* board (80% of the test set),
  and the private board decides the final ranking.

### What the whole field has learned (public evidence, read 2026-10-06)
1. **Public-library ceiling.** kratosyan stacked *every* public OOF library (124 members, 11 sources):
   nested CV 0.96205 → LB 0.96167. That's the same LB as our 64-member stack. More public libraries
   alone won't get us to the top 10.
2. **What moved that 124-member stack** (leave-one-source-out, kratosyan):
   - **sachith7's 10-fold members: about +0.0001.** A model trained on 90% of the rows instead of 80%
     is simply better, and its averaged test prediction comes from 10 models.
   - **TabPFN-3.5 / TabICL foundation-model members: about +0.0001** (a new *learning paradigm*).
   - busyaprime's RealMLP: +0.00003. Every other GBDT/RealMLP-on-similar-features source: +0.00001 to +0.00003.
3. **Our own measurements** (Models 3–5): same-family copies, seed copies, fold-seed copies and smarter
   stackers each add ≤ +0.00002. Pseudo-labels from a full-train stack **leak** (CV +0.00014, LB −0.00004).

### So Model 6 is built on the only two levers with measured value of about +0.0001 each
- **Lever 1, more data per model:** re-train our strongest *different* members with **10-fold CV** (and
  RealMLP with 2 seeds). Nobody has published a 10-fold RealMLP-B with our feature set (route-ID +
  two original-data teachers + nested TE).
- **Lever 2, new learning paradigms:** deep-learning families that nobody in the public set uses.
  - **TabM** (Gorishniy et al., ICLR 2025: "parameter-efficient ensembling of MLPs", 32 implicit MLPs in
    one network; state of the art on tabular benchmarks; in `pytabkit` as `TabM_D_Classifier`).
  - **Optional TabR** (a retrieval-augmented network: each row attends to its nearest *labelled* training
    rows; the same reason TabPFN helps, an in-context view of similar passengers/routes).
- **Plus the library base:** our 64 + every public library in kratosyan's list (about 130 members) + our clean
  Model 5 member, scored with a nested CV.

### Realistic expectation
| step | stack CV (nested) | public LB (≈ CV − 0.0003…0.0004) |
|---|---|---|
| 6A library stack (ours + all public) | ≈ 0.96205–0.96210 | ≈ 0.96167–0.96172 |
| + 6B 10-fold members | + 0.00003 … + 0.0001 | |
| + 6C TabM (and TabR) | + 0.00003 … + 0.0001 | |
| **6D final** | **≈ 0.9621–0.9622** | **≈ 0.9617–0.9619 → top-10 range, #1 possible but not promised** |

Every number above is a *hypothesis* until the gates (§6) measure it on our folds.

---

## 1. Hard rules (CLAUDE.md, repeated)
- Never train locally. After every push say "it's running" and STOP. Don't poll in loops.
- try/except around every member/block → `/kaggle/working/error_<name>.txt`; save every vector the moment it's done.
- Max 2 GPU sessions at once (6B and 6C together is fine; nothing else on GPU meanwhile). No `machine_shape`.
- **No leaks.** No pseudo-labels from full-train models. Target encoding stays nested inside each fold (`add_te`).
- Credit every public source by name and link in each notebook and in the PDF (they make up most of the score).
- Windows: `cd` + `-p .` for dataset uploads. ASCII-only console prints.

---

## 2. Files
```
final_models/model_6/
  IMPLEMENTATION_PLAN.md
  stage_a/  build_notebook.py -> Final_Model_6A_Library.ipynb,  kaggle_push/, outputs/
  stage_b/  build_notebook.py -> Final_Model_6B_TenFold.ipynb,   kaggle_push/, outputs/
  stage_c/  build_notebook.py -> Final_Model_6C_TabM.ipynb,      kaggle_push/, outputs/
  stage_d/  build_notebook.py -> Final_Model_6D_FinalStack.ipynb, kaggle_push/, outputs/
  make_report.py, report_figures/, Final_Model_6_Report.pdf
```

---

## 3. Stage 6A — the library stack (CPU, ~15–25 min)

**Goal:** the strongest leak-free baseline = ours + every public OOF library, scored with a **nested** CV.

1. `kaggle kernels pull kratosyan/s6e10-stacking-every-public-oof-library -p $TEMP/kr -m`. Reuse its
   **loader cells** (the `find_dir`, `add`, `by_id` helpers and one block per library) exactly. They are
   public and handle each library's file format and id alignment. Credit kratosyan in the notebook.
   Copy its `kernel-metadata.json` `dataset_sources` and `kernel_sources` lists into ours, and add:
   - `mitanshkanani/s6e10-final-model-outputs` (our vectors)
   - `busyaprime/s6e10-route-or-distance-both-lb-0-96169` if it isn't already in the list (busyaprime's 5 come from its `oof_ours.npz`; see the Model 4 notebook for the loader).
2. **Exclude najiama** (blends of other members, and optimistic; the LB said no in Model 4) and **any
   other source that's a blend or stack** (rule: if its single OOF AUC > 0.9618 it's a blend → skip).
3. Add **our members** (prefix `our_`): the 8 from Models 1–3 + `realmlp_fe_f2026` (Model 5's accepted clean member).
4. Deduplicate: if two members have Spearman > 0.9995 on OOF, keep the one with the higher AUC
   (e.g. goodpjw2008's 48 may appear twice through different libraries).
5. Logit transform as in Model 4 (probability → logit; anything outside [0,1] → standardise).
6. Stacks (**nested**: meta folds `StratifiedKFold(5, shuffle=True, random_state=7)`, as kratosyan):
   - `S_all_C1`, `S_all_C0.1`, `S_all_C0.02`: LR on all members.
   - **Leave-one-source-out** table with `C` = the best of the three: Δ CV for removing each source.
     Drop every source whose removal *improves* CV by ≥ 0.00001 → `S_pruned`.
   - Print and save: n members, CV, 5 meta-fold AUCs, LR weights summed per source.
7. Save `results_m6a.json`, `sub_6A_<best>.csv`, `oof_6A_best.npy`/`test_6A_best.npy` (stack logits),
   and **`member_list_6a.json`** (name → source) so 6D uses exactly the same members.

**Gate / submission 1:** if the best 6A stack's nested CV ≥ 0.962050, **submit it**
(`Final Model 6A | library stack <n> members | CV <x>`). It gives the honest library baseline on the LB.

Runtime: LR on ~140 columns × 700k rows × 6 fits ≈ 1–3 min per stack; the leave-one-source-out runs
about 12 stacks → ~25 min. Use `solver="newton-cholesky"` if lbfgs is slow.

---

## 4. Stage 6B — 10-fold re-training of our strongest different members (GPU, ~2.5 h)

Copy `final_models/model_5/stage_b/build_notebook.py` (it has the data, both teachers loaded from
`og_features.npy`, route features, `add_te`, `nn_frame`, `X_fe`, `XT`, `fit_xgb`, `fit_nn`, and a
`run_cv(name, fit_fn, X, folds=..., fold_seed=...)` that saves each member immediately). **Delete the
pseudo-label code** (PT, PX_idx and the `pseudo` branch). Kernel id
`mitanshkanani/s6e10-final-model-6b-tenfold`, GPU, internet on.

Change: folds for every member here are
```python
FOLDS10 = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(NTR), y))
```
and in `run_cv` the test prediction is averaged over `len(folds)` (replace the hard-coded `/ 5`). Members
(order = cheapest first; each saved when done):

| name | what | est. time on T4 |
|---|---|---|
| `xgb_tuned_k10` | `fit_xgb(**XGB_TUNED)` | ~8 min |
| `cat_k10` | CatBoost GPU, Model 3's `fit_cat` (copy it from `model_3/build_notebook.py`) | ~15 min |
| `realmlp_fe_k10_s0` | `fit_nn(seed=0)`, 6 epochs | ~30 min |
| `realmlp_fe_k10_s1` | `fit_nn(seed=1)`, 6 epochs | ~30 min |
| `realmlp_pub_k10` | the public RealMLP recipe on raw columns + categorical twins (Model 2's `realmlp_pub`: `nn_frame(base_frame())`, `te_flag=False`, 3 epochs) | ~20 min |

(`run_cv` already calls `add_te`. For `realmlp_pub_k10` add a `te_flag` argument and pass `False`.)

Write `results_m5b`-style `results_m6b.json` (CV, folds, seconds, k=10) after **each** member.
OOF AUC check: every 10-fold member should be about +0.0001 to +0.0002 above its 5-fold version
(e.g. RealMLP-B 0.96113 → ~0.9612–0.9613). If it isn't, note it, but keep going.

---

## 5. Stage 6C — new deep-learning families (GPU, ~2–3 h; runs in parallel with 6B)

Same base notebook as 6B (copy 6B's builder after it's written; delete its member list). Kernel id
`mitanshkanani/s6e10-final-model-6c-tabm`, GPU, internet on. **Folds: 10-fold** (`FOLDS10`, same as 6B).

### 5.1 TabM (main)
```python
try:
    from pytabkit import TabM_D_Classifier
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "pytabkit"], check=True)
    from pytabkit import TabM_D_Classifier
def fit_tabm(seed=0, **over):
    def fit(Xa, ya, Xb, yb):
        m = TabM_D_Classifier(device="cuda", random_state=seed, verbosity=0, val_metric_name="1-auc_ovr",
                              n_epochs=over.pop("n_epochs", 8), **over)
        m.fit(Xa, ya, X_val=Xb, y_val=yb, cat_col_names=nn_cats)
        return lambda X: m.predict_proba(X)[:, 1]
    return fit
```
- **Fold-0 screen first** (cheap): run TabM on fold 0 only, on `X_fe` (the RealMLP-B input: raw + twins +
  route + teacher logits + TE), with `n_epochs` 4 and 8; print the AUC and seconds. If a constructor
  argument name differs in the installed version, print `help(TabM_D_Classifier.__init__)` into
  `error_tabm_args.txt` and fall back to defaults (`TabM_D_Classifier(device="cuda", random_state=seed)`).
- Then the full 10-fold members:
  - `tabm_fe_k10_s0`: `X_fe`, the better epoch count from the screen.
  - `tabm_fe_k10_s1`: same, seed 1 (only if `tabm_fe_k10_s0` finished in < 70 min).
- Expected single CV: about 0.9610–0.9614. What matters is its **stack** contribution. TabM's implicit
  ensemble is a different inductive bias from RealMLP's and GBDTs'.

### 5.2 TabR (optional, only if time remains: started with < 5 h of session used)
```python
from pytabkit import TabR_S_D_Classifier          # retrieval: each row attends to similar labelled rows
```
Fold-0 screen only on a **200k-row subsample of the fold's training part** (retrieval memory grows with
rows). If fold-0 AUC ≥ 0.9605 and fold time < 15 min, run all 10 folds as `tabr_fe_k10`; otherwise
skip and record the screen in the results. Wrap it all in try/except.

### 5.3 Retrieval features for GBDT (cheap stand-in for TabR, always run)
In-fold k-nearest-neighbour label features. For each validation/test row, use only the fold's
training rows:
- Space: standardized `[Age, log1p(delays), 13 ratings, Class, Type of Travel, Customer Type]`
  **within the same Flight Distance (route)**. Routes with < 30 training rows use the global space.
- Features: label mean of the k = 5 / 20 / 100 nearest neighbours, and the distance to the nearest one.
- Implement with `torch.cdist` on the GPU in batches per route (routes are small, so this is fast).
  Training rows get these features from an inner 5-fold split of the training part (like `add_te`), so
  no row ever sees its own label.
- Member `xgb_knn_k10`: `fit_xgb(**XGB_TUNED)` on `XT` + the kNN features, 10-fold.
Save `results_m6c.json` after each member.

---

## 6. Stage 6D — final stack (CPU, ~25 min) and the gates

Upload the 6B and 6C vectors to our dataset (add to the existing files; same dataset-version procedure).
Copy the 6A notebook and load exactly `member_list_6a.json` + the new members (prefix `m6_`).
1. `base` = the best 6A stack (same members, same C): must reproduce the 6A CV.
2. **Greedy acceptance** (as in Model 5C, nested meta folds): add new members in order of single CV; accept
   if Δ nested CV ≥ +0.00001 **and** up in ≥ 4/5 meta folds. Log every decision.
3. **Group check:** also score `base + all 6B` and `base + all 6C` (forced), to report each lever's value.
4. Final C grid (1, 0.1, 0.02) on the accepted set → `S_final`.
5. Save `sub_6D_final.csv`, `sub_6D_lever_b.csv`, `sub_6D_lever_c.csv` and `results_m6d.json`.

### Submissions (Model 6 total ≤ 4)
| # | what | submit if |
|---|---|---|
| 1 | 6A best library stack | nested CV ≥ 0.962050 |
| 2 | `S_final` | nested CV ≥ submission #1's CV + 0.00003 **and** up in ≥ 4/5 meta folds |
| 3 | the better of `lever_b` / `lever_c` if it differs from `S_final` | CV within 0.00002 of `S_final` (a second look at the noise) |
| 4 | reserve | |

Message format: `Final Model 6A | ...`, `Final Model 6 | final stack <n> | CV <x>`, `Final Model 6b | ...`.
Run the tracker after each submission.

### Final-submission choice (for the competition end; write it in the PDF)
Mark as final: (1) the highest **nested-CV, leak-free** stack (expected `S_final`), and (2) the 6A library
stack or Model 4 as a safety net. Choose by CV, never by public rank.

---

## 7. PDF (`Final_Model_6_Report.pdf`, after the first scored submission; update it after the last)
Copy `model_5/make_report.py` (helpers, style). Sections:
1. Executive summary: Model 4 vs every Model 6 submission (CV, LB, LB − CV, rank #31 → after).
2. Why Model 6: the public-library ceiling (kratosyan 0.96205 → 0.96167) and the two measured levers (10-fold, new paradigms); what TabM and TabR are, in plain words.
3. **Credits:** every library with its link (from kratosyan's source table), plus kratosyan for the loader, goodpjw2008, busyaprime, sachith7, the TabPFN authors, teejmahal20, and the TabM/TabR authors (Gorishniy et al.) and pytabkit (Holzmüller).
4. 6A: members per source, nested CV per C, the leave-one-source-out table (bar chart), pruned sources.
5. 6B: 10-fold vs 5-fold single CV for each member (paired bar chart). Runtime.
6. 6C: TabM fold-0 screen, full results, TabR screen, kNN features' value.
7. 6D: the greedy log, lever-B vs lever-C value, final weights per source.
8. Leaderboard charts (two images, full width) and **rank change and why** (mandatory, with the noise argument).
9. What went wrong / lessons. 10. Next steps.

## 8. Done checklist
- [ ] 6A run, submission 1 decided
- [ ] 6B and 6C run (in parallel), results downloaded, vectors uploaded
- [ ] 6D run, submissions per §6 (≤ 4 total), tracker after each
- [ ] PDF with credits and the rank-change explanation
- [ ] CLAUDE.md + README updated; short summary to the user

## 9. If there's time after Model 6 (Model 7 ideas)
- Our own TabPFN-3.5 / TabICL members with 10-fold contexts and Flight Distance categorical (the other +0.0001 lever).
- TabM with auxiliary-task features (predict each rating from the other 20 columns, nested).
- A 10-fold re-run of the best public recipes whose 5-fold versions get the largest stack weights.
