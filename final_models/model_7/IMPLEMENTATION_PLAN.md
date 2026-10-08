# Final Model 7: Whole-board stack with foundation models + original-row neighbours

Written by Opus on 2026-10-07. Our position: LB 0.96169, team rank #67/984. Board: #1 0.96184, #10 about 0.96180, #20 0.96178.

## 1. What the people ahead of us did (scan on 2026-10-07)

| notebook | what is new | result |
|---|---|---|
| Chris Deotte, *Stacking TFMs with Public OOF* | Dataset `cdeotte/s6e10-tfm-oof-and-test-predictions`: **9 tabular foundation models** (TabPFN-3.5, TabICL-2, Mitra-2, LimiX-2, TabFM, KumoRFM small and large, Exaone, Causilo) plus a tuned XGBoost and a tuned RealMLP, all on folds seed 42. Stacked with the 124-member public set (`cdeotte/s6e10-124-public-oof-and-test-predictions`) by cuML LR, C=1. | LB **0.96176** |
| Matterhorn3838, *0.96177* | Deotte's notebook unchanged. | LB 0.96177 |
| Prabhav Semwal (#12), *Secrets to Satisfaction* | 199 members = 124 set + new libraries (abdullahsafwan333 15-fold TabPFN, kratosyan 10-fold, sadamtorres 38 members, amanatar, kagankoral, denpugovkin, yekenot, hermengardo, stack-level OOFs) + Deotte's TFMs. LR with **C=0.003** (+0.00003 over C=1), then 0.8 LR + 0.2 LightGBM stacker. | nested CV **0.96218**, LB 0.96179 |
| Aman Atar, *Whole-Board Stack* | 124 + TFM + 6 "forge" members (seed 33), C grid. | about 0.96177 |
| Orange blend | 0.9 x Deotte + 0.1 x own model. | 0.96174 |

**What this means for us.** The entire top 20 uses the same recipe: stack every public OOF library. The jump from 0.96169 to 0.96177+ comes from **two things we never used**: (a) Deotte's 9 foundation-model members, and (b) the newer libraries in Prabhav's list, together with a strongly regularised LR and a GBDT meta-learner. Our 6D nested CV is 0.962068, against Prabhav's 0.96218. Nested CV maps to LB as about CV - 0.0004, so a nested CV of about 0.96222 should give LB about 0.96180, which is top 10.

## 2. Plan: two Kaggle notebooks, run in parallel (2 GPU sessions)

### 7A: Whole-board stack (`stage_a/`, GPU for cuML, no training of base models)
1. **Load every OOF/test pair that exists.** Each loader is wrapped in `safe()`: a failing source is skipped and logged.
   - Deotte 124 set (`.npy`), Deotte TFM (11), amanatar forge (6, seed 33).
   - Prabhav's new libraries (exact loaders copied from his notebook): abdullahsafwan333, kratosyan 10-fold, hermengardo, denpugovkin, yekenot, sadamtorres (38 members + 2 original teachers), amanatar v5, kagankoral, and the stack-level OOFs (busyaprime stack53, najiama 02/03).
   - Live versions of the goodpjw2008 and sachith7 libraries, which may have gained members since the 124 snapshot.
   - **Ours:** every `oof_*.npy` in `mitanshkanani/s6e10-final-model-outputs` except pseudo-label members (`*_pl`, which leak, per the Model 5 lesson) and stack OOFs.
   - The 7B member, if its kernel output is attached (v2 run).
2. **Sanity checks, which drop a member:**
   - OOF AUC below 0.90, which signals a misaligned or broken member. Weak but diverse foundation models stay in.
   - Test logits correlated below 0.90 with the median member's test logit, which signals a wrong test row order.
   - Non-finite values.
3. **Deduplicate:** for any pair with OOF logit correlation above 0.99999, drop the lower-AUC member.
4. **Stackers.** All are scored by **nested CV** on meta folds `StratifiedKFold(5, shuffle=True, random_state=7)`, the same as 6A, 6D and Prabhav, so the numbers are comparable.
   - LR on clipped logits with C in {0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1}. Use cuML `qn` when available, otherwise sklearn.
   - XGBoost meta-learner (GPU, depth 4, strongly regularised, early stopping on a 10% split of the meta-train part only). Two variants: (i) logits only; (ii) logits plus 7 raw context columns (Type of Travel, Class, Customer Type, Online boarding, wifi, Age, route count). Members are more or less reliable in different segments, and a tree stacker can learn that.
   - Blends of LR and XGB margins with w in {0, 0.1, ..., 0.6}.
5. **Outputs:**
   - `submission_best.csv`: the best variant by nested CV.
   - `submission_lr.csv`: the best pure LR, the safe second choice.
   - `results_m7a.json`, holding every CV, the member table with source, single AUC and coefficient, and the drop and dedupe logs.
   - `oof_stack7*.npy` and `test_stack7*.npy`.
6. **Gate:** submit `submission_best.csv` (rule 5: always submit). If the best variant is a blend, also submit `submission_lr.csv` as the second shot, since public-LB noise (±0.0001) is larger than the gap between them.

### 7B: New information: original-row neighbours (`stage_b/`, GPU)
The synthetic rows were generated from the 129,880 original rows, and Flight Distance was copied from them (the route ID). Inside a route, the original row that a synthetic row was generated from should be the one sharing the most column values with it, and **its clean label** is information no public member uses directly. The `og_*` teachers are smooth models and only memorise original rows loosely.

These features use original labels only, never competition labels, so **no nesting is needed**. They are computed once for all train and test rows:
- `ogr_n` and `ogr_y`: the number of original rows on the route, and their smoothed label mean.
- `ogk1_y`, `ogk1_d`, `ogk5_y`, `ogk20_y`: the labels of the in-route nearest original rows in the standardised space used for the 6C kNN, and the distance to the nearest one.
- `ogm_max`, `ogm_y`, `ogm_cnt`: the maximum number of exactly equal columns (out of 20) with any in-route original row, the mean label of the rows that reach that maximum, and how many rows reach it.
- `ogg10_y` and `ogg_d1`: the label mean of the 10 nearest original rows globally, and the distance to the nearest.

Members:
- `xgb_ogknn_k10`: tuned XGB on the Model 6 tree frame plus these features, 10 folds seed 42.
- `realmlp_ogknn`: RealMLP-B on the NN frame plus these features, 5 folds seed 42.

Diagnostics in the notebook:
- The single-feature AUC of every new feature, next to the og teacher's AUC.
- The fold-0 gain of XGB with versus without the features.

**Gate:** push 7A **v2** with 7B's kernel output attached. If the nested CV rises by at least +0.00002 over 7A v1, submit it; otherwise report it and keep 7A.

## 3. Rules followed
- Kaggle only. Folds are asserted against `fold_ids_m1.npy`.
- Every fit runs in try/except and writes `error_<name>.txt`.
- No `machine_shape`.
- No polling: push, then the user says when a run is done.
- Submit message format: `Final Model 7X | <what> | CV <x>`.
- After the score arrives: run `leaderboard_tracker.py`, update CLAUDE.md, and write `Final_Model_7_Report.pdf`, including what the 7B features did and why.

## 4. Risks
- **Public sources change version.** Every loader is in `safe()`, and the dedupe protects against double counting.
- **A misaligned member.** The AUC and test-correlation checks drop it.
- **The public LB is noisy (±0.0001)**, so a top 10 place is likely but not guaranteed. The final 2 selections stay CV-based, because the private 80% decides.
