# Final Model 8: Our own foundation-model member (TabICL) + refreshed whole-board stack

Written by Opus on 2026-10-07. Our position: Model 7A pure LR, LB 0.96182, rank #3-4 of 1040. #1 is at 0.96184.

## 0. Honest target
- **No leak exists.**
  - The `id` column scores AUC 0.5001.
  - There are no duplicate train rows and no test rows equal to a train row.
  - Only 17 train rows are exact copies of original rows, and those agree with the original label only 82% of the time.
- **The labels are noisy and the field sits at the ceiling.** The top 20 span 0.00006.
- **Realistic gain:** +0.00001 to +0.00004 nested CV, which means public LB of about 0.96182 to 0.96187. Values of 0.963 or more are impossible.

## 1. Why TabICL
- In 7A's leave-one-source-out test, the **foundation models were the most valuable source**: removing Deotte's 11 costs 0.00004.
- abdullahsafwan333's 15-fold TabPFN was second.
- Their value comes from *difference*: they are pretrained in-context learners, not fitted trees or MLPs.
- TabICL is open source (`pip install tabicl`, weights from Hugging Face), so we can run it on Kaggle ourselves.
- The public TabICL members (goodpjw2008, and Deotte's TabICL-2) use the raw or route columns. **Ours gets our full Model 1-6 feature view**:
  - route profile and value counts;
  - in-fold target encodings;
  - original-data teacher logits.
  
  That makes it a new member, not a copy.

## 2. Stage 8A: TabICL member (GPU, `stage_a/`)
- **Folds:** 5, seed 42, asserted against `fold_ids_m1.npy`.
- **Features:** Model 6 `base_frame(route=True, teachers=True)`, plus the in-fold TE from `run_cv`. Categoricals become codes, teachers become logits, and NaN is filled with 0.
- **Context: TabICL v2 with the whole fold-training part (560k rows)**, `kv_cache=True`, `n_estimators=1`, and queries in batches of 65,536.
  - This is how goodpjw2008 ran TabICL v2 on a T4 (from his `train_tabicl.py` in `goodpjw2008/s6e10-tabpfn-member`).
  - If it fails or is too slow, the context falls back to 250k rows, then 100k.
  - The first version, v1, used 50k-row bags and an unsafe constructor; it was replaced before it finished.
- **Fold-0 screen first**, which records AUC and seconds. The full 5-fold run goes ahead only if the estimate is 240 minutes or less. A second seed runs if time allows, and the stack decides whether to keep it.
- **Safety:** errors go to `error_<name>.txt`. The constructor is given only the arguments that the installed tabicl version accepts, and the signature is written to a file.
- **Output:** `oof_icl_fe*.npy`, `test_icl_fe*.npy`, `results_m8a.json`.

## 3. Stage 8B: refreshed whole-board stack (GPU, `stage_b/`)
- The 7A notebook, with the 8A output attached (loader for `results_m8a.json`).
- Plus any **new public OOF libraries** published since 7A, which is the lever that moved us +0.00011.
- **Submit the best variant (rule 5).** Expectation: +0.00001 to +0.00004 nested CV over 7A's 0.962181.

## 4. After scoring
Run `leaderboard_tracker.py`, update CLAUDE.md, and write `Final_Model_8_Report.pdf`. It must state plainly whether TabICL helped, and why.
