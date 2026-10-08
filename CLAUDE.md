# Kaggle Playground S6E10 — Predicting Airline Satisfaction

Metric **ROC AUC** (only the ranking counts). Ends 2026-10-31. 10 submissions/day. Kaggle user `mitanshkanani`.
Goal: **top 150** on the public LB, then keep climbing.

## Current state (update this after every scored submission)
| | CV (5-fold OOF) | Public LB | Rank |
|---|---|---|---|
| Final Model 1: XGBoost + route-ID FE + original-data teacher | 0.961107 | 0.96084 | #279/860 |
| Final Model 2: stack M1 + RealMLP-A + RealMLP-B | 0.961428 | 0.96103 | #247/883 |
| **Final Model 7A: whole-board stack 220 members (124 public + 9 TFM Deotte + Prabhav's new libs + ours), LR C=0.003 (best)** | **nested 0.962174 (LR); blend +0.2 XGB-ctx 0.962181** | **LR: 0.96182; blend: 0.96180** | **#3/1030 on 2026-10-07** |
| Final Model 8B: 7A + own TabICL v2 (250k context, our feature view) = 222 members, LR + 0.2 XGB-ctx (no gain) | nested 0.962182 (LR 0.962173); TabICL LOSO -0.0000033 (< noise 0.0000043) | 0.96179 | team still #4/1059 (best = 7A LR) |
| Final Model 4: stack of ours 8 + goodpjw2008's 48 + busyaprime 5 | 0.961990 | 0.96169 | #29/920 |
| Final Model 6: ours + all public libraries (6A) + 10-fold/kNN/TabM members (6D), both submitted | 6A nested 0.962055; 6D 0.962068 | 6A: 0.96168; 6D: 0.96169 | team #67/984 on 2026-10-07 (board moved: #10 cutoff 0.96177, #1 0.96183) |
| Final Model 5: better stacker / pseudo-label / fold-seed members (no gain; best sub clean stack) | 0.962011 (pl: 0.962132) | 0.96168 (pl: 0.96165) | team still #31/934 (best = Model 4) |
| Final Model 3: M2 members + 5 GBDTs, hill-climb stack (no gain) | 0.961462 | 0.96102 | #252 on today's board (team best still M2: #249/889) |

**Lessons from Model 3:** more tree models on the same features add ~+0.00003 CV (below LB noise ±0.0003): do NOT add more GBDT variants or tune. The real top-150 target is **LB ~0.96140** (not 0.96115, that is only rank ~222): ~+0.0004 over M2, needs new information (original-data nearest-neighbour label, pseudo-labels, more RealMLP-B seeds). Rank 10 = 0.96172.

**Lessons from Model 4:** public members (kernel outputs of goodpjw2008 / busyaprime, same fold seed 42) stacked with ours gave +0.0006 LB; our own 8 members add ~0 on top of them. Next gain must be NEW information (auxiliary-task features, TabPFN, more RealMLP). On 2026-10-06 6 of 10 submissions were used. Top-100 cutoff 0.96161, #10 0.96172.

**Lessons from Model 6:** the public-library ceiling is real (nested CV ~0.96205 -> LB ~0.96168). 10-fold members are +0.0001 better alone but add ~0 to a saturated stack; the in-route kNN-label XGB (0.96129) was the only new signal that passed the gate (+0.000013). TabM weak (0.9601, 2.6 h), TabR needs `pip install skorch`. Rank fell #32->#66 on 2026-10-07 with an unchanged 0.96169 because the board moved (#10 cutoff 0.96172->0.96177, +49 teams). Next: only genuinely new information (more kNN-style/original-neighbour features, own TabPFN) or stop spending submissions; choose final 2 by leak-free CV.

**Lessons from Model 5:** (1) a smarter stacker on the 64 members adds ~+0.00001: saturated. (2) Pseudo-labels from a stack fitted on all train labels LEAK into validation: CV +0.00014 but LB -0.00004 (LB-CV -0.00048). Only use fold-nested pseudo-labels. (3) Fold-seed copies of our own members add ~+0.00002. Real gains need new information: own auxiliary-task features, TabPFN with Flight Distance categorical. 8 of 10 submissions used on 2026-10-06.

## Session handoff (2026-10-07) — read this first
- **Status:** best public LB 0.96169 (Models 4 and 6D tie), team rank #67/984. 1 of 10 submissions used on 2026-10-07 (6D). Models 3-6 are done, each with a PDF (`final_models/model_N/Final_Model_N_Report.pdf`) and tracker charts up to date.
- **Conclusion:** stacking route is exhausted (Models 4, 5, 6 all land at LB 0.96168-0.96169; stacking all public libraries caps at nested CV ~0.96205). Do not build more stackers, GBDT copies, 10-fold copies or pseudo-label stacks.
- **Public board ~20% of test, noise ±0.0001; private 80% decides.** Pick the final 2 submissions by leak-free CV (nested stack, e.g. 6A/6D), not by public LB.
- **Model 7 IN PROGRESS (2026-10-07, user approved, Opus implements directly):** plan `final_models/model_7/IMPLEMENTATION_PLAN.md`. Kernels pushed: `s6e10-final-model-7a-wholeboard` (whole-board LR/XGB nested stack incl. Deotte's 9 TFM members + Prabhav's new libraries + ours) and `s6e10-final-model-7b-ogneighbours` (original-row neighbour features -> xgb_ogknn_k10, realmlp_ogknn). DONE: 7A submitted twice (blend LB 0.96180, pure LR LB 0.96182 -> team #3/1030), tracker run, `Final_Model_7_Report.pdf` v1 written (7B section pending; make_report.py auto-includes `stage_b/outputs/results_m7b.json` and `stage_a_v2/outputs/results_m7a.json` when present). 3 of 10 submissions used on 2026-10-07. 7B DONE (outputs in model_7/stage_b/outputs): og-neighbour features weak (best ogg10_y AUC 0.947 < teacher 0.955; rows match only 12-15 of 20 columns with any in-route original row, so no "parent row" copying); xgb_ogknn_k10 0.961288 (~= xgb_tuned_k10), realmlp_ogknn 0.9611 (~= realmlp_fe). 7A2 (7A + 7B, 222 members) nested 0.962178 (no gain), submitted once per rule 5: LB 0.96180. Model 7 COMPLETE: PDF final (`python make_report.py 0.96180`), tracker run, 4 of 10 submissions used on 2026-10-07, team rank #4/1040 at 11:34 UTC (best 0.96182 = 7A pure LR). **Final-2 candidates: 7A pure LR (CV 0.962174, LB 0.96182) and 7A blend (CV 0.962181, LB 0.96180).** Lesson: original-row neighbours are rejected (teacher already carries that signal); only new model families / new public OOF libraries move the stack. Top public recipe = stack all public OOF libs + `cdeotte/s6e10-tfm-oof-and-test-predictions` (LB 0.96176-0.96179).
- **Model 8 IN PROGRESS (2026-10-07, user chose "TabICL + refresh"; told honestly 0.963+ is impossible: no leak, id AUC 0.5001, no train/test duplicates, labels noisy):** plan `final_models/model_8/IMPLEMENTATION_PLAN.md`. 8A kernel `s6e10-final-model-8a-tabicl` v2 pushed (TabICL v2, full 560k context + kv_cache like goodpjw2008's train_tabicl.py, our full feature view, fold-0 screen then 5-fold `icl_fe` (+ `icl_fe_s1` if time)); v1 (50k bags) should be cancelled by the user. 8B (`model_8/stage_b`, kernel id `s6e10-final-model-8b-stack`, already built incl. kernel-metadata with 8A attached; 7B excluded) -> push when 8A is COMPLETE: `cd model_8/stage_b/kaggle_push && kaggle kernels push -p .`; outputs to `model_8/stage_b/outputs`; submit best (rule 5); tracker; PDF (copy model_7/make_report.py pattern). No new public OOF libraries existed at 12:00 UTC (nina2025/slimypunk03/arunklenin datasets are submissions only). 8A DONE (outputs in model_8/stage_a/outputs): full 560k context OOM on T4 (error_icl_screen_ctxfull.txt), 250k context used: icl_fe OOF 0.959951, icl_fe_s1 0.959960 (~42 min each, 101 min total). Model 8 COMPLETE: 8B nested 0.962182 (blend) / 0.962173 (LR), TabICL LOSO -0.0000033 (inside run noise 0.0000043), submitted blend: LB 0.96179; tracker run (#4/1059 at 13:55 UTC); `Final_Model_8_Report.pdf` written (`python make_report.py 0.96179`). 5 of 10 submissions used on 2026-10-07. Lesson: TabICL on OUR feature view is strong alone (+0.0019 over public TabICL) but 0.993-correlated with the stack (residual AUC 0.534): engineered features make any model a copy; a TFM only helps the stack on raw columns / a different view. **Final-2 candidates: 8B blend (CV 0.962182, LB 0.96179) and 7A pure LR (CV 0.962174, LB 0.96182).** Stack ceiling reached (7A/7A2/8B all 0.96217-0.96218); only new public OOF libraries can still move it.
- **Older idea list (Model 7 seeds):** genuinely new information: nearest neighbours from the ORIGINAL dataset rows, nested auxiliary-task features, own TabPFN (Flight Distance as categorical), more kNN-style in-route features. Plan by Opus -> Sonnet implements -> Kaggle only -> submit -> PDF.
- **Kaggle kernels** `mitanshkanani/s6e10-final-model-{3-gbdt-stack,4-megastack,5a-stacker,5b-members,5c-finalstack,6a-library,6b-tenfold,6c-tabm,6d-finalstack}`. Dataset `s6e10-final-model-outputs` has ~46 files; list with `--page-size 100`.
- **Gotchas:** Windows heredocs break triple quotes/backslash-n (use Write tool); no CLI to cancel a Kaggle session (user cancels in the UI); TabM ignores epoch cap (2.6 h); TabR needs `pip install skorch`; never claim "N submissions used" without checking `kaggle competitions submissions` (date rolls over UTC).
- **User style:** short answers, no polling, says "I guess it ran" when a kernel finishes; wants PDFs that explain what went wrong.

## Layout
- `final_models/model_N/`: IMPLEMENTATION_PLAN.md, build_notebook.py → notebook, kaggle_push/, outputs/, make_report.py, Final_Model_N_Report.pdf
- `final_models/leaderboard_tracker.py`: run after each submission (snapshot + charts in `final_models/leaderboard/`)
- `previous_models/`: first-pass Models 1–6 (plateaued at LB 0.958; reference only)
- `data/` (train/test), `data/original/` (TJ Klein original dataset, also on Kaggle as `teejmahal20/airline-passenger-satisfaction`)
- Private Kaggle dataset `mitanshkanani/s6e10-final-model-outputs` holds the OOF/test `.npy` vectors of all members + `fold_ids_m1.npy`

## What works (measured)
- `Flight Distance` is a **route ID** (3,521 values, all copied from the original data): route profile + value counts + nested target encoding = +0.0016.
- **Original data as a teacher**: a model trained only on the original rows, its prediction used as a feature = +0.0006. Appending original rows to train HURTS.
- Hyperparameter tuning ≈ 0. Stacking different model families (trees + RealMLP, LR on logits) helps; copies of the same family barely help.
- CV is reliable: LB − CV is always −0.0003 to −0.0004, and CV order = LB order. Decide by CV.

## Rules for every agent (mandatory)
1. **Never train locally.** All training runs on Kaggle: `kaggle kernels push` (GPU, private), then `kaggle kernels output`. The user's PC ran out of memory before. Local work is light only: edits, numpy checks, PDFs, plots. Don't pip-install heavy packages locally.
2. **Save tokens:** don't poll Kaggle in short loops. Check status at most every 5 min, or stop and ask the user to say when the run has finished. Use `tail`/`grep` on logs, never dump whole files.
3. Max **2 GPU sessions** at once on Kaggle; check status before pushing. Never set `machine_shape` in kernel-metadata.json (it broke a run).
4. Kaggle kernel logs often come back **empty**. Wrap every model fit in try/except that writes `/kaggle/working/error_<name>.txt`.
5. **Always submit and always write the PDF, whatever the score** (user decision 2026-10-06, so we can learn what went wrong). Submit the best stack even if CV is not above the previous best (1 submission is enough), wait for COMPLETE with a public score, then write the PDF. If the score is worse, the PDF must say so plainly and explain why. No PDF only if the run or submission itself fails.
6. Folds: always `StratifiedKFold(5, shuffle=True, random_state=42)`; assert equality with `fold_ids_m1.npy`.
7. RealMLP (pytabkit) rejects NaN in numeric columns: fill numeric NaN with 0 before it.
8. Windows: for `kaggle datasets create/version`, `cd` into the folder and use `-p .` (long paths break). Avoid non-ASCII in console prints.
9. Submit via `kaggle competitions submit playground-series-s6e10 -f <csv> -m "Final Model N | <what> | CV <x>"` (the tracker labels bars from the text before `|`).
10. The user wants detailed PDFs (why this approach, libraries, results, graphs, gain vs previous model) and goes slowly with submissions.
