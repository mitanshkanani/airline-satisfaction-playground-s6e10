# Kaggle Playground S6E10 — Predicting Airline Satisfaction

Metric **ROC AUC** (only ranking counts). **Ends 2026-10-31.** 10 submissions/day (UTC). Kaggle user `mitanshkanani` (solo, main account only, global `~/.kaggle` key).
Goal: top 3-5 on the board **and hold it on the private board** (user dropped 245 places on private last month; avoid that).
Full model-by-model history: `final_models/HISTORY.md`. Every model has a PDF in `final_models/model_N/`.

## Where we stand (as of 2026-10-26: public #292/3043, best 0.96196; board flooded with public-recipe files 0.9620-0.9621)
## Earlier (2026-10-18)
- **Best public LB 0.96196 = Model 17 (rank #11-12 / 2237).** Board 10-18: #1 0.96309, #3 0.96238 (Prior Labs), #5 0.96200, #10 0.96197.
- ~95 teams sit at 0.96190-0.96194 by submitting public files unchanged (nina2025 `0.96193.csv`, samanyu1808 rank-continuation 0.96194). No secret.
- Our own stack: honest nested CV **0.962231** (Model 12), OOF of M11 stack 0.962333 (optimistic). Public LB of pure stack 0.96185-0.96187.

## Final 2 submissions (tick on Kaggle Submissions tab before 2026-10-31; no CLI for this)
**User decision 2026-10-26: "Go for top 3" = both picks are honest own stacks, no public-file hedge.**
1. **Model 12 rank-avg** `submission_4_rankavg_top3.csv` (submitted 2026-10-17 09:13, ref 57304780, LB 0.96185, CV 0.962231).
2. **Model 13B LR nostack C=0.003** `submission_1_lr_nostack_C0.003.csv` (submitted 2026-10-17 12:15, ref 57310655, LB 0.96186, CV 0.962222): M11 members + 10A TabPFN-local, no stack-of-stack columns.
- Why: top 3 is only possible if the public-file crowd (155 teams at exactly 0.96213) and the probing teams (#1-3: 178/150/133 submissions) fall on private; then the best honest CV wins. Past Playgrounds (S3-S6, 40 comps): 34% of private top-3 places came from public rank > 50. Cost accepted: no safety net if public files are right.
- Old hedge (no longer picked): Model 15 S2 40 ours + 60 samanyu (LB 0.96192).
- **Do NOT pick Model 17** (public-board probe). OOF check: same move with the public twin LOSES on 700k rows (T0.5 0.962099 vs twin 0.962222 vs ours 0.962333) -> expect it to drop on private.

## What is exhausted (do not repeat)
- More stackers / GBDT copies / tuning / fold-seed copies / 10-fold copies: +0.00001-0.00003 at most.
- New model families on our features (TabPFN route-local, TabICL, FM/FFM/DeepFM, route-token Transformer, TabM): strong alone, ~0 in the stack (0.99 correlated).
- Fine-tuned TFMs (Deotte): add 0 to a stack that has zero-shot TFMs.
- Pseudo-labels from a full-train stack LEAK (CV up, LB down). Only fold-nested.
- Original-row neighbours / "parent rows": not real parents (match on ratings, not Age/FD); parent label + altered-column flags add nothing.
- Residual corrections per segment, rule pushes, typicality/Platt: all hurt. No id leak, no train/test shift, no twins; only 4 test rows equal an original row.
- **Noise ceiling:** purest cells cap at 96.5% everywhere -> ~3.5% random label flips. The 0.963 teams use something unpublished.
- Public stacks `goodpjw stack245` and `golem stack247` are already members of our M11 stack; CV-checked blends with them add nothing.
- Blends with public files: flat at 0.96190-0.96192; continuation past the public file = public-only gain.
- Model 18 (10-26): GPT-2 generator surrogate (S6E9 2nd-place idea) = weaker copy of the og teacher, +0 in stack; AUC-direct stack weights overfit (-0.00001 and worse); the public 0.96213 recipe (0.9 rank + 0.1 TabPFN prob) loses -0.000011 on OOF -> public-only.
- Model 19 (10-26): fold-nested pseudo-labels (soft) +0.00004 single model, +0 in stack; hard PL hurts.
- Code-tab scan (10-26): top public notebook score is 0.96213 (8 notebooks); all are blends of the same public CSVs (nina h-blend, kirilltym, Secrets-stacking = 0.85 nina + 0.1 TabPFN; its own honest stack is only 0.96213 CV). najiama blend OOFs 01-07 add -0.000014..+0.000001 to our stack. No new OOF libraries.
- Model 20B (10-26): noise-cleaned LR stack (drop / down-weight / soft-label confidently-wrong rows inside each meta fold) LOSES on all 3 seeds (soft 0.2 -0.000004 .. drop 0.9 -0.0009). LB 0.96184.

## What works (measured)
- `Flight Distance` is a route ID (3,521 values): route profile + value counts + nested target encoding = +0.0016.
- Original data as a teacher (model on original rows -> feature) = +0.0006. Appending original rows HURTS.
- Stacking different families (LR on logits) helps; choose by multi-seed nested CV. LB − CV ≈ −0.0003 to −0.0004.

## Next steps (only these are worth doing)
1. Daily scan for NEW public OOF libraries / notebooks / discussions (`kaggle datasets list -s "s6e10 oof" --sort-by updated`, `kaggle kernels list --competition playground-series-s6e10 --sort-by dateRun`). Anything new: re-stack on CPU (Model 13B code: `final_models/model_13/build_stack.py`), judge by 3-seed nested CV, submit, PDF.
2. Spend GPU only if a CPU check shows > +0.00005 CV. User has ~25% weekly GPU left; **ask the user and state GPU hours before any GPU push**.
3. Public-board probes (Model 17 style) only with spare submissions, never as final picks.

## Key files / kernels
- Members matrix (272 cols, float16 logits): output of kernel `mitanshkanani/s6e10-final-model-11-megastack` (`members_oof_m11.npy`, `members_test_m11.npy`, `members_names_m11.json`, `members_m11.csv`).
- `final_models/model_11/outputs/oof_stack11_lr.npy` holds **logits**, not probabilities.
- Model 14/15/17 blend notebooks: `final_models/model_1{4,5,7}/build_notebook.py` (CPU, inputs = our M11/M12/M13B submissions + nina2025/ps-s6e10-7 + samanyu + denpugovkin kernels).
- Public OOF: `goodpjw2008/s6e10-goodpjw2008-extra-members-oof` (`oof_stack245.npy`), `dariushafshar/s6e10-golem-oof-library` (`stack247_oof.npy`), `cdeotte/s6e10-124-public-oof-and-test-predictions`, `cdeotte/s6e10-tfm-oof-and-test-predictions`.
- Tracker: `python final_models/leaderboard_tracker.py` after every submission.
- GitHub: `origin` = github.com/mitanshkanani/airline-satisfaction-playground-s6e10 (`main`).

## Rules for every agent (mandatory)
1. **Never train locally.** Training runs on Kaggle (`kaggle kernels push`, private, then `kaggle kernels output`). Local = light pandas/numpy checks, edits, PDFs, plots only.
2. Don't poll Kaggle in short loops (background wait loops ≥ 30-45 s are fine); grep/tail logs, never dump them.
3. Max 2 GPU sessions at once. Never set `machine_shape` in kernel-metadata.json.
4. Wrap every model fit in try/except writing `/kaggle/working/error_<name>.txt` (logs often come back empty).
5. **Always submit and always write the PDF**, whatever the score; if worse, say so plainly and explain why.
6. Folds: `StratifiedKFold(5, shuffle=True, random_state=42)`, assert equal to `fold_ids_m1.npy`.
7. RealMLP (pytabkit) rejects NaN: fill numeric NaN with 0.
8. Windows: `kaggle datasets create/version` from inside the folder with `-p .`; avoid non-ASCII prints; **heredocs break `\n` and triple quotes -> use the Write tool for Python files.**
9. Submit: `kaggle competitions submit playground-series-s6e10 -f <csv> -m "Final Model N | <what> | CV <x>"`. Check remaining submissions with `kaggle competitions submissions` (date rolls over at UTC).
10. Name models "Final Model N / NA / NB" (never "best submission"). Next model number: **21**.
11. Never use other people's Kaggle accounts or keys (rules: one account per person, no private sharing outside the team).

## User style
Short status only ("submitted", "uploaded", score + rank). Wants detailed PDFs explaining why/what went wrong. Approve before GPU. Mixes Hindi/English; wants effort and new ideas, but private-board safety matters more than public rank.
