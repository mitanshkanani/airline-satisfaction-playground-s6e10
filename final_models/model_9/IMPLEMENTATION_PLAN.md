# Final Model 9: FM members on an all-categorical view + 8B whole-board stack

User request (2026-10-08): look again for an edge; if none is found, build a model and submit it anyway.

## Why this model
The edge search (`FINDINGS.md`, analyses 01-05) found no data edge. The stack is calibrated in every segment, and label noise is
uniform random flips (the confident-error rate is flat across typicality bins). The only thing that has ever moved the saturated
stack is a **new view / new model family** (TFMs on raw columns, the 10-fold kNN member). No public library models the data as
**all-categorical with learned pairwise interactions**, so Model 9 adds Factorization Machines.

## Kernel `mitanshkanani/s6e10-final-model-9-fmstack` (one GPU kernel)
0. View: 13 ratings, Age, route (`Flight Distance`, pooled when count < 5), binned dep/arr delay and their difference, and 4 categoricals
   = 22 fields, all categorical. Members: `fm_k16`, `ffm_k6` (field-aware), `deepfm_k16`, each with 5 folds (seed 42) x 2 seeds, and early
   stopping on 10% of the training part.
1-5. Same as 8B: all 7A sources + 8A TabICL + the FM members + najiama blends 01/04 (new version). Nested LR (C grid), LOSO per source
   (the `m9 fm` line is the key diagnostic), XGB meta, blends; choice by nested CV.

## Gate / submission
Submit `submission_best.csv` once (rule 5) as "Final Model 9 | ...". The new members count only if LOSO for `m9 fm` < -0.0000043
(the run noise measured in 8B). Then run the tracker and write the PDF (`make_report.py`, Model 8 pattern).
