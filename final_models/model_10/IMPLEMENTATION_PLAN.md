# Final Model 10: TabPFN-3.5 route-local members + whole-board stack

User request (2026-10-08): find an edge in the data (Deotte-style histograms), then build a model and use today's submissions.
The rule hunt found no hard rules (FINDINGS.md). The strongest unique sources in our stack are TabPFN with the route
declared categorical and Deotte's TFMs, so Model 10 strengthens that family.

## 10A / 10B: `s6e10-final-model-10{a,b}-tabpfnlocal` (same notebook, 2 sessions, 2 x T4 each)
- abdullahsafwan333's input recipe: 21 raw columns plus `Flight Distance // 10`. Flight Distance and fd//10 are declared
  categorical. TabPFN-3.5 (tabpfn 9.1.0, int8 KV cache), 1 estimator per seed.
- **Route-local context (new):** routes are sorted by distance and cut into 3 chunks of ~233k train rows. A query sees every
  training row of its chunk, plus a random global sample, for a 250k context (a T4 can't hold 560k).
- OOF: 5 folds (seed 42, asserted). Test: all train rows as context (full-data advantage), same chunk rule.
- 10A runs seeds 100-107 and 10B seeds 200-207, one worker per GPU, until a 6 h budget is used. Each seed is saved when complete.
- 10A first screens fold 0 (40k rows): route-local vs a random context of the same size, paired bootstrap. Local is used unless
  it is worse by more than 2 SE.

## 10C: `s6e10-final-model-10c-stack` (push when 10A and 10B are COMPLETE)
- 8B sources (7A + 8A TabICL; dp_catctr is gone upstream) plus `m10_pfnloc_all` (logit mean of every seed) and each kernel's
  average.
- Nested LR (C grid), LOSO (the `m10 tabpfn local` line is the key number), XGB meta and XGB-ctx, blends chosen by nested CV.
- Saves the cleaned member matrix (float16), so later stacks no longer depend on public kernels keeping their outputs.

## Gate / submission
- New members count only if LOSO for `m10 tabpfn local` < -0.0000043 (the 8B run noise).
- Submit `submission_best.csv` once as "Final Model 10 | ...". Also submit `submission_lr.csv` if it is a different stack.
- Then run the tracker and write the PDF.
- Don't chase the public LB with many variants: best-of-N luck is +0.00014 at N=16 (FINDINGS.md section 3).
