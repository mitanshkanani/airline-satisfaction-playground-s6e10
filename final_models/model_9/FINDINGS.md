# Model 9: hunting for an edge over the top 3 (2026-10-08)

Situation: public #1 = 0.96185 (isthereanycode), ours = 0.96182 (7A pure LR). Gap 0.00003.
All checks are light pandas/numpy on the leak-free 8B stack OOF (nested CV 0.962182). Scripts are in `analysis/`.

## 1. Is the stack wrong anywhere we can fix? No (`01_stack_residuals.py`)
I tested 16 groupings with a fold-nested per-group logit correction: route, route×class, age, age×segment,
delays, the full 13-rating pattern, rating sum, score bin, score bin×route, and others.
**Every one lowered OOF AUC** (−0.00001 to −0.0024). Per-segment calibration error is under 0.0004 in all
large cells. The stack has no systematic error left by segment.

## 2. Label noise is the ceiling (`02_…`, `03_noise_floor.py`)
- No duplicate feature rows inside train, and no exact train/test matches.
- The stack is perfectly calibrated. 303k rows sit at p≈0.04 (4.0% are actually satisfied), and 243k rows
  sit at p≈0.95 (5% actually unsatisfied). These ~25k "confident errors" set the AUC limit.
- Inside those blocks the stack still ranks at 0.62-0.63 AUC. **No raw feature beats 0.53.** The errors
  behave like random label flips from the synthetic generator, so nothing can be learned from them.
- The original's `Inflight service` column was dropped from the competition data. It correlates 0.63 with
  Baggage handling and 0.55 with On-board service, so its information is already mostly in the kept
  columns, and the original-data teacher already transfers the original-data signal (7B confirmed this).

## 3. Web / board (2026-10-08 ~06:00 UTC)
- The only new public OOF since 7A is `najiama/s6e10-oof` (4 *blends*, their CV 0.96192 < ours). These are
  blends of members we already have, so they carry no new information.
- Kratosyan (stack of 119 public members): "GBDT and NN members on these features look saturated." 10-fold
  and TFM members gave about +0.0001 each, and both are already in our stack.
- Deotte's 9 full-context TFMs (TabPFN-3.5 0.96115 is the best) are already in 7A/8B.

## 4. The public gap is noise (`04_public_lb_noise.py`)
I simulated a 60k-row public split. Even for 7A vs 8B (OOF correlation 0.99995), the public difference has
sd 0.000020, and the better-CV model shows *behind* 38% of the time (it did: 8B CV > 7A CV, but LB 0.96179 < 0.96182).
Between different teams' stacks the sd is larger. **A 0.00003 public gap is about 1 sd, so ranks 1-6 are a coin flip
on public.** The private 80% decides, and private follows CV.

## 5. Does label noise depend on how typical a row is? No (`05_typicality_platt.py`)
I used 13 typicality measures: support of the rating pattern / pattern+segment / route+segment / age+route in the original data and in
train+test, the over-production ratio, and rating dispersion. A fold-nested per-group Platt fit (slope + shift, so it can make atypical
rows less confident) **hurt in all 26 variants** (−0.000009 to −0.00003). The confident-error rate is flat at 4.0-4.7% across all
typicality bins. Label flips are uniform: there is nothing to learn about which rows are noisy.

## Conclusion
No data edge exists that we haven't used. Our nested CV of 0.96218 is at the label-noise ceiling. The two things
that can still move the private rank:
1. **Pick the final 2 by nested CV** (8B blend 0.962182 + 7A LR 0.962174, already chosen). Do not chase public.
2. **Re-run the whole-board stack whenever a genuinely new public OOF library appears** (a new model family or a new
   view, not blends). The 8B kernel already does this; add the dataset to `dataset_sources` and push.

No Kaggle run or submission was spent on Model 9.
