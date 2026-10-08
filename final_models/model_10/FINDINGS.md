# Model 10: Deotte-style rule hunt, and where #1's lead comes from (2026-10-08)

Board at 07:30 UTC: #1 Christoffer Thimsen 0.96200 (16 entries), then a cluster: #2 0.96185 ... #10 0.96182 (us, #8).
Scripts and logs are in `analysis/`. All checks are light pandas/numpy on the 8B stack OOF (nested CV 0.962182).

## 1. Hard rules (histograms of every column and every pair): none exist (`01_rule_hunt.py`, `03_pure_cells.py`)
- Single-column histograms: the purest values are long-haul routes (e.g. Flight Distance 3180: 185 rows, all satisfied).
  The stack already gives them 0.98-0.99.
- Fold-nested hard-rule test, Deotte style: in the 4 training folds, find cells that are 100% one class; in the held-out fold,
  push those rows to the extreme. We tested 26 single columns plus all 325 pairs (raw values, plus binned age, delays, distance
  and rating sum).
  - At 100+ rows: **no cell anywhere is 100% one class**.
  - At 30+ rows: the best gain is +0.000002 (157 rows), and 96% of groupings gain nothing. That is noise.
- Calibration at the extremes: the stack's top 0.1% (p 0.996) is 99.7% satisfied and its bottom 0.1% (p 0.010) is 0.9%
  satisfied. Label noise reaches every region. The S6 "salary above X means 100%" kind of rule does not exist in this data.

## 2. Other leak / artifact checks: all negative
- id order: label and residual autocorrelation along id are ~0 (lag 1: -0.0009 / +0.0006), and neighbours share
  features at chance rates.
- Train vs test: identical marginals for every column (chi-square p 0.04-0.99, route counts p 0.16).
- Artifacts: no fractional values. The delays are capped at about 490 minutes in the synthetic data (the original goes to
  1592). Only 4 train rows have a route the original never has.
- Twins (`02_twins.py`): rows equal on all columns but one (91k pairs when the route is dropped, 8.7k when age is dropped) do not
  share labels beyond what the stack predicts (residual correlations -0.007 to +0.02, within noise).
- Parent rows: the 292 train rows with a missing arrival delay match the original's 393 missing-delay rows no better than random
  original rows do (best match 13-15 of 20 columns in both cases). The generator does not copy-and-perturb original rows.
- Averaging our 4 nested stacks (7A, 7A2, 8B, 9): 0.962179, the same as 8B. The meta level is saturated.

## 3. #1's lead fits within public-LB luck (`04_public_luck.py`)
Our own stacks from different families stand in for other teams (rank correlation ~0.996, typical between teams). On a
public-sized 60k subset, the public-vs-true difference has **sd 0.00008 per submission**. A team that keeps the best of
N varied entries gets this expected public lift from luck alone:

| entries | expected lift | 95th percentile |
|---|---|---|
| 1 | 0 | +0.00013 |
| 5 | +0.00009 | +0.00018 |
| **16 (Christoffer's count)** | **+0.00014** | +0.00021 |
| 40 | +0.00017 | +0.00023 |

#1 leads the cluster by +0.00015. This proves nothing about their private score, but it means the public gap does not
show they have a better model. Private (80% of test, about 240k rows) has half the noise and follows CV.

## 4. What still carries the stack (8B leave-one-source-out)
| source | members | CV lost when removed |
|---|---|---|
| abdullahsafwan333 (TabPFN-3.5, route categorical, 15 folds x 3 seeds) | 5 | **-0.000036** |
| Deotte's 9 full-context TFMs + 2 baselines | 11 | **-0.000032** |
| all 123 public members (cdeotte124) | 123 | -0.000025 |
| ours | 18 | -0.000006 |

The two foundation-model sources are worth more than the whole 123-member public pool. abdullah measured two levers:
declaring the route categorical (+0.0004 to +0.0008 single model) and more seeds (1 -> 3 seeds: +0.00034).
**So Model 10 = more TabPFN-3.5 route-categorical seeds, with a new route-local context** (see IMPLEMENTATION_PLAN.md).
