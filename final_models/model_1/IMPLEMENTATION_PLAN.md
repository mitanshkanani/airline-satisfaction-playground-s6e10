# Final Model 1 — Implementation Plan

**Goal:** close the gap between our best public score (0.95837, previous Model 1 LightGBM)
and the top of the leaderboard (0.96177 on 2026-10-06). That gap is 0.0034 AUC, about 5×
our fold σ. Tuning cannot close a gap that size; it has to come from information our
previous models never had.

## 1. Diagnosis — why the previous six models plateaued at 0.958

The previous work (see `previous_models/` and `research/BENCHMARKS.md`) proved that five
model families all land on the same ranking (pairwise Pearson ≥ 0.996). When five
different learners agree that closely, the bottleneck is the **input**, not the learner.
Two pieces of information were missing.

### 1a. `Flight Distance` is a route ID, not a number
Measured on our data (2026-10-06):

| fact | value |
|---|---|
| distinct `Flight Distance` values, train + test | 3,521 |
| competition values that also exist in the original dataset | **100%** |
| std of satisfaction rate across routes with ≥100 rows | **0.263** |

The synthetic generator copied each original passenger's exact distance, so a distance value
identifies a route, and each route carries its own satisfaction rate. A tree with 256
histogram bins merges neighbouring routes, so it can't see this. Previous Model 1 treated
distance as a smooth number with "cliffs" and lost this signal.

### 1b. The original dataset is a clean teacher
The competition data was generated from TJ Klein's *Airline Passenger Satisfaction*
dataset (129,880 rows). An XGBoost trained **only on the original rows** scores
**AUC 0.95516 against our competition labels** without ever seeing them. The competition
target behaves like "the original decision function plus label noise", so a model fitted
on clean labels supplies information that 700k noisy rows don't fully recover.

The key is to use it **as knowledge, not as rows**. Appending the original rows to train
was measured to *hurt* (−0.0001 to −0.0004 in two independent public studies). Feeding the
original model's *prediction* in as a feature is what helps.

### On "using data from all months"
A teammate suggested Chris Deotte uses data from all previous months. In his write-ups
(S5E2, S5E3 2nd place, S6E3 1st place) the extra data is the **original real-world dataset**
the episode was synthesised from, not other episodes. Each month's playground is built on a
different source dataset (churn, backpacks, rainfall…), so other months contain no airline
rows. This plan follows what he actually does: original-data priors, original-data models,
and "snap to original" lookups.

## 2. What Model 1 builds

One **XGBoost (GPU)** model with four feature blocks, all computed per fold where a label is
involved.

| block | features | uses target? | why |
|---|---|---|---|
| Raw | 21 columns, 4 categoricals as `category` dtype | — | baseline |
| Route profile | per-`Flight Distance` mean of every other feature + route size | **no** | a dense description of the route that needs no labels |
| Value counts | frequency of each numeric value over train + test | no | how common a value is, a Deotte-playbook staple |
| Target encoding | `FD`, `Age`, `FD×Age`, `FD×Class`, `FD×Type of Travel`, `Age×Class×Type×CustomerType` | yes, **nested 5-fold** | gives the per-route satisfaction rate directly |
| Original knowledge | `og_xgb`: XGBoost trained on the 130k original rows only | no competition labels | the clean teacher |

**Leakage control:** target encoding uses an inner 5-fold inside each outer training fold,
so a training row never sees its own label; validation and test rows are encoded with the
full outer-training fold. The original-data model sees no competition label at all.

**Folds:** `StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds as every
previous model, so the new OOF vector can be compared and blended against the old ones.

## 3. Hyperparameters
`learning_rate=0.02, max_depth=8, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
reg_lambda=1, n_estimators=20000, early_stopping=400 on AUC, device=cuda`.
Not tuned. A public Optuna study measured +0.00007 from 45 trials, so the features
decide and the hyperparameters barely matter. Tuning is postponed to a later model.

## 4. Ablation (logged, for the report)
Run the full 5-fold CV three times so every block's contribution is measured, not assumed:

1. raw 21 columns
2. \+ route profile + value counts + target encoding
3. \+ original-data model prediction  ← the submission

## 5. Success criteria
| | target |
|---|---|
| OOF AUC | ≥ 0.9605 (previous best 0.958954) |
| Gain vs previous best | > 0.0015 (our decision threshold) |
| LB − CV gap | within the historical −0.0004 to −0.0006 |

## 6. Outputs
`oof_xgb_m1.npy`, `test_xgb_m1.npy`, `submission.csv`, `results_m1.json` (per-fold
scores, iterations, importances, timings, ablation), the executed notebook, and
`Final_Model_1_Report.pdf`.

## 7. Roadmap after Model 1 (not built yet)
- **Model 2:** RealMLP (pytabkit) with categorical twins for every numeric column. Public
  evidence says it's the strongest single model here (0.9612) and *differently* wrong.
- **Model 3:** LightGBM + CatBoost on the same features, for stack diversity.
- **Model 4:** logistic-regression stack on logits, scored out-of-fold, then hill climbing.
- Later: pseudo-labelling on confident test rows, more original-data teachers (KNN snap).
