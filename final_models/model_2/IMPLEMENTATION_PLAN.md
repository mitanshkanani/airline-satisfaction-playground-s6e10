# Final Model 2 — Implementation Plan

**Starting point:** Final Model 1 (XGBoost + route-ID + original-data teacher): CV 0.961107,
public LB 0.96084, rank #279 / 860. Top-10 cutoff 0.96172, so we're 0.00088 short.

## 1. Why a neural network now
The leaderboard top is packed within 0.00005 AUC. Feature tricks are now public, so
everyone near the top has them. What separates the top is **combining models that make
different mistakes**. Our first-pass lesson still applies: four tree models on the same
features gave one ranking (Pearson ≥ 0.996). A second tree model would not help the
later stack much. A neural network with a different inductive bias would.

**RealMLP** (Holzmüller et al., 2024, `pytabkit`) is the strongest tabular MLP
we know of:
- **PLR embeddings** for numeric columns: each number is passed through learned periodic
  functions, so the network can draw sharp, tree-like boundaries.
- **Categorical "twins"**: every numeric column is *also* fed in as a category, so
  the network learns one embedding per distinct value, i.e. one vector per route, per age, etc.
  That is the route-ID idea expressed natively in a neural network.
- **8-member internal ensemble** (`n_ens=8`) trained in parallel on the GPU, plus robust
  scaling, smooth clipping, label smoothing and a tuned LR schedule.

Public evidence on this competition: the public recipe reaches CV 0.96118 / LB 0.96102,
already above our XGBoost, and one study found it gets better with engineered inputs
and more epochs (fold-0 0.9609 → 0.9614).

## 2. What Model 2 builds
Two RealMLP variants on the same seed-42 folds as everything else. Both vectors are kept
for the stack (Final Model 4).

| variant | inputs | epochs | role |
|---|---|---|---|
| `realmlp_pub` | 21 raw columns + a categorical twin of each numeric/rating column | 3 | control: the public recipe on our folds |
| `realmlp_fe` | the above + Model 1's features: route profile, value counts, nested target encoding, original-data teacher logits (`og_xgb`, `og_realmlp`) | 6 | **the submission** |

New teacher: `og_realmlp`, a RealMLP trained only on the 130k original rows (3 seeds × 8
epochs). It's a second view of the "clean labels", from a different model family than
`og_xgb`. Teacher probabilities are near 0/1, so they go in as **logits**.

## 3. Hyperparameters
The public RealMLP recipe (lr 0.053, wd 0.0236, batch 256, hidden 512-256-128, SiLU,
dropout 0.05, PLR σ 2.33, label smoothing 0.01, `n_ens=8`). Not tuned: a public sweep of
embedding size, dropout, lr, batch size and label smoothing moved fold-0 AUC by < 0.0001.

## 4. Then: does it complement Model 1?
This is the real test. On the OOF vectors we measure:
- correlation with Model 1 (lower = more useful),
- a **logistic-regression stack on logits** of Model 1 + Model 2, scored out-of-fold
  (each row's blend weights fitted without that row).

## 5. Submissions (2 of today's remaining 9)
1. `realmlp_fe` alone: tells us the single-model LB.
2. Model 1 + Model 2 stack: tells us whether diversity pays on the LB.

## 6. Success criteria
| | target |
|---|---|
| `realmlp_fe` OOF AUC | ≥ 0.9611 (beat Model 1) |
| M1 + M2 stack OOF AUC | ≥ 0.9614 |
| Spearman vs Model 1 | clearly below 0.99 |

## 7. Known caveat
RealMLP picks its best epoch on the validation fold (`val_metric_name='1-auc_ovr'`). With
3–6 epochs that's at most a 1-in-6 choice, so the optimism is tiny, but it isn't zero.
The LB − CV gap is the external check.
