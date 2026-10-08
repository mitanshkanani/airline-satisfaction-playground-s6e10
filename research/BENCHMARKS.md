# Measured Baselines

Every number here was measured on the real data, not estimated. Updated as runs complete.

## Reference — LightGBM + engineered features

`add_features(zero_mode='nan')`, 5-fold stratified seed 42, early stopping 200 on logloss.

| | |
|---|---|
| **OOF AUC** | **0.958666** |
| **OOF log loss** | **0.227400** |
| **OOF accuracy** | **0.926234** |
| Per-fold AUC | 0.95863 / 0.95760 / 0.95940 / 0.95867 / 0.95909 |
| Fold σ (accuracy) | ~0.0007 |
| Features | 45 (21 raw + 24 engineered) |
| Runtime | 71s, 5 folds, local CPU |

**This was the number every other model was measured against — from the benchmark
script.** It is now superseded as the reference by the notebook run below, which
reproduces it at 0.958954 (+0.00029, inside noise) and is the artifact that actually
runs on Kaggle.

## Model 1 — the NOTEBOOK run end to end (2026-10-01)

Everything above this section came from `research/_bench23.py`, a benchmark script.
**This is the first full-scale execution of `Model 1/Model_1_LightGBM.ipynb` itself**,
every code cell, on the real 699,635 rows. Local CPU, 12 visible cores, `n_jobs=4`.

| | |
|---|---|
| **OOF ROC AUC** | **0.958954** |
| OOF log loss | 0.226485 |
| OOF accuracy | 0.926459 |
| Per-fold AUC | 0.95920 / 0.95788 / 0.95973 / 0.95881 / 0.95919 |
| Fold σ (AUC) | **0.000689** |
| Fold σ (log loss) | 0.001810 |
| Features | 45 |
| Best iterations | 880 / 769 / 831 / 858 / 1029 (mean 873) |
| Runtime | **1509s (25 min)** — stage 1 128s, stage 2 sweep 463s, stage 3 918s |
| Params chosen | `num_leaves=127, min_child_samples=50, lr=0.02, n_estimators=4000` |

### The staged tuning gained nothing, now measured on the notebook itself

Stage 1 baseline (fold 0, defaults `lv=31, mcs=50, lr=0.05`): AUC **0.95879**,
log loss 0.22751, 1464 iterations, 121s.

| Stage | Fold-0 log loss | Gain vs previous |
|---|---|---|
| Stage 1 defaults | 0.22751 | — |
| Stage 2 capacity sweep winner (`lv=127, mcs=50`) | 0.22684 | **+0.00067** |
| Stage 3 full-OOF AUC vs the script baseline | 0.958954 vs 0.958666 | **+0.00029** |

Both are **under the 0.0015 decision threshold and under 1× fold σ.** The roadmap's
Week-2 claim that "staged tuning is *not* worth it" is now confirmed by the notebook's
own run, not just asserted. Practical consequence: **do not spend Kaggle hours on Models
2/3 capacity sweeps.** Take the defaults, spend the compute on Model 4.

**The sweep also corrected two planning assumptions.**

1. The cell comments rank configs cheapest-first by `num_leaves` because "tree building
   cost scales close to linearly with num_leaves". Measured: `lv=127` was the *cheapest*
   config in the sweep (35s) and `lv=31` the most expensive (70s), because bigger trees
   early-stop ~5× sooner (106 iterations vs 561). The wall-clock budget never bound.
2. The Stage 3 comment claims `lr=0.02` early-stops at "~1734 iterations (59s/fold)".
   Measured: **769–1029 iterations, 81–249s/fold.** Fewer iterations than predicted, and
   ~2.5× the per-fold cost. The `n_estimators=4000` ceiling is therefore nowhere near
   binding, and the real notebook total is 25 min, not the "~5 minutes" the comment projects.

### Log-loss selection is safe for a confirmed-AUC metric — measured

The metric is now confirmed as ROC AUC, and Stage 2 still ranks by log loss. Checked
whether that costs anything: across the 9 sweep configs the log-loss winner
(`lv=127, mcs=50`, ll 0.22684) and the AUC winner (`lv=127, mcs=100`, auc 0.95899) sit
**0.00004 AUC apart**. All three `lv=127` configs occupy the top three on both metrics.
So log-loss ranking selects the same capacity region as AUC ranking here, and the
measured 0.958954 stands regardless. No rework needed.

### What actually carries the model — gain importances vs the plan's story

Top of the gain table (mean over 5 folds): `Flight Distance` 12,214 · `Age` 11,848 ·
`dist_x_business` 6,757 · `mean_rating` 5,991 · `mean_physical` 5,494 · `mean_digital`
4,701 · `Inflight wifi service` 4,577 · `Checkin service` 4,141.

Bottom: `no_digital` 1 · `age_65p` 1 · `absent_ease` 5 · `absent_online` 12 ·
`absent_departure/arrival` 14 · `is_long_haul` 33 · `absent_inflight` 49 ·
`is_business_travel` 99.

Three readings, and the first matters because the plan gets it backwards:

- **`Online boarding` is 16th by gain (3,081) despite being the single strongest feature
  by marginal correlation (+0.560).** Gain importance is biased toward high-cardinality
  continuous columns, which get thousands of splits; a 6-level rating cannot compete on
  that scale even when it is the most predictive column in the frame. This is **not**
  evidence that `Online boarding` is weak — do not drop it on the strength of this table.
  The notebook's own results markdown asserts it is "worth more than the next three
  features combined", which the gain table contradicts and the correlation table supports.
- **`is_business_travel` alone is worth 99; `dist_x_business` is worth 6,757.** That is
  the Finding-5 interaction confirmed at model level: the travel type carries almost
  nothing on its own and almost everything once multiplied by distance.
- **The Group-A zero indicators earn ~nothing here** (`no_digital` 1, all four `absent_*`
  ≤ 49). They are not useless — the 2,811 all-zero rows still have to be routed — but
  once the ratings are NaN-ified (A1) LightGBM gets the same split for free, so the
  explicit indicators are redundant for trees. They remain load-bearing for the MLP, which
  is exactly where the one-hot version lives. **Ablating Group A from Model 1 would be
  within noise; ablating it from Model 4 would not.**

**Verdict: Model 1's notebook is the reference artifact. 0.958954 is the number to beat.**

## Model 1 on Kaggle — the harness reproduces bit-for-bit (2026-10-01)

`Model 1/kaggle submission 1/` holds the committed Kaggle run: the executed notebook,
`oof_lgb.npy`, `test_lgb.npy`, `submission.csv`, `summary_lgbm.json`.

| | local (12-core, lightgbm 4.7.0) | **Kaggle (4 CPU, lightgbm 4.6.0)** |
|---|---|---|
| OOF ROC AUC | 0.9589539876979698 | **0.9589539876979698** |
| OOF log loss | 0.22648488912634168 | 0.22648488912634154 |
| OOF accuracy | 0.9264587963723941 | 0.9264587963723941 |
| Best iterations | 880/769/831/858/1029 | 880/769/831/858/1029 |
| Sweep winner | `lv=127, mcs=50` | `lv=127, mcs=50` |
| Runtime | 1509s | **594s** |

**`oof_lgb.npy` and `test_lgb.npy` are byte-identical across the two machines** — md5
`ff828bf11aa9be52545d713c767ff3eb` on both, `np.array_equal` True, max abs diff exactly
0.0 on all 699,635 OOF rows and all 299,844 test rows. That is the validation the
roadmap's Week-4 "critical check" asks for, and it passed: the CV harness is not
machine-dependent, not library-version-dependent (4.6.0 vs 4.7.0), and the number we
blend against is the number Kaggle produces.

**One honest caveat, checked rather than assumed.** `submission.csv` is *not*
byte-identical between the two runs — max abs difference **4.44e-16**, i.e. one ULP of
float64. The reason is that the `.npy` files are stored as float32, which absorbs that
noise, while the CSV carries full float64 precision from the fold-averaging sum. Spearman
and Pearson between the two test vectors are both exactly **1.0000000000**, so the
ranking — which is all ROC AUC reads — cannot differ. Recorded because "identical" is
true of the artifacts that matter and slightly false of the CSV, and the difference
between those two statements is the kind of thing that bites later.

Kaggle was **2.5× faster** than the local box at the same `n_jobs=4`, so the earlier
"budget 35–60 min for Kaggle" estimate was pessimistic — Model 1 takes **~10 min** there.

### The run also settled the mount path, and that breaks two notebooks

```
DATA_DIR: /kaggle/input/competitions/playground-series-s6e10
```

Kaggle mounts competition data **two levels** under `/kaggle/input`, not one. Checked
every notebook's resolver against that confirmed path:

| Model | Resolver | Result |
|---|---|---|
| 1 LightGBM | scans `/kaggle/input` and `/kaggle/input/*/*` | ✅ **proven by this run** |
| 2 CatBoost | `/kaggle/input` + recursive `**/train.csv` | ✅ |
| 3 XGBoost | fixed candidate list + fixed subdirs `("", "train", "data", "playground-series-s6e10")` | ❌ **will fail** — `competitions/` is unreachable, no recursive search |
| 4 MLP | fixed list + two-level `os.listdir` scan | ✅ |
| 5 ExtraTrees | fixed list + recursive glob filtered on `COMP_NAME` | ✅ |
| 6 Ensemble | hardcodes `/kaggle/input/airline-passenger-satisfaction`, else `../data` | ❌ **will fail** — never mentions `playground-series-s6e10` |

Models 3 and 6 need Model 1's `find_data_dir()` block before they are run on Kaggle.
Both fail loudly with a directory listing rather than silently, so neither can produce a
wrong answer — but each will cost a session.

## Model 2 — CatBoost notebook, executed end to end on GPU (2026-10-01)

First full execution of `Model 2/Model_2_CatBoost.ipynb`. All 11 code cells, real
699,635 rows, **`task_type='GPU'`** on a local RTX 3050 (4 GB).

| | |
|---|---|
| **OOF ROC AUC** | **0.958464** |
| OOF log loss | 0.227530 |
| OOF accuracy | 0.926449 |
| Per-fold AUC | 0.95846 / 0.95736 / 0.95936 / 0.95847 / 0.95869 |
| Fold σ (AUC) | 0.00064 |
| Best iterations | 1417 / 1110 / 1271 / 1301 / 1213 (cap 2500, ES 200) |
| **Runtime** | **447s (7.5 min) for all 5 folds on GPU** |
| Peak process memory | ~10.6 GB (matters: Kaggle's CPU/GPU notebooks get ~16 GB) |

vs LightGBM's 0.958954: **−0.000490**, i.e. inside 1× fold σ. Parity, not a win.

**The GPU number is the operational finding.** The roadmap recorded CatBoost as
"⚠️ local benchmark timed out at the 30-min cap; run on Kaggle". On GPU the identical
config finishes in **7.5 minutes**. That was not a slow model, it was a slow *device
choice* — caused by the detection bug below, and it would have burned a Kaggle session.

**Fixed in this pass** (`research/_build_model_2_nb.py`, notebook rebuilt):

1. **Device was inferred from `torch.cuda.is_available()`.** CatBoost does not use
   torch, so on any CUDA machine without torch installed the notebook silently ran the
   entire job on CPU — which is exactly what happened on the first local execution.
   Replaced with a 2000-row GPU probe fit that cannot lie.
2. **Wrote `submission_model_2_catboost.csv`,** which Kaggle never scores. Now
   `submission.csv`, with row-count / uniqueness / range / NaN asserts added.
3. **Dumped ~200 MB of `train_model_2.csv` + `test_model_2.csv`** into the notebook
   output on every commit. `DUMP_PREPROCESSED` now defaults to `False`.
4. **Categoricals passed through a level→level `dict` + `.map()`** — an identity
   transform whose `levels` were built after `dropna()`, so any value pandas rendered as
   the string `'nan'` mapped to a real NaN *inside a cat feature*. Now plain
   `astype(str)` plus a NaN assert.

### Model 2 on Kaggle — same score, different vectors (2026-10-01)

`Model 2/kaggle submission 1/` holds the committed run: `oof_catboost.npy`,
`test_catboost.npy`, `submission_model_2.csv`.

| | local GPU (RTX 3050) | **Kaggle GPU** |
|---|---|---|
| OOF ROC AUC | 0.958464 | **0.958480** |
| OOF log loss | 0.227530 | 0.227560 |
| OOF accuracy | 0.926449 | 0.926307 |

The **score** reproduced to +0.000017 — 4% of the fold σ, so the model is as
reproducible as Model 1's in the only way that matters.

The **vectors are not reproducible.** Unlike LightGBM's byte-identical OOF, CatBoost's
local and Kaggle vectors differ row by row: max abs difference **0.345**, zero of 699,635
rows equal, Spearman between them 0.98993. That is GPU non-determinism — atomics ordering
in the histogram reductions, and different hardware (an RTX 3050 against Kaggle's card).

**Operational consequence, and it is not subtle:**

1. **Never mix a locally-generated vector into a Kaggle blend.** Model 6 must blend the
   Kaggle `oof_*.npy` files against the Kaggle `test_*.npy` files from the *same runs*.
   Pairing a local OOF with a remote test vector, or vice versa, silently degrades the
   blend — and degrades it in a way that looks like "the ensemble isn't helping."
2. The local CatBoost numbers are still valid as a **plumbing and score** check, which is
   what they were for. They are not blend inputs.
3. This asymmetry is worth knowing before it surprises anyone: Model 1 is bit-reproducible
   across machines because it ran on CPU; Model 2 is not, because it ran on GPU. A CPU
   CatBoost run would be reproducible but is not worth the 30 minutes.

**Correlation and blend, recomputed on the two Kaggle vectors** (the pair that will
actually be blended):

| | value |
|---|---|
| Pearson CatBoost ↔ LightGBM | **0.99781** (local pair: 0.99778) |
| Spearman | 0.97303 |
| Error correlation | 0.99112 |
| Best rank-blend gain over lgb alone | **+0.000117** at w=0.3 (local: +0.000116) |

The conclusion is unchanged by the non-determinism, which is the reassuring part: the
redundancy is a property of the models, not of the run.

### CatBoost is the *most* redundant model measured so far

This is the result that matters, and it inverts the plan's central expectation.
`model_2_catboost_plan.md` predicted CatBoost was "the one whose errors will differ
most usefully from LightGBM's".

| Pair | Pearson | Spearman | Error correlation |
|---|---|---|---|
| LightGBM vs **CatBoost** | **0.99778** | 0.97262 | **0.99101** |
| LightGBM vs ExtraTrees | 0.99366 | 0.92373 | — |
| LightGBM vs MLP (numpy fallback) | 0.98611 | 0.91979 | 0.94722 |

Blend of lgb + catboost, rank space:

| Weight on CatBoost | AUC | Gain vs lgb alone |
|---|---|---|
| 0.10 | 0.959021 | +0.000067 |
| 0.20 | 0.959058 | +0.000104 |
| **0.30** | **0.959070** | **+0.000116** |
| 0.40 | 0.959056 | +0.000102 |
| 0.50 | 0.959016 | +0.000062 |

Probability space gives the same picture (+0.000115 at w=0.3), so this is not a
rank-vs-prob artefact.

**Best achievable gain is +0.000116 — 8% of the 0.0015 decision threshold, ~1/13th of
what counts as real on this data.** Three independent diversity candidates have now
been measured and all three fail the same way. Adding the MLP vector to the lgb+catboost
pair makes it *worse*: 0.958437, **−0.000517 vs LightGBM alone**.

**Consequence for Week 4.** The ensemble is no longer expected to pay. The honest
submission is trending toward **Model 1 alone at 0.958954**, with lgb+catboost at
w≈0.3 as a +0.0001 rounding-error garnish. The only thing that can still change this is
a **real torch MLP** that lands materially below ~0.98 correlation with LightGBM — and
that is now a high bar, because three models have cleared every other bar and missed
this one.

**Caveat that must be closed before trusting any blend figure:** no `fold_ids_*.npy`
exists for Models 1 or 2, so fold alignment between them is *assumed* from both notebooks
using `StratifiedKFold(5, shuffle=True, random_state=42)`, not verified. Row order is
safe (both index `oof[va_idx]` over `train.csv` order), but Model 6's stacking check
needs the actual assignment. Have Models 1–5 each write `fold_ids_<tag>.npy`.

## ⚠️ The ensemble thesis now has its first direct evidence, and it is negative (2026-10-01)

Model 1's fresh OOF vector was blended against the MLP and ExtraTrees OOF vectors sitting
in the local `/kaggle/working` output directory. **This is the Week-3 question, answered
on real vectors for the first time.**

| | lgb | mlp | extratrees |
|---|---|---|---|
| Standalone AUC | **0.958954** | 0.954318 | 0.951912 |
| Pearson vs lgb | — | **0.98611** | 0.98143 |
| Spearman vs lgb | — | 0.91979 | — |
| **Error** correlation vs lgb | — | **0.94722** | — |

Blend of lgb + mlp:

| Weight on MLP | Space | AUC | Gain vs lgb alone |
|---|---|---|---|
| 0.00 | — | 0.958954 | — |
| 0.05 | rank | 0.958945 | **−0.000009** |
| 0.10 | rank | 0.958911 | −0.000043 |
| 0.20 | rank | 0.958779 | −0.000396 |
| 0.30 | rank | 0.958558 | −0.000396 |
| 0.50 | rank | 0.957813 | −0.001141 |
| 0.50 | prob | 0.957401 | −0.001553 |

**Every non-zero weight is at best neutral and at worst clearly negative.** The plan's
success criterion for Model 4 was "correlation with LightGBM below ~0.95" — the MLP
vector misses it at **0.986**, and the error correlation (the number the plan said
actually matters) is 0.947. This is now the *second* diversity source to fail the same
way after ExtraTrees.

**Three caveats that keep this a strong signal rather than a final verdict — read all
three before acting on it:**

1. **The MLP vector is the NumPy-fallback artifact, not the torch model.** `torch` is not
   installed on this machine, so whatever produced `oof_mlp.npy` here ran the fallback
   path at AUC 0.9543. The real torch MLP (5 folds × 2 seeds × 40 epochs) is unmeasured
   and *could* be both stronger and more decorrelated. This test indicts the current
   vector, not the architecture.
2. **Fold alignment is assumed, not verified.** There is no `fold_ids_*.npy` in that
   output directory, so nothing on disk proves `oof_mlp.npy` and `oof_lgb.npy` used the
   same seed-42 split. If they did not, the blend numbers are meaningless — and would be
   biased *downward*, which is the direction that matters. Model 3 is the only notebook
   that writes fold ids; have it (or Model 1) write one before trusting any blend figure.
3. `C:/kaggle/working/oof_extratrees.npy` carries **39,259 exact zeros (5.61%)**. An
   earlier revision of this document called those "rows that never received an
   out-of-fold prediction — a truncated run". **That was wrong, and the correction
   matters.** 96.55% of those rows are class 0, against a 55.64% base rate. Missing
   predictions would sit at the base rate; these do not. They are genuine
   `P(class 1) = 0.0` votes — ExtraTrees with `min_samples_leaf=1` produces whole pure
   leaves, and a small forest (that file came from the 110-second-budget run at
   `n_estimators=120`) produces a lot of them.
   **What is actually wrong with that file is different:** it is a *reduced-scale* run
   (AUC 0.951912 vs the documented 0.955556), not a truncated one, and its log loss of
   0.3048 is inflated by clipping those exact zeros to 1e-7 rather than by any modelling
   failure. The complete artifact is `research/_smoke_working/oof_extratrees.npy`:
   **zero unfilled rows, AUC 0.955556, log loss 0.236387** — which is the pair of numbers
   this document quotes.

**What to do with this:** the honest prior on Model 6 is now **~0 gain**, and it has been
measured twice rather than assumed. Do not build the ensemble hoping for +0.002. The
decision rule stays: run the real torch MLP, re-correlate against `oof_lgb.npy` with a
fold-id file present, and if it is also ≥0.98 correlated **submit Model 1 alone** — that
is a legitimate outcome the plan already anticipated, not a failure to tune harder.

## Model 3 on Kaggle, and the fold-alignment question is now CLOSED (2026-10-01)

`Model 3/kaggle submission 1/` — ran on **`device: cuda`** (the GPU probe worked on
Kaggle), **OOF AUC 0.958696**, log loss 0.227257, accuracy 0.926340, ~19s/fold.

### Every blend number in this file rested on an assumption. It is now verified.

`fold_ids_model3.npy` was compared against a freshly reconstructed
`StratifiedKFold(5, shuffle=True, random_state=42)` over the same 699,635 labels:

```
saved fold_ids  : (699,635,) int8  sizes [139927 ×5]
canonical(5,42) : (699,635,) int8  sizes [139927 ×5]
>>> IDENTICAL: True   mismatches: 0
```

**Zero mismatched rows.** The caveat attached to every correlation and blend figure
above — "fold alignment is assumed, not verified" — is retired. Those numbers are sound.

### Three Kaggle vectors, all fold-proven

| | CV OOF AUC | Public LB | LB − CV |
|---|---|---|---|
| LightGBM | 0.958954 | 0.95837 | −0.00058 |
| XGBoost | 0.958696 | 0.95822 | −0.00048 |
| CatBoost | 0.958480 | 0.95806 | −0.00042 |

Three independent models, three consistent offsets of −0.0004 to −0.0006, each smaller
than the bootstrap SE of a public-LB AUC (0.00042–0.00105 depending on split size).
**The harness transfers.** Ordering on LB matches ordering on CV exactly.

Pairwise Pearson, all on Kaggle vectors: **lgb–xgb 0.99889**, cat–lgb 0.99781,
cat–xgb 0.99813. XGBoost is the most redundant of all three.

Blends vs LightGBM alone (rank space, folds now proven):

| Blend | AUC | Gain |
|---|---|---|
| lgb + catboost (w 0.30) | 0.959071 | +0.000117 |
| lgb + xgboost (w 0.30) | 0.959018 | +0.000064 |
| lgb + cat + xgb (equal) | 0.959045 | +0.000091 |
| **lgb + cat + xgb (.5/.25/.25)** | **0.959080** | **+0.000126** |
| lgb + cat + xgb + mlp (equal) | 0.958719 | **−0.000235** |

**The three-tree ensemble buys +0.000126 — 8% of the 0.0015 decision threshold, and
roughly 1/5 of the public-LB noise.** Adding the MLP makes it worse than LightGBM alone.

That settles the question the whole Week-4 plan was built around. Three boosters of the
same family on a clean 700k-row dataset with one dominant learnable structure are not
three models; they are one model measured three ways. **The submission is LightGBM, and
the only thing that can still change that is a genuinely different model family** —
which means the real torch MLP, and it now has to beat 0.986 correlation to matter.

### The naming convention works on Kaggle

`Model_3_submission.csv` and the downloaded `submission.csv` are byte-identical
(md5 `fbd9ecee023fccc86d97a924950e3ad7`), confirming the dual-write does what it is for:
Kaggle scores the plain name, the model-named copy survives for side-by-side comparison.

## Model 4 on Kaggle — the real torch MLP ran, and the ensemble question is settled (2026-10-01)

`Model 4/kaggle submission 1/`. First execution of the **torch** path ever — the log
confirms `BACKEND : torch | DEVICE : cuda | cuda:0`, arch `BatchNorm -> 256 -> 64 -> 1`,
5 folds × 2 seeds, ~25s per fold-seed.

| | |
|---|---|
| **OOF ROC AUC** | **0.957601** |
| Public LB | 0.95739 (gap −0.00021, the tightest of the four) |
| Logistic-regression floor on the same 128 features | 0.949756 |
| **MLP − LR** | **+0.007845** → the preprocessing is sound, go/no-go bar cleared |
| Per-fold AUC | 0.95767 / 0.95670 / 0.95834 / 0.95759 / 0.95778 |
| Seed spread | 0.000001 – 0.000424 |
| Leak re-check | fold-scoped vs full-data scaler: Δlogloss −0.000003, ΔAUC +0.000001 |

So the plan's warning is retired: **the MLP beats its own linear floor decisively**, and
the leakage risk was theoretical, as the preprocessing plan's correction note claimed.

### But it is the weakest of the four, and no more decorrelated than the others

All four committed Kaggle vectors, folds proven identical:

| | LightGBM | CatBoost | XGBoost | MLP |
|---|---|---|---|---|
| CV AUC | **0.958954** | 0.958480 | 0.958696 | 0.957601 |
| Public LB | **0.95837** | 0.95806 | 0.95822 | 0.95739 |
| Pearson vs lgb | — | 0.99781 | 0.99889 | **0.99607** |
| Spearman vs lgb | — | 0.97303 | 0.98467 | **0.94992** |
| Error corr vs lgb | — | 0.99112 | 0.99550 | **0.98408** |

The MLP *is* the most decorrelated of the four — Spearman 0.9499 vs LightGBM, the lowest
cross-model rank correlation measured. The plan's bar was "below ~0.95", and it lands at
0.9499. **It clears the bar by one ten-thousandth and still adds nothing**, because it
clears the bar on the weaker metric while being 0.0014 AUC *behind* LightGBM.

Best blend found over all subsets with two weightings:

| Blend | AUC | Gain over LightGBM alone |
|---|---|---|
| lgb + cat + xgb + mlp (0.5 / .167 / .167 / .167) | 0.959121 | **+0.000167** |
| lgb + cat + xgb (0.5/.25/.25) | 0.959080 | +0.000126 |
| lgb + mlp (50/50) | 0.958825 | −0.000129 |

**+0.000167 is 11% of the 0.0015 decision threshold and roughly a third of the public-LB
noise.** Four model families — leaf-wise boosting, ordered boosting, depth-wise boosting
and a neural network — have produced one ranking.

### Verdict

**Submit LightGBM alone.** The ensemble has now been measured from four directions and
fails from all of them. This is the outcome the plan explicitly allowed for: *"if the
weight search returns zero for most models, that is the search working, not a failure."*
Remaining Kaggle time is better spent on Model 5 for completeness and Model 6 for the
record than on hoping for a blend gain that four independent measurements say is not
there.

Figures: `analysis/figures/09_model_agreement.png` shows the correlation matrices and
every blend gain against the threshold line.

## Models 5 and 6 on Kaggle — the ensemble question is answered by Model 6 itself (2026-10-01)

**Model 5 (ExtraTrees)** committed: OOF AUC **0.955359**, log loss 0.236403, mean Pearson
correlation with the other four **0.99438**. It is the weakest model and the second most
redundant.

**Model 6 was executed end to end locally against all five committed Kaggle vectors** —
the only notebook in the repo that can be, since it trains nothing. All 15 code cells,
zero failures, correct artifacts (`submission.csv`, `Model_6_submission.csv`,
`submission_ensemble.csv`, `blend_weights.json`). Its own report:

| model | weight | AUC | mean corr |
|---|---|---|---|
| lgb | 0.200 | **0.958954** | 0.99685 |
| xgboost | 0.200 | 0.958696 | 0.99674 |
| catboost | 0.200 | 0.958480 | 0.99678 |
| mlp | 0.200 | 0.957601 | 0.99536 |
| extratrees | 0.200 | 0.955359 | 0.99438 |
| **5-way blend** | 1.000 | **0.958575** | — |

**gain vs LightGBM alone: −0.000379.** The weight optimiser never beat equal weighting by
the 0.0015 threshold, so it fell back to equal weights — and equal weights across five
near-identical models is strictly worse than the best single model.

Honest nested-CV estimates (second-level, the only ones worth trusting):

| space / objective | AUC |
|---|---|
| prob / auc | 0.958844 |
| prob / logloss | 0.959104 |
| rank / auc | 0.958798 |
| rank / logloss | 0.958617 |

Two of the four are below LightGBM's 0.958954; the one that is not (prob/logloss,
+0.00015) is optimising a metric that is not the score. **Every AUC-targeted estimate
loses to the single model.**

Model 6 printed the correct conclusion without being told to: *"the blend did not beat the
best single model by more than 0.0015. The models are too correlated for ensembling to
pay."*

### ⚠️ Model 6's runtime is a problem, and it is not a Kaggle-specific one

The local end-to-end run took **~90 minutes**, on a 12-core desktop, for a notebook that
fits no models. The cost is the nested-CV weight search: coordinate descent over a
5-simplex where every objective evaluation is a `roc_auc_score` on 699,635 rows, times
outer folds, times inner folds, times 2 spaces × 2 objectives. Kaggle's 4-core runner will
be slower, not faster.

That is ~90 minutes of a session to be told something the four-model analysis on this page
already said. **Decide before running it on Kaggle** — the options, in ascending
invasiveness:

1. **Don't run Model 6 at all.** Submit LightGBM's `submission.csv` (0.95837 public).
   The ensemble has been measured from five directions and fails from all of them.
2. **Run it for the record** and accept the session cost, knowing the answer in advance.
3. **Subsample the weight search** — fit blend weights on ~150k OOF rows instead of
   699,635. Five weights are five parameters; the estimate is statistically ample at
   150k (SE of AUC ~0.0005) and this cuts the cost ~5×. This is a methodology change, so
   it needs a decision, not a silent edit.

### Final standings — all five models, Kaggle CV vs public LB

| Model | CV OOF AUC | Public LB | LB − CV |
|---|---|---|---|
| **1 LightGBM** | **0.958954** | **0.95837** | −0.00058 |
| 3 XGBoost | 0.958696 | 0.95822 | −0.00048 |
| 2 CatBoost | 0.958480 | 0.95806 | −0.00042 |
| 4 MLP (torch) | 0.957601 | 0.95739 | −0.00021 |
| 5 ExtraTrees | 0.955359 | — | — |
| 6 Blend (5-way equal) | 0.958575 | — | **−0.000379 vs lgb** |

**The submission is Model 1.** Five models, five inductive biases, one ranking.

## Decision rule




> A gain must exceed **0.0015 AUC** (2× fold σ) to be real. Anything smaller is noise.

## Feature validation

| Feature | corr with target | Verdict |
|---|---|---|
| `dist_x_business` (distance × is_business_travel) | **+0.473** | Best engineered feature — beats `Flight Distance` alone (0.370) |
| `n_low` (count of ratings ≤ 2) | −0.401 | Strong, near-monotone |
| `mean_rating` | 3.015 → 3.735 by class | Strong |
| `n_zero_digital` | 0.440 → 0.944 across 0–4 | Strongest *categorical* signal |

## Sanity checks passed

- Positive rate: 0.443573 ✓
- `n_zero_digital` distribution: `{0: 662000, 1: 23383, 2: 4877, 3: 6564, 4: 2811}` ✓
- MLP feature matrix: 128 float32 cols, no NaN, no inf, builds in 1.9s ✓
- Rating zeros → NaN: 72,768 cells ✓

## Model results

| # | Model | AUC | Log loss | Pearson vs lgb | Status |
|---|---|---|---|---|---|
| 1 | LightGBM | **0.958954** | **0.226485** | — | ✅ **notebook run end to end** (0.958666 from the script) |
| 2 | CatBoost | 0.958464 | 0.227530 | **0.99778** | ✅ **notebook run end to end, GPU, 447s** |
| 3 | XGBoost | 0.958362 | 0.228160 | *unmeasured* | ✅ script benchmark, 1102s local CPU |
| 4 | MLP | *0.9553* | *0.2380* | 0.98611 | ⚠️ partial (NumPy fallback; torch path never run) |
| 5 | ExtraTrees | 0.955556 | 0.236387 | 0.99366 | ✅ measured |
| — | *LogReg on MLP features* | *0.949269* | *0.269199* | — | ✅ **the MLP's floor** |
| 6 | Ensemble | 0.959070 best found | — | — | ⚠️ **+0.000116 over lgb alone = noise.** See above |

The **Pearson vs lgb** column is the one that decides Week 4, and every model measured
in it has come in above 0.986.

---

## ⚠️ Model 4 (MLP): what was verified locally, and what was NOT (2026-10-01)

`torch` is **not installed** on this machine, so the notebook was executed
through its **pure-NumPy fallback** backend at reduced scale (2 folds × 1 seed ×
1 epoch). The real Kaggle run is 5 folds × 2 seeds × up to 40 epochs on the
**torch** path, which is a different code path that has **never been executed**.

**Verified by running on the real 699,635 rows:**

- `build_mlp_features()` → exactly **128** float32 cols, 0 NaN, 0 inf, ~26 s.
- All data assertions pass: 699,635 / 299,844, positive rate 0.44357272006117476,
  NaN 292 / 130, `n_zero_digital` `{0:662000, 1:23383, 2:4877, 3:6564, 4:2811}`,
  all-4-zero segment label rate **0.9438**.
- The fold-scoped scaler is provably not a full-data scaler: fold-0 fitted means
  differ from full-data means on **127/128** columns, largest gap 2.15
  (`dist_x_business`: 1102.38 full-data vs 1104.53 fold-0). Training fold is
  centred at 9.1e-06 with unit scale; the validation fold is *not* centred
  (6.2e-03), which is exactly what a fold-scoped scaler should produce.
- LogisticRegression on the same matrix: **AUC 0.949269**, logloss 0.269199.
- MLP (NumPy fallback, 1 epoch): **AUC 0.955349**, logloss 0.238007,
  accuracy 0.922114 — **beats LR by +0.006**, so the preprocessing is sound.
- The 94.4% segment is recovered: OOF mean 0.9537 on the all-4-zero rows.

**Independently reproduced (fold 0 only):** a separate logreg run on the same
128-column matrix scored **AUC 0.947026 / logloss 0.279234** on fold 0, against
LightGBM's fold-0 **0.95863**. The two logreg figures (0.9470 vs 0.949269)
differ because one is fold 0 alone and the other averages 2 folds; both put the
linear floor ~0.010–0.012 under LightGBM. Consistent, so the number stands.

This is worth stating plainly because the logreg baseline was originally
predicted to land near **0.85**. It did not. A linear model on this encoding is
far stronger than anticipated, which is the strongest available evidence that
`build_mlp_features()` is genuinely well-formed — a broken encoding would not
reach 0.947. The practical consequence: **the MLP must clear ~0.947 on the same
fold to justify a TPU run.** It does not have to match LightGBM's 0.9587 (a
neural net rarely does on tabular data at this size), but scoring *below* a
linear model on its own features means the architecture or training loop is
wrong, and that must be fixed before spending Kaggle compute on it.

**Corrected an assumption in the plan.** The leakage size was *measured*, not
asserted: fitting the scaler on all 699,635 rows changes fold-0 logloss by only
**−1e-6**. On this feature set the leak is negligible, because nearly every
column is a one-hot or a bucketed aggregate and only 292 rows are NaN. The
fold-scoped fit stays — it is free — but the "the leaky number will look
dramatically better" framing in the plan is not what the data shows. This is a
real finding for the record: **the leakage risk here was theoretical, not
material**, and it would only become material for a feature that learns a
distribution (target encoding, count encoding, KMeans/PCA).

**Not verified (must be checked on the first real Kaggle run):**

1. The **torch** training path, end to end. It never ran here.
2. The `BatchNorm1d` + `ReduceLROnPlateau` + `restore_best_weights` behaviour.
3. Full 40-epoch convergence and the real 5-fold × 2-seed number.
4. OOF correlation with LightGBM — the plan's *actual* success criterion.
   Cell 14 loads `oof_lgb.npy` and reports it when present.

**Runtime warning:** the NumPy fallback costs **~50 s/epoch/fold**. At 5 folds ×
2 seeds × 40 epochs that is multi-hour. If Kaggle reports `BACKEND : numpy`,
switch the accelerator to GPU or expect a very long run.

---

## ⚠️ ExtraTrees: measured, and it does NOT earn a place (2026-10-01)

The plan said ExtraTrees would lose to LightGBM but add decorrelated value.
**The first half was right; the second half was wrong.**

| Weight on ET | Blended AUC | Blended log loss |
|---|---|---|
| **0.00** | **0.958666** | **0.227400** |
| 0.10 | 0.958617 | 0.227477 |
| 0.20 | 0.958436 | 0.227793 |
| 0.30 | 0.958182 | 0.228305 |
| 0.50 | 0.957543 | 0.229836 |

**The optimal weight is zero.** Every non-zero weight makes both metrics worse,
monotonically. On log loss the degradation is immediate and unambiguous.

**Why:** the correlation is far too high.

| | |
|---|---|
| Pearson (LGB vs ET) | **0.99366** |
| Spearman (LGB vs ET) | 0.92373 |

Despite deliberately different inductive biases — random split thresholds vs
greedy splits, full-depth vs leaf-wise growth — the two models land on nearly
the same ranking of rows. On a dataset this clean, with 700k rows and no noise
to model, "a weaker model of the same family" adds no independent information.

**Decision: keep Model 5's notebook (it is correct and runnable) but expect
its blend weight to be 0.** If Model 6 confirms zero, that is a legitimate
result, not a failure to tune harder — and chasing it would be wasted effort.

The plan's own success criterion said "blend contribution is positive; if it
isn't, drop the model and note it." That criterion is now met, and this note
is the record.

**What this implies for Model 6:** ExtraTrees was the *cheap* diversity source.
If the boosters are similarly correlated, the blend will be thin. The MLP
becomes the important one — it is the only genuinely different model family in
the set. If it is also highly correlated, the honest conclusion is that this
dataset has a single learnable structure and the ensemble will be worth ~0.001,
not the 0.001–0.003 the plan projected.

## XGBoost: measured (2026-10-01)

`n_estimators=3000, learning_rate=0.05, max_depth=8, subsample=0.8,
colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=20, tree_method='hist'`,
early stopping 200 on logloss, 5 folds. **1102s** on local CPU.

| | AUC | Log loss |
|---|---|---|
| **XGBoost** | **0.958362** | **0.228160** |
| LightGBM | 0.958666 | 0.227400 |
| Difference | **−0.000304** | +0.000760 |

Per-fold AUC: 0.95842 / 0.95725 / 0.95928 / 0.95827 / 0.95860. Best iterations
529–716, so `n_estimators=3000` was never the binding constraint.

**The plan's expectation was "~0.001 of LightGBM, and the smallest blend
weight."** Measured: 0.0003 behind. So XGBoost landed even closer to LightGBM
than predicted, which makes it *more* redundant, not less.

This is the second model now to land inside the noise band of LightGBM:

| Model | AUC | vs LightGBM | Verdict |
|---|---|---|---|
| LightGBM | 0.958666 | — | reference |
| XGBoost | 0.958362 | −0.0003 | inside noise (σ≈0.0007) |
| ExtraTrees | 0.955556 | −0.0031 | outside noise, but 0.9937 correlated |

**Implication for Model 6.** Two of three measured tree models are
indistinguishable from LightGBM, and the third is near-perfectly correlated with
it. If XGBoost is also ~0.99 correlated, the three-tree blend is worth ~0 and
the ensemble collapses to "LightGBM, plus whatever the MLP adds." That is the
honest prior now, and it is what Model 6 must be prepared to report.

It also means **the marginal value of running Models 2 and 3 on Kaggle is low.**
They are cheap and they are insurance against LightGBM having a bad day, but
neither is likely to move the score. The compute is better spent on Model 4.

## Correction log

- **2026-10-01** — Earlier docs estimated a realistic ceiling of 0.93–0.94 AUC.
  The measured baseline is **0.9587**, so that estimate was too pessimistic and
  has been revised. The data is more separable than marginal correlations
  suggested; the `Online boarding` × `Class` × `Type of Travel` structure is
  very clean once trees can carve it.
