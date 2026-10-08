# Research — Airline Passenger Satisfaction (Kaggle Playground S6E10)

Planning folder. No training code lives here — this is the thinking that drives it.

## Read in this order

| # | File | What it settles |
|---|------|-----------------|
| 00 | [dataset_analysis.md](dataset_analysis.md) | What the data actually is, and the 6 findings that shape every model decision |
| 01 | [metric_and_validation.md](metric_and_validation.md) | Which metric we're scored on — **answered: ROC AUC** — and how to CV honestly |
| 02 | [feature_engineering.md](feature_engineering.md) | The shared feature library every model plan draws from |

## Model plans

| # | Model | Preprocessing needed? | Plan |
|---|-------|----------------------|------|
| 1 | LightGBM | Light | [model_1_lightgbm_plan.md](model_1_lightgbm_plan.md) |
| 2 | CatBoost | Light | [model_2_catboost_plan.md](model_2_catboost_plan.md) |
| 3 | XGBoost | Light | [model_3_xgboost_plan.md](model_3_xgboost_plan.md) |
| 4 | Neural network (MLP) | **Heavy — mandatory** | [model_4_mlp_plan.md](model_4_mlp_plan.md) · [model_4_mlp_preprocessing_plan.md](model_4_mlp_preprocessing_plan.md) |
| 5 | ExtraTrees / diversity model | Light | [model_5_extratrees_plan.md](model_5_extratrees_plan.md) |
| 6 | Ensemble / stacking | Uses stacked OOF | [model_6_ensemble_plan.md](model_6_ensemble_plan.md) |

## Month roadmap

[roadmap.md](roadmap.md) — week-by-week sequencing, and what "done" means at each stage.

---

## Data provenance: there are no per-model data folders

**All six notebooks read `train.csv` / `test.csv` straight from the attached competition —
nothing else, and nothing to upload.** The `Model N/data/` folders that used to sit here
contained only a README explaining why they were unused, and were removed on 2026-10-01
to kill the ambiguity. Features are built in memory by the embedded copy of
`_shared_features.py`; a 700k × 45 CSV would cost ~150 MB of Kaggle's disk and an I/O
step per run for zero benefit, and two separately generated CSVs *can* drift apart in a
way in-memory features cannot.

What used to live in those READMEs, per model — all of it is enforced in code, not in a
file on disk:

| Model | Model-specific handling, applied inside the notebook |
|---|---|
| 1 LightGBM | categoricals as pandas `category` with an explicit shared `CategoricalDtype`; native NaN on the 292 missing delays; rating `0` → NaN |
| 2 CatBoost | categoricals as plain `str`; `-1` sentinel for the missing delays |
| 3 XGBoost | ordinal-encoded categoricals; native NaN; `tree_method='hist'` |
| 4 MLP | **exporting is actively wrong here**, twice over: the `StandardScaler` μ/σ must be fit *inside each fold*, so a single CSV would freeze one set of statistics — exactly the silent-leakage trap — and the 128-column matrix is only a ~26 s build anyway |
| 5 ExtraTrees | `zero_mode='keep'`: the rating `0` stays a real level, because sklearn trees cannot route NaN and ExtraTrees' random thresholds find the structure regardless |
| 6 Ensemble | consumes `oof_*.npy` / `test_*.npy` predictions, not features — see [INTERFACE.md](INTERFACE.md) |

If an export is ever wanted for debugging, generate it from `research/_shared_features.py`
and name it `train_model_N.csv` / `test_model_N.csv` — never by hand, and remember an
exported MLP matrix is unscaled.

## The short version

- 699,635 train rows, 299,844 test rows, 21 features, binary target at **44.36% positive**.
- **Train and test are i.i.d.** (every KS test p > 0.08). Plain stratified CV is valid. No adversarial validation needed.
- **`id` is pure noise** (corr with label = 0.0001). No leakage to exploit — this competition is won on honest modelling.
- The signal is concentrated: `Online boarding` (r=0.56), `Inflight entertainment` (0.43), `Seat comfort` (0.40), then a cliff at `Flight Distance` ≈ 1200 and `Class`/`Type of Travel`.
- **A synthetic artifact matters**: 13 "1–5" rating columns actually contain a `0`, and those zeros cluster into 4 digital-journey columns. Rows with all 4 zeroed are **94.4% satisfied** vs a 44% base rate. This is the single most exploitable structure found.

## The open question is now CLOSED — the metric is ROC AUC

**Confirmed 2026-10-01 from the competition's own Evaluation tab** (browser render,
not a web-search guess). Verbatim:

> "Submissions are evaluated on **area under the ROC curve** between the predicted
> probability and the observed target."
>
> "For each `id` in the test set, you must predict a probability for the
> `satisfaction` variable." — columns `id,satisfaction`

Competition tags: `Beginner`, `Tabular`, **`Roc Auc Score`**. Timeline: started
**2026-10-01**, final submission **2026-10-31** 11:59 PM UTC. Prizes: swag only,
no points or medals.

What this changes, and what it doesn't:

- **Calibration is irrelevant.** Ranking is all that scores. The log-loss shrinkage /
  isotonic machinery in [01_metric_and_validation.md](01_metric_and_validation.md)
  and Model 6 Step 5 is **not needed** for the submission.
- **Rank-averaging is the correct blend** (Model 6 Step 3), and it is strictly more
  robust than probability-space blending here.
- **The float constant in `sample_submission.csv` was consistent with this** — a prior
  of 0.4436 ranks as a flat line, which scores 0.5 AUC. The reasoning that ruled out
  accuracy still holds; we simply now know which of the two survivors it is.
- **Internal tuning stays on log loss.** It is the more sensitive per-fold signal and
  the plans already report AUC alongside it, so no notebook needs rework. The
  *decision* metric is AUC; the *diagnostic* metric is log loss.
