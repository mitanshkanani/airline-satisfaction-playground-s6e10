# Airline Passenger Satisfaction — Kaggle Playground S6E10

## Current state (2026-10-06)

**Best: Final Model 4 (stack of our 8 + public goodpjw2008 48 + busyaprime 5) — CV 0.961990, public LB 0.96169, rank #29 / 920 when submitted (now #31 / 934)** (was #249 before it, #519 at the start). Final Model 6 (all public libraries + 10-fold/kNN/TabM members) also gave no gain (6A LB 0.96168; on 2026-10-07 our team fell to #66/983 because the board moved): see `final_models/model_6/Final_Model_6_Report.pdf`. Final Model 5 (stacker, pseudo-labels, fold-seed members) gave no gain: see `final_models/model_5/Final_Model_5_Report.pdf`. Report: `final_models/model_4/Final_Model_4_Report.pdf`.

```
final_models/              <- active work
  leaderboard_tracker.py   run after every submission -> leaderboard/rank_over_time.svg + submissions_scores.svg
  model_1/                 XGBoost + route-ID features + original-data teacher
    IMPLEMENTATION_PLAN.md, Final_Model_1_XGBoost.ipynb, Final_Model_1_Report.pdf, outputs/
previous_models/           Models 1-6 from the first pass (LightGBM/CatBoost/XGB/MLP/ET/blend)
data/original/             TJ Klein original dataset (teejmahal20/airline-passenger-satisfaction)
research/, analysis/       first-pass research notes and EDA figures
```

Everything below documents the first pass (now in `previous_models/`; paths say `Model N/`).

---

Working repository for the S6E10 competition. Six models, each a
self-contained Kaggle notebook, feeding one ensemble.

**Current best: LightGBM + engineered features — OOF AUC 0.958954, log loss 0.226485.**
(5-fold, seed 42. Measured locally **and reproduced on Kaggle with a byte-identical
`oof_lgb.npy`** — md5 `ff828bf1…`, same 873 mean iterations, same sweep winner.
Kaggle runtime 594s. See [research/BENCHMARKS.md](research/BENCHMARKS.md).)

---

## Layout

```
research/          Planning + analysis. Read 00_dataset_analysis.md first.
  _shared_features.py    Verified feature engineering (single source of truth)
  BENCHMARKS.md          Every measured number
  roadmap.md             Week-by-week sequencing

Model 1/  LightGBM      Model 1.ipynb   — the reference model
Model 2/  CatBoost      Model 2.ipynb
Model 3/  XGBoost       Model 3.ipynb
Model 4/  MLP           Model 4.ipynb   — needs heavy preprocessing
Model 5/  ExtraTrees    Model 5.ipynb   — diversity model
Model 6/  Ensemble      Model 6.ipynb   — blends 1-5, run LAST

Each folder holds exactly one self-contained notebook and nothing else. There
are no per-model data folders: every notebook reads `train.csv` / `test.csv`
straight from the attached competition and builds its features in memory. The
rationale (and the one useful note each of those folders used to carry) is now
in [research/README.md](research/README.md#data-provenance-there-are-no-per-model-data-folders).
```

## Running on Kaggle

**Nothing needs uploading except the notebook.** Each `Model N/*.ipynb` is
self-contained: the feature engineering is embedded verbatim from
`research/_shared_features.py`, and the data path is resolved by scanning
`/kaggle/input`. There are no `data/` subfolders any more — see
[research/README.md](research/README.md#data-provenance-there-are-no-per-model-data-folders).

1. Open the competition → **Code + Notebooks → + New Notebook** (this attaches
   `playground-series-s6e10` automatically). Then **File → Upload Notebook** and
   pick the `.ipynb`, or paste its cells.
2. **Accelerator — it differs per model, and picking wrong costs hours:**

   | Model | Accelerator | Why |
   |---|---|---|
   | 1 LightGBM | **None (CPU)** | Needs a special OpenCL/CUDA build that the Kaggle wheel lacks; a TPU is unusable to it. Falls back to CPU by design. |
   | 2 CatBoost | **GPU, if one is offered** | Native CUDA training, no special build needed. Measured locally: the GPU branch turns a >30-min CPU job into minutes. |
   | 3 XGBoost | **GPU, if one is offered** | Has a `device='cuda'` branch (`tree_method='hist'` on CPU otherwise). |
   | 4 MLP | **GPU or TPU** | The only model that genuinely needs an accelerator. Save quota for it. |
   | 5 ExtraTrees | **None (CPU)** | sklearn; no GPU path exists. |
   | 6 Ensemble | **None (CPU)** | Trains nothing — it blends vectors. |

   Every notebook auto-detects and falls back to CPU, so a wrong choice is a wasted
   quota problem, not a crash. **A TPU is not a CUDA GPU** — if the only accelerator
   offered is "GPU TPU v4 x2", Models 2 and 3 will land on CPU regardless. Check
   *Session options → Accelerator* in your own editor to see what you are actually
   being offered; the notebooks adapt either way.
3. **Save version → Save & Run All (Commit).** A live "Run All" session dies with the
   tab and its `/kaggle/working` outputs vanish with it — Model 6 then has nothing to
   read. Commit is the step that persists the `.npy` artifacts.
4. **Models 1–5 first, then Model 6.** Model 6 globs `oof_*.npy` from
   `/kaggle/working`. Either run all six in one session (`make_dependent`), or attach
   each earlier notebook's *committed output* as an input to Model 6.
5. Submit from the notebook's **Output → submission.csv → Submit to Competition**.
   Metric is **ROC AUC**; 10 submissions/day, 2 selectable as finals.

Runtime, **measured on Kaggle, not estimated**: Model 1 commits in **594s** on the
4-CPU runner (`n_jobs=4`) — faster than the 1509s it took on a 12-core desktop, because
LightGBM's OpenMP scaling is poor and Kaggle's four cores are less contended. The same
run produced a bit-identical OOF vector to the local one, so the timing difference comes
with no numerical difference.

Notebooks write:
- `/kaggle/working/submission.csv` — `[id, satisfaction]`, probabilities. The only name
  Kaggle scores.
- `/kaggle/working/Model_<N>_submission.csv` — the same bytes under a name that says
  which model made it, so the six can be compared side by side.
- `/kaggle/working/oof_<tag>.npy` — 699,635 out-of-fold predictions
- `/kaggle/working/test_<tag>.npy` — 299,844 test predictions

Each committed Kaggle run is archived locally under
`Model <N>/kaggle submission <run>/` — the downloaded notebook with its output cells,
plus the `.npy` and `.csv` files it produced. That folder is the evidence trail behind
every number in `research/BENCHMARKS.md`.

Tag spellings are in [research/INTERFACE.md](research/INTERFACE.md); `id` order in the
test set already matches `sample_submission.csv` exactly (verified), so no reindexing is
needed.

## The one rule that matters

**All six notebooks use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.**

The ensemble blends out-of-fold vectors. If fold boundaries differ between
models, those vectors are not comparable, the fitted blend weights are
meaningless, and the ensemble ends up *worse than no ensemble* — with errors
small enough to look fine. This is the single most important convention in the
repo. If you re-run a model with a different seed, re-run it with 42.

## What the data actually is

Three findings that drive every modelling decision, all measured:

1. **Ratings are 0–5, not 1–5.** The `0` is invalid and means "no digital
   touchpoint" — and it inverts the relationship. Rows with all 4 digital
   columns zeroed are **94.4% satisfied** against a 44.4% base rate. Trees
   handle this natively; an MLP fed raw numbers learns the strongest feature
   **backwards**, which is why Model 4 needs its own preprocessing.

2. **No leakage, no shift.** `id` correlates 0.0001 with the target. Train and
   test are statistically identical (all KS p > 0.08). So there is no trick
   here — the score comes from honest modelling and the blend.

3. **Two hard cliffs.** Flight Distance breaks at ~1200, and distance only
   moves satisfaction for *business* travellers (personal travel is flat at
   ~0.10 at every distance). Age collapses above 65. The engineered feature
   `dist_x_business` correlates **0.473** with the target — better than
   `Flight Distance` alone at 0.370.

Full detail: [research/00_dataset_analysis.md](research/00_dataset_analysis.md)

## ✅ The evaluation metric: ROC AUC (confirmed 2026-10-01)

Read off the competition's Evaluation tab, primary source:

> "Submissions are evaluated on **area under the ROC curve** between the predicted
> probability and the observed target."

So **ranking is all that scores** — calibration is irrelevant, and the blend should be
fitted in rank space (Model 6 Step 3). We still report log loss and accuracy internally
because they are the sharper per-fold diagnostic, and switching the early-stopping
metric now would invalidate the measured 0.9587 reference.

`sample_submission.csv` ships a constant 0.44357272006117476 — the exact train target
mean — which is why accuracy was ruled out before the page could be read. A flat prior
ranks as a tie and scores 0.5 AUC.

Competition runs 2026-10-01 → **2026-10-31 11:59 PM UTC**. Swag only, no points/medals.

## Decision rule

> A gain must exceed **0.0015 AUC** (2× fold σ) to be real. Below that it is
> noise on 700k rows.

Re-run any decision worth trusting across 2–3 seeds before believing it.

## Dependencies

pandas, numpy, scikit-learn, lightgbm, xgboost, catboost, torch, scipy, nbformat.
All available on Kaggle's default image. No internet access needed at runtime.
