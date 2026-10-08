"""Builds Final_Model_1_Report.pdf from outputs/results_m1.json and outputs/submission_result.json.
Run after the notebook has executed and the submission has been scored:  python make_report.py"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = HERE / "report_figures"
FIG.mkdir(exist_ok=True)
R = json.load(open(OUT / "results_m1.json"))
S = json.load(open(OUT / "submission_result.json"))
A = R["ablation"]
FULL = A["route+og"]

# ---------- palette (validated reference palette, light mode) ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE,
                     "figure.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    p = FIG / name
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


# ---------- figures ----------
def fig_ablation():
    names = ["Previous best\n(LightGBM, old FE)", "Raw 21 columns\n(XGBoost)", "+ route-ID\nfeatures", "+ original-data\nknowledge"]
    vals = [R["prev_best_cv"], A["raw"]["oof_auc"], A["route"]["oof_auc"], FULL["oof_auc"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    cols = [MUTED, MUTED, C1, C2]
    lo = min(vals) - 0.0008
    ax.bar(range(4), np.array(vals) - lo, bottom=lo, color=cols, width=0.6, edgecolor=SURFACE, lw=2)
    for i, v in enumerate(vals):
        d = "" if i == 0 else f"\n{v - vals[0]:+.5f}"
        ax.text(i, v + 0.00005, f"{v:.6f}{d}", ha="center", va="bottom", fontsize=9)
    ax.axhline(S["top1_at_submit"], color=INK2, lw=1, ls="--")
    ax.text(3.45, S["top1_at_submit"], f"public #1 = {S['top1_at_submit']:.5f}", fontsize=8, color=INK2, va="bottom", ha="right")
    ax.set_xticks(range(4), names, fontsize=9)
    ax.set_ylim(lo, max(vals + [S["top1_at_submit"]]) + 0.0007)
    ax.set_ylabel("5-fold OOF ROC AUC")
    ax.set_title("Ablation: what each feature block is worth", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    style(ax)
    return save(fig, "ablation.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.26
    for j, (k, c, lab) in enumerate([("raw", MUTED, "raw"), ("route", C1, "+ route"), ("route+og", C2, "+ original")]):
        v = [f["auc"] for f in A[k]["folds"]]
        ax.bar(np.arange(5) + (j - 1) * w, v, width=w, color=c, label=lab, edgecolor=SURFACE, lw=1.5)
    allv = [f["auc"] for k in A for f in A[k]["folds"]]
    ax.set_ylim(min(allv) - 0.0005, max(allv) + 0.0004)
    ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
    ax.set_ylabel("validation AUC")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    ax.set_title("Every fold improves, not just the average", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    style(ax)
    return save(fig, "folds.png")


def fig_curves():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, c, lab in [("raw", MUTED, "raw"), ("route", C1, "+ route"), ("route+og", C2, "+ original")]:
        for i, cur in enumerate(A[k]["curves"]):
            x = np.arange(len(cur)) * 10
            ax.plot(x, cur, color=c, lw=1.6 if i == 0 else 0.8, alpha=1 if i == 0 else 0.45, label=lab if i == 0 else None)
    ax.set_ylim(0.950, max(max(c) for c in FULL["curves"]) + 0.0015)
    ax.set_xlabel("boosting round")
    ax.set_ylabel("validation AUC")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Learning curves (all 5 folds per setting)", loc="left", fontsize=11)
    style(ax)
    return save(fig, "curves.png")


def fig_importance():
    imp = sorted(FULL["importance"].items(), key=lambda kv: kv[1])[-20:]
    names, vals = zip(*imp)
    total = sum(FULL["importance"].values())
    fig, ax = plt.subplots(figsize=(8, 5.2))
    cols = [C2 if n == "og_xgb" else C1 if (n.startswith(("te_", "fdm_", "cnt_")) or n == "fd_cnt") else MUTED for n in names]
    ax.barh(range(len(names)), np.array(vals) / total * 100, color=cols, height=0.7, edgecolor=SURFACE, lw=1.5)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("share of total gain among top-30 features (%)")
    ax.set_title("Feature importance (gain, mean over folds)", loc="left", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C2, label="original-data model"), Patch(color=C1, label="route-ID features"),
                       Patch(color=MUTED, label="raw columns")], frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    style(ax)
    return save(fig, "importance.png")


def fig_zones():
    z = R["og_zones"]
    fig, ax = plt.subplots(figsize=(8, 3))
    labs = [d["zone"] for d in z]
    ax.bar(range(len(z)), [d["positive_rate"] for d in z], color=[C1, MUTED, C2], width=0.55, edgecolor=SURFACE, lw=2)
    for i, d in enumerate(z):
        ax.text(i, d["positive_rate"] + 0.02, f"{d['positive_rate']:.1%} satisfied\n{d['rows']:,} rows", ha="center", fontsize=8)
    ax.set_xticks(range(len(z)), [f"{l}\n(original model says {r})" for l, r in zip(labs, ["<2%", "2-98%", ">98%"])], fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("actual satisfaction rate")
    ax.set_title("The original-data model vs our competition labels", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    style(ax)
    return save(fig, "og_zones.png")


def fig_dist():
    fig, ax = plt.subplots(figsize=(8, 3))
    b = np.linspace(0, 1, 41)
    o, t = np.array(R["oof_pred_hist"]), np.array(R["test_pred_hist"])
    ax.step(b[:-1], o / o.sum(), where="post", color=C1, lw=2, label="train (out-of-fold)")
    ax.step(b[:-1], t / t.sum(), where="post", color=C2, lw=1.5, ls="--", label="test")
    ax.set_xlabel("predicted probability of 'satisfied'")
    ax.set_ylabel("share of rows")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Prediction distribution: train OOF vs test", loc="left", fontsize=11)
    style(ax)
    return save(fig, "distribution.png")


figs = dict(ablation=fig_ablation(), folds=fig_folds(), curves=fig_curves(), importance=fig_importance(),
            zones=fig_zones(), dist=fig_dist())
LB_PNG = HERE.parent / "leaderboard" / "rank_progress.png"

# ---------- document ----------
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor(C1), spaceBefore=10, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.6, leading=13.4, alignment=TA_LEFT, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
CODE = ParagraphStyle("C", parent=P, fontName="Courier", fontSize=8, leading=10.5, backColor=colors.HexColor("#f2f1ee"),
                      borderPadding=5, spaceBefore=4, spaceAfter=8)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)


def p(t, st=P):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths=None, hl_last=False, hl_rows=()):
    data = [[Paragraph(str(c), ParagraphStyle("t", parent=P, fontSize=8.3, leading=10.5, spaceAfter=0)) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(C1)),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f5")]),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    rows_hl = list(hl_rows) + ([len(rows) - 1] if hl_last else [])
    for r in rows_hl:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdeee6")))
    t.setStyle(TableStyle(st))
    return t


def img(path, width=17):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width * cm, height=width * cm * h / w)


def footer(c, d):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(colors.HexColor(INK2))
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 1 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


gain = FULL["oof_auc"] - R["prev_best_cv"]
lb_gain = S["public_score"] - R["prev_best_lb"]
fold = FULL["folds"]
og_gain = FULL["oof_auc"] - A["route"]["oof_auc"]
route_gain = A["route"]["oof_auc"] - A["raw"]["oof_auc"]
z = {d["zone"]: d for d in R["og_zones"]}
story = []

# ---- title ----
story += [Spacer(1, 1.2 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
          p("Final Model 1 — XGBoost with Route-ID Features and Original-Data Knowledge",
            ParagraphStyle("T", parent=H1, fontSize=20, leading=25)),
          p(f"Model report · {S['submitted_at'][:10]} · team Mitansh kanani", SMALL), Spacer(1, 0.5 * cm)]

story += [p("1. Executive summary", H1)]
story += [table([
    ["", "Previous best (old Model 1, LightGBM)", "Final Model 1 (this report)", "Change"],
    ["5-fold OOF ROC AUC", f"{R['prev_best_cv']:.6f}", f"<b>{FULL['oof_auc']:.6f}</b>", f"<b>{gain:+.6f}</b>"],
    ["Public leaderboard AUC", f"{R['prev_best_lb']:.5f}", f"<b>{S['public_score']:.5f}</b>", f"<b>{lb_gain:+.5f}</b>"],
    ["Public rank", f"#{S['rank_before']} of {S['teams_before']}", f"<b>#{S['rank_after']} of {S['teams_after']}</b>",
     f"<b>{S['rank_before'] - S['rank_after']:+d} places</b>"],
    ["Gap to public #1", f"{S['top1_at_submit'] - R['prev_best_lb']:.5f}", f"{S['top1_at_submit'] - S['public_score']:.5f}", ""],
], widths=[4 * cm, 4.8 * cm, 4.6 * cm, 3.6 * cm]), Spacer(1, 6)]
story += [p(
    f"Our six previous models all landed on the same ranking of passengers (pairwise correlation ≥ 0.996) and on a public "
    f"score near 0.958, while the leaderboard top sat near 0.9618. Six different learners agreeing that closely meant the "
    f"bottleneck was the <b>input</b>, not the learner. Final Model 1 adds two pieces of information the old models never had. "
    f"It treats <b>Flight Distance as a route identifier</b> (+{route_gain:.5f} AUC), and it uses a model trained only on the "
    f"<b>original 130k-row airline dataset</b> as a clean 'teacher' feature (+{og_gain:.5f} AUC on top). Together they add "
    f"<b>{gain:+.5f}</b> AUC in cross-validation, {gain / 0.0015:.1f}× our 0.0015 significance threshold, and every one of the "
    f"5 folds improves.")]
story += bullets([
    f"<b>Why this approach:</b> it is what Chris Deotte (Kaggle Grandmaster, 1st place S6E3) does in every playground: "
    f"treat the synthetic data as a copy of a real dataset and pull knowledge from the original. We verified both ideas on "
    f"our own data before building anything.",
    f"<b>Model:</b> one XGBoost (GPU), {FULL['n_features']} features, 5-fold stratified CV (seed 42, the same folds as all "
    f"previous models), early stopping on AUC. No hyperparameter tuning; the features do the work.",
    f"<b>Runtime:</b> {R['total_seconds'] / 60:.0f} minutes for the full notebook on a laptop RTX 3050, including all three ablation runs.",
])

# ---- background ----
story += [PageBreak(), p("2. Where we started", H1)]
story += [p("The competition asks for the probability that an airline passenger is <i>satisfied</i>, scored by ROC AUC "
            "(only the ranking of predictions matters, not their calibration). Data: 699,635 training rows, 299,844 test rows, "
            "22 columns: 4 numeric (Age, Flight Distance, two delays), 14 survey ratings from 0 to 5, and 4 categoricals "
            "(Gender, Customer Type, Type of Travel, Class). Ten submissions per day, competition closes 31 October 2026.")]
story += [table([
    ["Previous model", "CV OOF AUC", "Public LB", "Note"],
    ["Model 1 LightGBM", "0.958954", "0.95837", "best so far, 45 engineered features"],
    ["Model 3 XGBoost", "0.958696", "0.95822", "Pearson 0.9989 with LightGBM"],
    ["Model 2 CatBoost", "0.958480", "0.95806", "Pearson 0.9978 with LightGBM"],
    ["Model 4 MLP (torch)", "0.957601", "0.95739", "most different, still 0.996 correlated"],
    ["Model 5 ExtraTrees", "0.955359", "0.95534", "weakest"],
    ["Model 6 5-way blend", "0.958575", "—", "worse than LightGBM alone (−0.00038)"],
], widths=[4 * cm, 2.6 * cm, 2.4 * cm, 8 * cm])]
story += [Spacer(1, 6), p(
    f"On 6 October 2026 this put us at <b>#{S['rank_before']} of {S['teams_before']}</b>. The gap to #1 was "
    f"{S['top1_at_submit'] - R['prev_best_lb']:.4f} AUC, about five times our fold-to-fold noise. Tuning, seeds and blending can't close "
    f"a gap that size, and the previous ensemble work had already shown that. Something structural was missing.")]

# ---- research ----
story += [p("3. Research: what the leaders do", H1)]
story += [p("<b>Chris Deotte (cdeotte).</b> NVIDIA Kaggle Grandmaster, 1st place in Playground S6E3 (March 2026) and a "
            "regular top finisher. His published 'KGMON playbook' is: EDA → baselines → GPU feature engineering → hill "
            "climbing → stacking → pseudo-labelling. In every write-up we read (S5E2, S5E3, S6E3), the largest gains come "
            "from the <b>original real-world dataset</b> the synthetic competition data was generated from. He uses it as "
            "<i>priors</i> (target rate per value), as <i>snap</i> features (nearest original value), as a "
            "<i>nearest-neighbour lookup</i> of the original label, and as training data for <i>teacher models</i> whose "
            "predictions become features. His S6E3 summary: 'treat the synthetic data generation process as a source of "
            "structured signal rather than noise.'")]
story += [p("<b>About 'using data from all months'.</b> A teammate understood that Chris uses data from every month. What his "
            "write-ups actually show is the <i>original</i> dataset of the same episode. Each month's playground is built "
            "from a different source (customer churn, backpack prices, rainfall…), so other months contain no airline "
            "passengers and could not help here. We follow what he actually does.")]
story += [p("<b>This competition's public work</b> (read 6 October 2026) points the same way. The best public notebook "
            "(goodpjw2008, LB 0.96108) and a 0.9606 notebook (Rugved Bane) both find that Flight Distance is a route ID and "
            "that a model trained on the original data helps as a <i>feature</i>. A third study (karttikjangid05) measured that "
            "simply <i>appending</i> the original rows to train <b>hurts</b> (−0.0004). We used these as hypotheses and measured "
            "each one ourselves before relying on it.")]

# ---- data findings ----
story += [PageBreak(), p("4. The two findings behind the model", H1)]
story += [p("4.1 Flight Distance is a route ID, not a number", H2)]
story += [p("Flight Distance has only 3,521 distinct values across 1 million rows, each repeated many times (median 72 rows "
            "per value, 10% of values have 600+). <b>Every one</b> of them also appears in the original dataset: the generator "
            "copied each original passenger's exact distance. A specific distance therefore identifies a specific route, and "
            "routes differ a lot: among routes with at least 100 rows, the satisfaction rate has a standard deviation of "
            "<b>0.263</b> (on a 0–1 scale).")]
story += [p("Gradient-boosted trees bin numeric columns into 256 buckets, which merges neighbouring routes, so the old models "
            "treated distance as a smooth quantity with a 'cliff' near 1,200 miles and couldn't see per-route effects. "
            "We give the model three explicit descriptions of each route:")]
story += [table([
    ["Block", "What it is", "Uses the target?"],
    ["Route profile (21 cols)", "For each Flight Distance value: the mean of every other column over all train + test rows on that route, plus the route's row count", "No"],
    ["Value counts (4 cols)", "How often each value of Age, Flight Distance and the two delays occurs in train + test", "No"],
    ["Target encoding (6 cols)", "Smoothed satisfaction rate for: FD, Age, FD×Age, FD×Class, FD×Type of Travel, Age×Class×Type×Customer Type", "Yes, nested 5-fold, leak-free"],
], widths=[3.8 * cm, 10 * cm, 3.2 * cm])]
story += [p("<b>Leak control for target encoding.</b> Inside each of the 5 outer CV folds, the training part is split again into "
            "5 inner folds; each training row's encoding is computed only from the other 4 inner folds, so no row ever sees its "
            "own label. Validation and test rows are encoded from the whole outer-training part. Smoothing of 20 pseudo-rows "
            "pulls rare keys toward the global rate.", P)]

story += [p("4.2 The original dataset is a clean teacher", H2)]
story += [p(f"We trained XGBoost on the 129,880 original rows <b>only</b> (3 seeds, averaged) and scored it against our "
            f"competition labels, which it never saw: <b>AUC {R['og_model_auc']:.5f}</b>. That is close to our old best "
            f"model trained on 700k competition rows. Where this teacher is confident, the competition labels mostly agree, "
            f"but not perfectly:")]
story += [img(figs["zones"], 15)]
story += [p(f"Where the teacher says 'sure dissatisfied', {z['sure negative']['positive_rate']:.1%} of competition passengers are "
            f"satisfied anyway; where it says 'sure satisfied', {1 - z['sure positive']['positive_rate']:.1%} are not. The "
            f"competition target looks like <i>the original decision rule plus random label noise</i>. A model trained on "
            f"clean labels gives detail that 700k noisy labels don't fully recover, so we pass its prediction to our model "
            f"as one extra column, <font face='Courier'>og_xgb</font>. Because it uses no competition labels it is computed once "
            f"for train and test, with no leakage risk.")]

# ---- approach ----
story += [PageBreak(), p("5. Model design and why", H1)]
story += [table([
    ["Decision", "Choice", "Why"],
    ["Learner", "XGBoost, GPU (hist)", "Fast on our RTX 3050 (one 5-fold run takes minutes), native categorical support, and it was the strongest tree model on these features in public work."],
    ["Categoricals", "pandas category dtype, partition splits", "Lets XGBoost split on any subset of levels instead of an arbitrary integer order."],
    ["Validation", "StratifiedKFold(5, shuffle, seed 42)", "Same folds as all six previous models, so OOF vectors can be compared and blended row by row."],
    ["Early stopping", "AUC, patience 400, cap 20,000", "AUC is the competition metric; the cap is never reached."],
    ["Tuning", "None (public-recipe defaults)", "A public Optuna study gained only +0.00007 here. We spend effort on features first and tune later."],
    ["Original rows", "Used as a teacher model, not appended", "Appending them was measured to hurt; the teacher prediction helps."],
], widths=[3 * cm, 4.5 * cm, 9.5 * cm])]
story += [p("Hyperparameters", H2),
          p(", ".join(f"{k}={v}" for k, v in R["params"].items() if k not in ("device",)), CODE)]
story += [p("Libraries used", H2)]
story += [table([
    ["Library", "Version", "Used for"],
    ["xgboost", R["xgboost_version"], "Main model and the original-data teacher model, CUDA on GPU"],
    ["pandas", "2.3.3", "Data loading, route profiles, groupby aggregations, value counts"],
    ["numpy", "—", "Arrays, OOF/test vectors"],
    ["scikit-learn", "1.9.0", "StratifiedKFold / KFold, roc_auc_score, log_loss"],
    ["nbformat / nbclient", "—", "Building and executing the notebook reproducibly"],
    ["matplotlib, reportlab", "3.11 / 5.0", "Figures and this PDF"],
    ["Kaggle CLI", "2.2.4", "Data download, submission, leaderboard tracking"],
], widths=[3.8 * cm, 2.4 * cm, 10.8 * cm])]
story += [p(f"Hardware: laptop with NVIDIA GeForce RTX 3050 (4 GB), 12 CPU threads, Python 3.14. Device used: {R['device']}.", SMALL)]

# ---- results ----
story += [PageBreak(), p("6. Results", H1)]
story += [p("6.1 Ablation: each block measured on all five folds", H2)]
story += [img(figs["ablation"], 16)]
rows = [["Setting", "Features", "OOF AUC", "OOF log loss", "Fold σ", "Gain vs previous best", "Runtime"]]
for k, lab in [("raw", "Raw 21 columns"), ("route", "+ route-ID features"), ("route+og", "+ original-data knowledge")]:
    v = A[k]
    rows.append([lab, v["n_features"], f"{v['oof_auc']:.6f}", f"{v['oof_logloss']:.6f}", f"{v['fold_auc_std']:.6f}",
                 f"{v['oof_auc'] - R['prev_best_cv']:+.6f}", f"{v['seconds'] / 60:.1f} min"])
story += [table(rows, widths=[4.2 * cm, 1.7 * cm, 2 * cm, 2.2 * cm, 1.8 * cm, 3 * cm, 2 * cm], hl_last=True)]
story += [p(f"Plain XGBoost on the raw columns ({A['raw']['oof_auc']:.6f}) is about where our old models were, which is the expected "
            f"control. The route features add {route_gain:+.5f}. The teacher adds a further {og_gain:+.5f}, and it is worth more next to the "
            f"route features than it would be alone, because the two pieces of information complement each other: one says "
            f"<i>which</i> route, the other says what a clean model expects for this exact passenger.")]
story += [KeepTogether([p("6.2 Per fold", H2), img(figs["folds"], 16), table([["Fold", "AUC", "Log loss", "Best iteration", "Seconds"]] +
                [[f["fold"], f"{f['auc']:.6f}", f"{f['logloss']:.6f}", f["best_iter"], f["seconds"]] for f in fold],
                widths=[2 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm])])]
story += [p(f"Fold σ is {FULL['fold_auc_std']:.6f}. The total gain of {gain:+.5f} is many times that, and every fold improves, "
            f"so the gain is not noise.")]
story += [PageBreak(), p("6.3 Learning curves", H2), img(figs["curves"], 16)]
story += [p("Validation AUC by boosting round for all 5 folds of each setting. The three settings separate early and stay "
            "separated: the gain comes from the information, not from training longer. Early stopping finds a plateau in "
            "every fold, well before the 20,000 cap.")]
story += [p("6.4 Feature importance", H2), img(figs["importance"], 15)]
story += [p("Gain importance (orange = the original-data teacher, blue = route-ID features, grey = raw columns). Gain "
            "importance favours columns with many distinct values, so treat it as 'what the trees use most' rather than an "
            "exact value ranking. The ablation in 6.1 is the reliable measurement.")]
story += [PageBreak(), p("6.5 Prediction distribution", H2), img(figs["dist"], 15)]
story += [p("Out-of-fold predictions on train and predictions on test have the same shape, so the test set gets the "
            "same kind of predictions the model was validated on. Most rows are confidently near 0 or 1. The remaining error "
            "is concentrated in the 'unsure' middle band.")]
if R.get("corr_vs_prev"):
    c = R["corr_vs_prev"]
    story += [p("6.6 How different is it from our old best?", H2),
              p(f"Pearson correlation with the old LightGBM OOF vector: <b>{c['pearson']:.5f}</b>; Spearman (rank) "
                f"correlation: <b>{c['spearman']:.5f}</b>. Our old models agreed with each other at Pearson ≥ 0.996. The new "
                f"model ranks passengers measurably differently, which is what you'd expect when it sees new information "
                f"rather than the same information through a different learner.")]

# ---- submission ----
story += [PageBreak(), p("7. Submission and leaderboard", H1)]
story += [table([
    ["", "Value"],
    ["Submitted file", S["file"]],
    ["Submitted at (UTC)", S["submitted_at"]],
    ["Public leaderboard AUC", f"<b>{S['public_score']:.5f}</b>"],
    ["CV OOF AUC", f"{FULL['oof_auc']:.6f}"],
    ["LB − CV", f"{S['public_score'] - FULL['oof_auc']:+.5f} (previous models: −0.0002 to −0.0006)"],
    ["Rank before → after", f"#{S['rank_before']} → <b>#{S['rank_after']}</b> of {S['teams_after']} teams"],
    ["Top-10 cutoff at submission", f"{S['top10_at_submit']:.5f} (we are {S['top10_at_submit'] - S['public_score']:+.5f} away)"],
], widths=[5 * cm, 12 * cm])]
story += [Spacer(1, 8)]
if LB_PNG.exists():
    story += [img(LB_PNG, 17), p("Generated by <font face='Courier'>final_models/leaderboard_tracker.py</font>.", SMALL)]
story += [p(S.get("lb_comment", ""))]

# ---- learnings ----
story += [p("8. What we learned", H1)]
story += bullets([
    "<b>When several model families agree to 0.996, stop changing the model and change the input.</b> Five learners on "
    "the old features plateaued together; one learner on new information jumped past all of them.",
    "<b>Playground data is a copy of a real dataset, and the copy leaves fingerprints.</b> Exact values (here, the distance) "
    "carry identity, and the original dataset is a legal, free source of clean labels.",
    "<b>Use the original data as knowledge, not rows.</b> A teacher's prediction helps; appending rows hurts.",
    "<b>Measure every block.</b> The ablation tells us which ideas are worth carrying into the next models.",
])
story += [p("9. Risks and caveats", H1)]
story += bullets([
    "The public leaderboard is about 20% of the test set and wobbles by roughly ±0.0003; we trust CV first.",
    "Target encoding is leak-free by construction (nested folds), and the LB − CV gap above is the external check on that.",
    "XGBoost on GPU isn't bit-for-bit reproducible; re-runs can differ in the 5th decimal.",
])
story += [p("10. Next steps", H1)]
story += bullets([
    "<b>Final Model 2: RealMLP</b> (pytabkit) with a categorical 'twin' for every numeric column and these engineered features as "
    "extra inputs. Public evidence says it is the strongest single model here and, more importantly, wrong in different places from trees.",
    "<b>Final Model 3: LightGBM + CatBoost</b> on the same features, for diversity.",
    "<b>Final Model 4: logistic-regression stack</b> on logits, scored out-of-fold, then hill-climbing model selection.",
    "Then Deotte-style extras: more original-data teachers (nearest-neighbour label lookup), pseudo-labelling of confident test rows.",
])
story += [p("Appendix: files", H1)]
story += [table([
    ["File", "Contents"],
    ["IMPLEMENTATION_PLAN.md", "The plan written before any code"],
    ["build_notebook.py", "Generates the notebook (single source of truth)"],
    ["Final_Model_1_XGBoost.ipynb", "Executed notebook with all outputs"],
    ["outputs/oof_xgb_m1.npy, test_xgb_m1.npy", "699,635 OOF and 299,844 test predictions (for future stacking)"],
    ["outputs/fold_ids_m1.npy", "Fold assignment (proves alignment with other models)"],
    ["outputs/results_m1.json", "Every number in this report"],
    ["outputs/submission.csv", "The submitted file"],
    ["make_report.py", "Builds this PDF"],
], widths=[6.5 * cm, 10.5 * cm])]

doc = SimpleDocTemplate(str(HERE / "Final_Model_1_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Final Model 1 Report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("written", HERE / "Final_Model_1_Report.pdf")
