"""Builds Final_Model_2_Report.pdf from outputs/ (Kaggle run v6). Run: python make_report.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
OUT, ROOT = HERE / "outputs", HERE.parents[1]
FIG = HERE / "report_figures"
FIG.mkdir(exist_ok=True)
R = json.load(open(OUT / "results_m2.json"))
RES, ST = R["results"], R["stacks"]

# ---------- numbers computed from the saved vectors ----------
y = pd.read_csv(ROOT / "data/train.csv", usecols=["satisfaction"])["satisfaction"].astype(int).values
fid = np.load(ROOT / "final_models/model_1/outputs/fold_ids_m1.npy")
V = {"xgb_m1": np.load(ROOT / "final_models/model_1/outputs/oof_xgb_m1.npy"),
     "realmlp_pub": np.load(OUT / "oof_realmlp_pub.npy"), "realmlp_fe": np.load(OUT / "oof_realmlp_fe.npy")}
L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
best = R["best_stack"]
W = ST[best]["weights"]
stack_oof = sum(W[k] * L(V[k]) for k in W)
fold_tab = [{"fold": k, **{n: roc_auc_score(y[fid == k], v[fid == k]) for n, v in {**V, "stack": stack_oof}.items()}} for k in range(5)]
sp = pd.DataFrame(V).corr(method="spearman")
pe = pd.DataFrame(V).corr()
disagree = np.abs(V["xgb_m1"] - V["realmlp_fe"])
LB = dict(m1=0.96084, s2=0.96097, s3=0.96103, rank_m1=279, teams_m1=860, rank_now=247, teams_now=883,
          top1=0.96177, top10=0.96172)

# ---------- palette (validated reference palette, light mode) ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def save(fig, name):
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = FIG / name
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def fig_scores():
    items = [("Model 1\nXGBoost", RES["xgb_m1"]["oof_auc"], MUTED), ("RealMLP-A\npublic recipe", RES["realmlp_pub"]["oof_auc"], C1),
             ("RealMLP-B\n+ our features", RES["realmlp_fe"]["oof_auc"], C1),
             ("Stack\nM1 + A", ST["xgb_m1 + realmlp_pub"]["cv_auc"], C3), ("Stack\nM1 + B", ST["xgb_m1 + realmlp_fe"]["cv_auc"], C3),
             ("Stack\nM1 + A + B", ST[best]["cv_auc"], C2)]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    lo = min(v for _, v, _ in items) - 0.0004
    for i, (n, v, c) in enumerate(items):
        ax.bar(i, v - lo, bottom=lo, color=c, width=0.62, edgecolor=SURFACE, lw=2)
        ax.text(i, v + 0.00002, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(items)), [n for n, _, _ in items], fontsize=8)
    ax.set_ylim(lo, max(v for _, v, _ in items) + 0.0003)
    ax.set_ylabel("5-fold OOF ROC AUC")
    ax.set_title("Single models vs stacks (cross-validated)", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "scores.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    w = 0.2
    for j, (k, c, lab) in enumerate([("xgb_m1", MUTED, "Model 1"), ("realmlp_pub", C1, "RealMLP-A"), ("realmlp_fe", C3, "RealMLP-B"), ("stack", C2, "stack A+B+M1")]):
        ax.bar(np.arange(5) + (j - 1.5) * w, [r[k] for r in fold_tab], width=w, color=c, label=lab, edgecolor=SURFACE, lw=1)
    allv = [r[k] for r in fold_tab for k in ("xgb_m1", "realmlp_pub", "realmlp_fe", "stack")]
    ax.set_ylim(min(allv) - 0.0004, max(allv) + 0.0004)
    ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
    ax.set_ylabel("validation AUC")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left")
    ax.set_title("The stack wins in every fold", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "folds.png")


def fig_disagree():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    idx = np.random.default_rng(0).choice(len(y), 6000, replace=False)
    a1.scatter(V["xgb_m1"][idx], V["realmlp_fe"][idx], s=3, color=C1, alpha=0.35, lw=0)
    a1.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    a1.set_xlabel("Model 1 (XGBoost) prediction")
    a1.set_ylabel("RealMLP-B prediction")
    a1.set_title("6,000 random passengers", loc="left", fontsize=10)
    b = np.linspace(0, 0.5, 26)
    h, _ = np.histogram(disagree, bins=b)
    a2.bar(b[:-1] + 0.01, h / len(y) * 100, width=0.018, color=C2, edgecolor=SURFACE, lw=1)
    a2.set_yscale("log")
    a2.set_xlabel("|XGBoost − RealMLP-B| probability gap")
    a2.set_ylabel("% of rows (log scale)")
    a2.set_title("Where the two models disagree", loc="left", fontsize=10)
    return save(fig, "disagree.png")


def fig_weights():
    fig, ax = plt.subplots(figsize=(8.4, 2.8))
    names = list(W)
    vals = [W[n] for n in names]
    ax.barh(range(len(names)), vals, color=[MUTED, C1, C3][:len(names)], height=0.55, edgecolor=SURFACE, lw=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), ["Model 1 XGBoost" if n == "xgb_m1" else "RealMLP-A" if n == "realmlp_pub" else "RealMLP-B" for n in names])
    ax.set_xlabel("logistic-regression weight on each model's logit")
    ax.set_title("Stack weights: every member earns a real share", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    return save(fig, "weights.png")


figs = dict(scores=fig_scores(), folds=fig_folds(), disagree=fig_disagree(), weights=fig_weights())
LB_PNG = HERE.parent / "leaderboard" / "rank_progress.png"

# ---------- document ----------
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor(C1), spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
CODE = ParagraphStyle("C", parent=P, fontName="Courier", fontSize=7.6, leading=10, backColor=colors.HexColor("#f2f1ee"), borderPadding=5, spaceBefore=4, spaceAfter=8)
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bullets = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths=None, hl_rows=()):
    data = [[Paragraph(str(c), ParagraphStyle("t", parent=P, fontSize=8.3, leading=10.5, spaceAfter=0)) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9eef7")), ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(C1)),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f5")]),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor(GRID)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fdeee6")) for r in hl_rows]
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 2 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


s3 = ST[best]["cv_auc"]
story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 2 — RealMLP Neural Network and a Three-Model Stack", ParagraphStyle("T", parent=H1, fontSize=20, leading=25)),
         p("Model report · 2026-10-06 · team Mitansh kanani · trained on Kaggle GPU (T4 ×2)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "Final Model 1 (XGBoost)", "Final Model 2 (stack)", "Change"],
                ["5-fold CV AUC", f"{RES['xgb_m1']['oof_auc']:.6f}", f"<b>{s3:.6f}</b>", f"<b>{s3 - RES['xgb_m1']['oof_auc']:+.6f}</b>"],
                ["Public leaderboard AUC", f"{LB['m1']:.5f}", f"<b>{LB['s3']:.5f}</b>", f"<b>{LB['s3'] - LB['m1']:+.5f}</b>"],
                ["Public rank", f"#{LB['rank_m1']} of {LB['teams_m1']}", f"<b>#{LB['rank_now']} of {LB['teams_now']}</b>", f"<b>+{LB['rank_m1'] - LB['rank_now']} places</b>"],
                ["Gap to top-10 cutoff", f"{LB['top10'] - LB['m1']:.5f}", f"{LB['top10'] - LB['s3']:.5f}", ""]],
               widths=[4 * cm, 4.3 * cm, 4.6 * cm, 4.1 * cm]), Spacer(1, 6),
         p(f"Final Model 1 gave us the information the leaders had (route IDs and an original-data teacher). The top of the "
           f"leaderboard is decided by <b>combining models that make different mistakes</b>, so Final Model 2 adds a model from a "
           f"different family: <b>RealMLP</b>, a modern neural network for tables. Its rank correlation with our XGBoost is "
           f"only <b>{sp.loc['xgb_m1', 'realmlp_fe']:.3f}</b>; our old models agreed with each other at 0.996+. A logistic-regression stack of "
           f"XGBoost + two RealMLP variants reaches <b>CV {s3:.6f}</b> and <b>public LB {LB['s3']:.5f}</b>, our best so far.")]
story += bullets([f"<b>Best single model:</b> RealMLP-B (RealMLP fed our Model 1 features), CV {RES['realmlp_fe']['oof_auc']:.6f}, slightly above XGBoost's {RES['xgb_m1']['oof_auc']:.6f}.",
                  "<b>Why the stack works:</b> a tree model and a neural network make errors in different places; averaging their logits cancels part of each one's errors.",
                  "<b>Where it ran:</b> all training on a Kaggle GPU (private kernel <font face='Courier'>s6e10-final-model-2-realmlp</font>, version 6)."])

story += [PageBreak(), p("2. Why a neural network, and why RealMLP", H1),
          p("Our first pass proved that more tree models on the same features don't help: LightGBM, XGBoost and CatBoost "
            "ranked passengers almost identically. To gain from a stack, the new model must <i>see the data differently</i>. "
            "RealMLP (Holzmüller et al., 2024, <font face='Courier'>pytabkit</font>) is the strongest published MLP for tabular data, and the strongest "
            "public single model in this competition (the public recipe reports CV 0.96118 / LB 0.96102)."),
          table([["Ingredient", "What it does", "Why it matters here"],
                 ["PLR embeddings", "Each number passes through learned periodic functions before the network", "Lets a smooth network draw sharp, tree-like cut-offs (e.g. delays > 10 min)"],
                 ["Categorical twins", "Every numeric/rating column is also given as a category with its own learned embedding", "One vector per route, per age, per rating: the route-ID idea built into the network"],
                 ["n_ens = 8", "8 networks trained in parallel and averaged", "Smoother, more stable predictions"],
                 ["Robust scaling, smooth clipping", "Tames extreme values (delays up to 1,500+ min)", "Stable training without manual outlier handling"],
                 ["Label smoothing 0.01", "Trains toward 0.99/0.01 instead of 1/0", "~4% of labels are noise (see Model 1 report); less over-confidence"]],
                widths=[3.4 * cm, 6.6 * cm, 7 * cm]),
          p("Two variants", H2),
          table([["Variant", "Inputs", "Epochs", "Role"],
                 ["RealMLP-A", "21 raw columns + categorical twins", "3", "Public recipe; control and diversity member"],
                 ["RealMLP-B", "A + Model 1 features: route profile (21), value counts (4), nested target encoding (6), two teacher logits", "6", "Our main neural model"]],
                widths=[2.6 * cm, 9 * cm, 1.4 * cm, 4 * cm]),
          p("New teacher: <font face='Courier'>og_realmlp</font>", H2),
          p(f"Model 1 used one teacher trained only on the 130k original rows (<font face='Courier'>og_xgb</font>, AUC {R['teacher_auc']['og_xgb']:.5f} on our labels). "
            f"Model 2 adds a second teacher from a different family: a RealMLP trained on the original rows (3 seeds × 8 epochs), "
            f"AUC {R['teacher_auc']['og_realmlp']:.5f}. The two teachers correlate at {R['teacher_auc']['pearson_between']:.3f}, so they add "
            f"slightly different views of the clean labels. Teacher probabilities are near 0/1, so they enter the network as logits."),
          p("Hyperparameters (public recipe, not tuned)", H2),
          p(", ".join(f"{k}={v}" for k, v in R["realmlp_params"].items()), CODE),
          p("A public sweep on this data showed embedding size, dropout, learning rate, batch size and label smoothing each move "
            "fold-0 AUC by less than 0.0001; only more epochs and better inputs helped. That's why B uses 6 epochs and our features.")]

story += [PageBreak(), p("3. The stack", H1),
          p("Each model's out-of-fold probability is converted to a logit; a logistic regression learns one weight per model. "
            "AUC only reads the ranking, so blending in logit space (not probability space) is the natural choice. The stack's own "
            "score is <b>cross-validated</b>: the weights used for each row are fitted on the other rows "
            "(<font face='Courier'>StratifiedKFold(5, seed 7)</font>), so the 0.9614 isn't optimistic. All models share the seed-42 folds, verified "
            "row by row against Model 1's saved fold ids."),
          img(figs["weights"], 15),
          table([["Stack", "CV AUC", "Gain over Model 1"]] +
                [[k.replace("xgb_m1", "Model 1").replace("realmlp_pub", "RealMLP-A").replace("realmlp_fe", "RealMLP-B"), f"{v['cv_auc']:.6f}",
                  f"{v['cv_auc'] - RES['xgb_m1']['oof_auc']:+.6f}"] for k, v in sorted(ST.items(), key=lambda kv: kv[1]["cv_auc"])],
                widths=[9 * cm, 3.5 * cm, 4.5 * cm], hl_rows=[len(ST)]),
          p("RealMLP-A is weaker alone than B, yet the stack still gives it a real weight, because it is the <i>most different</i> "
            "from XGBoost (it never sees our engineered features). That's diversity paying for itself.")]

story += [PageBreak(), p("4. Results", H1), img(figs["scores"], 16)]
rows = [["Model", "CV AUC", "Pearson vs M1", "Spearman vs M1", "Train time"]]
for k, lab in [("xgb_m1", "Model 1 XGBoost"), ("realmlp_pub", "RealMLP-A"), ("realmlp_fe", "RealMLP-B")]:
    secs = RES[k].get("seconds")
    rows.append([lab, f"{RES[k]['oof_auc']:.6f}", "—" if k == "xgb_m1" else f"{pe.loc['xgb_m1', k]:.5f}",
                 "—" if k == "xgb_m1" else f"{sp.loc['xgb_m1', k]:.5f}", f"{secs / 60:.1f} min" if secs else ("reused from v3 run" if k == "realmlp_pub" else "2.6 min (local, Model 1)")])
story += [table(rows, widths=[4.2 * cm, 2.6 * cm, 3 * cm, 3.2 * cm, 4 * cm])]
story += [KeepTogether([p("4.1 Per fold", H2), img(figs["folds"], 16),
                        table([["Fold", "Model 1", "RealMLP-A", "RealMLP-B", "Stack"]] +
                              [[r["fold"], f"{r['xgb_m1']:.6f}", f"{r['realmlp_pub']:.6f}", f"{r['realmlp_fe']:.6f}", f"<b>{r['stack']:.6f}</b>"] for r in fold_tab],
                              widths=[2 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm, 3.6 * cm])])]
story += [p(f"The stack beats Model 1 in all 5 folds (in-sample weights here; the cross-validated total is {s3:.6f}). The gain is "
            f"small, {s3 - RES['xgb_m1']['oof_auc']:+.5f}, but consistent, and the public leaderboard confirmed it.")]
story += [PageBreak(), p("4.2 How different are the two model families?", H2), img(figs["disagree"], 16),
          p(f"Most passengers get the same answer from both models (points on the diagonal). They differ by more than 0.10 in "
            f"probability on <b>{(disagree > 0.1).mean():.1%}</b> of rows and more than 0.20 on <b>{(disagree > 0.2).mean():.1%}</b>. "
            f"Those rows are where the stack earns its gain: when the two disagree, the logistic regression weighs them by "
            f"how reliable each has been overall.")]

story += [p("5. Submissions and leaderboard", H1),
          table([["Submission", "CV AUC", "Public LB", "LB − CV"],
                 ["Final Model 1 (XGBoost alone)", f"{RES['xgb_m1']['oof_auc']:.6f}", f"{LB['m1']:.5f}", f"{LB['m1'] - RES['xgb_m1']['oof_auc']:+.5f}"],
                 ["Stack M1 + RealMLP-A", f"{ST['xgb_m1 + realmlp_pub']['cv_auc']:.6f}", f"{LB['s2']:.5f}", f"{LB['s2'] - ST['xgb_m1 + realmlp_pub']['cv_auc']:+.5f}"],
                 ["<b>Stack M1 + RealMLP-A + RealMLP-B</b>", f"<b>{s3:.6f}</b>", f"<b>{LB['s3']:.5f}</b>", f"{LB['s3'] - s3:+.5f}"]],
                widths=[7.5 * cm, 3 * cm, 3 * cm, 3.5 * cm], hl_rows=[3]),
          p(f"CV order and leaderboard order match exactly, and LB − CV stays in the same −0.0003 to −0.0004 band as before, so our "
            f"validation remains trustworthy. Rank moved from #{LB['rank_m1']} to <b>#{LB['rank_now']} of {LB['teams_now']}</b>. "
            f"The top-10 cutoff is {LB['top10']:.5f}, {LB['top10'] - LB['s3']:.5f} above us.")]
if LB_PNG.exists():
    story += [img(LB_PNG, 17)]

story += [PageBreak(), p("6. What went wrong along the way (and the fixes)", H1),
          table([["Kaggle run", "What happened", "Cause", "Fix"],
                 ["Local attempt", "PyTorch GPU install killed", "PC ran low on memory", "Moved all training to Kaggle"],
                 ["v1–v3", "Runs failed; logs came back empty", "v3 finished RealMLP-A, then died in B", "Added an error catcher that writes error_fe.txt"],
                 ["v4", "Completed via fallback; error file revealed the cause", "<i>NaN values in continuous columns</i>: the value count of a missing Arrival Delay is NaN; RealMLP rejects NaN (XGBoost doesn't care)", "Fill all numeric NaN with 0 before RealMLP"],
                 ["v5", "Pushed before the fix by mistake; same fallback", "Script error in our patch step", "Re-applied and verified the fix is in the file"],
                 ["v6", "<b>Clean run, both variants</b>", "—", "Submitted: LB 0.96103"]],
                widths=[2.2 * cm, 4.6 * cm, 5.6 * cm, 4.6 * cm]),
          p("Lesson kept for the next models: always catch errors into an output file on Kaggle, because the kernel log can come back empty."),
          p("7. Libraries used", H1),
          table([["Library", "Version", "Used for"],
                 ["pytabkit", "1.7.3 (pip on Kaggle)", "RealMLP_TD_Classifier: both variants and the og_realmlp teacher"],
                 ["torch", R["torch_version"], "Backend for RealMLP on the GPU"],
                 ["xgboost", "Kaggle image", "og_xgb teacher; Model 1 vectors reused"],
                 ["scikit-learn", "Kaggle image", "StratifiedKFold/KFold, LogisticRegression stack, roc_auc_score"],
                 ["pandas / numpy", "Kaggle image", "Features, target encoding, vectors"],
                 ["Kaggle CLI", "2.2.4", "Private dataset upload, kernel push, outputs download, submission"],
                 ["matplotlib / reportlab", "local", "Figures and this PDF"]],
                widths=[3.6 * cm, 3.6 * cm, 9.8 * cm]),
          p(f"Hardware: {R['gpu']} on Kaggle (T4 ×2 session). Total kernel runtime {R['total_seconds'] / 60:.0f} min.", SMALL),
          p("8. Next steps", H1)]
story += bullets(["<b>Final Model 3:</b> LightGBM + CatBoost on the same features. These are cheap to run and add tree-family diversity to the stack.",
                  "<b>More seeds of RealMLP-B</b> (a public study found seeds correlate at 0.997, so this is low priority).",
                  "<b>Hill-climbing / ridge stack</b> over all members, then pseudo-labelling of confident test rows (Deotte playbook).",
                  f"Target: the top-10 cutoff {LB['top10']:.5f}, {LB['top10'] - LB['s3']:.5f} away. The best public stack of 13 models reached CV 0.96146 / LB 0.96108."])
story += [p("Appendix: files", H1),
          table([["File", "Contents"], ["IMPLEMENTATION_PLAN.md", "Plan written before coding"], ["build_notebook.py", "Generates the notebook"],
                 ["Final_Model_2_RealMLP.ipynb", "The notebook run on Kaggle (v6)"], ["outputs/oof_*.npy, test_*.npy", "OOF/test vectors of RealMLP-A and B for future stacks"],
                 ["outputs/results_m2.json", "All run numbers"], ["outputs/Final_Model_2_stack_submission.csv", "Submitted file (LB 0.96103)"], ["make_report.py", "Builds this PDF"]],
                widths=[6.5 * cm, 10.5 * cm])]

SimpleDocTemplate(str(HERE / "Final_Model_2_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Final Model 2 Report", author="Mitansh kanani").build(story, onFirstPage=footer, onLaterPages=footer)
print("written")
