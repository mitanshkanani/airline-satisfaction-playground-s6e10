"""Builds Final_Model_3_Report.pdf from outputs/ (Kaggle run v1). Run: python make_report.py"""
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

# ================= Final Model 3 specific =================
HIST = pd.read_csv(HERE.parent / "leaderboard" / "history.csv")
LBS = pd.read_csv(sorted((HERE.parent / "leaderboard" / "snapshots").glob("*.csv"))[-1], encoding="utf-8-sig")
SC150 = float(LBS["Score"].sort_values(ascending=False).iloc[149])
rank_of = lambda s: int((LBS["Score"] > s).sum()) + 1
R = json.load(open(OUT / "results_m3.json"))
RES, ST, SP = R["results"], R["stacks"], pd.DataFrame(R["spearman"])
best = R["best_stack"]
W = ST[best]["weights"]
NEW = ["lgb_m3", "cat_m3", "xgb_bin4096", "xgb_d10", "xgb_tuned"]
OLD = ["xgb_m1", "realmlp_pub", "realmlp_fe"]
NAMES = {"xgb_m1": "XGBoost (Model 1)", "realmlp_pub": "RealMLP-A", "realmlp_fe": "RealMLP-B", "lgb_m3": "LightGBM", "cat_m3": "CatBoost",
         "xgb_bin4096": "XGB max_bin 4096", "xgb_d10": "XGB depth 10", "xgb_tuned": "XGB tuned (Optuna)"}
y = pd.read_csv(ROOT / "data/train.csv", usecols=["satisfaction"])["satisfaction"].astype(int).values
fid = np.load(ROOT / "final_models/model_1/outputs/fold_ids_m1.npy")
V = {n: np.load((ROOT / "final_models/model_1/outputs" if n == "xgb_m1" else ROOT / "final_models/model_2/outputs" if n.startswith("realmlp") else OUT) / f"oof_{n}.npy").astype(float) for n in OLD + NEW}
L = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def cv_stack(names):
    Z = np.column_stack([L(V[n]) for n in names]); cv = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Z, y):
        cv[b] = LogisticRegression(max_iter=2000).fit(Z[a], y[a]).decision_function(Z[b])
    return cv


cv_m2, cv_m3 = cv_stack(OLD), cv_stack(R["hill_climb_selection"])
folds2 = np.array([roc_auc_score(y[fid == k], cv_m2[fid == k]) for k in range(5)])
folds3 = np.array([roc_auc_score(y[fid == k], cv_m3[fid == k]) for k in range(5)])
diff = folds3 - folds2
AUC2, AUC3 = roc_auc_score(y, cv_m2), roc_auc_score(y, cv_m3)
LB = dict(m2=0.96103, m3=0.96102, rank_m2=247, teams_m2=883, rank_m3_alone=rank_of(0.96102), rank_team_now=249, teams_now=int(len(LBS)),
          top1=float(LBS["Score"].max()), top10=float(LBS["Score"].nlargest(10).min()))
# cumulative contribution of each new member on top of the Model 2 stack (CV AUC, adding one at a time)
add_one = {n: roc_auc_score(y, cv_stack(OLD + [n])) for n in NEW}

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def save(fig, name):
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    pth = FIG / name
    fig.savefig(pth, dpi=170)
    plt.close(fig)
    return pth


def fig_scores():
    names = OLD + NEW
    vals = [RES[n]["oof_auc"] for n in names]
    cols = [MUTED if n in OLD else C1 for n in names]
    fig, ax = plt.subplots(figsize=(8.6, 4))
    lo = min(vals) - 0.0003
    for i, (n, v, c) in enumerate(zip(names, vals, cols)):
        ax.bar(i, v - lo, bottom=lo, color=c, width=0.62, edgecolor=SURFACE, lw=2)
        ax.text(i, v + 0.00001, f"{v:.6f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(ST[best]["cv_auc"], color=C2, lw=1.2, ls="--")
    ax.text(len(names) - 0.5, ST[best]["cv_auc"] + 0.00001, f"stack {ST[best]['cv_auc']:.6f}", ha="right", va="bottom", fontsize=8, color=C2)
    ax.set_xticks(range(len(names)), [NAMES[n].replace(" (", "\n(").replace(" ", "\n", 1) if len(NAMES[n]) > 12 else NAMES[n] for n in names], fontsize=7.5)
    ax.set_ylim(lo, ST[best]["cv_auc"] + 0.00014)
    ax.set_ylabel("5-fold OOF ROC AUC")
    ax.set_title("Every member (grey = earlier models, blue = new in Model 3)", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "scores.png")


def fig_corr():
    names = OLD + NEW
    M = SP.loc[names, names].values
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(M, cmap="Blues", vmin=0.96, vmax=1.0)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.985 else INK)
    ax.set_xticks(range(len(names)), [NAMES[n].replace(" ", "\n", 1) for n in names], fontsize=7.5)
    ax.set_yticks(range(len(names)), [NAMES[n] for n in names], fontsize=7.5)
    ax.set_title("Spearman rank correlation of out-of-fold predictions", loc="left", fontsize=11)
    return save(fig, "corr.png")


def fig_weights():
    names = list(W)
    vals = [W[n] for n in names]
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    ax.barh(range(len(names)), vals, color=[MUTED if n in OLD else C1 for n in names], height=0.55, edgecolor=SURFACE, lw=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("logistic-regression weight on each member's logit")
    ax.set_title(f"Weights of the submitted stack ({best})", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    return save(fig, "weights.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    w = 0.38
    ax.bar(np.arange(5) - w / 2, folds2, w, color=MUTED, label="Model 2 stack (3 members)", edgecolor=SURFACE, lw=1)
    ax.bar(np.arange(5) + w / 2, folds3, w, color=C2, label="Model 3 stack (5 members)", edgecolor=SURFACE, lw=1)
    allv = np.r_[folds2, folds3]
    ax.set_ylim(allv.min() - 0.0004, allv.max() + 0.0005)
    ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
    ax.set_ylabel("validation AUC")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax.set_title("Per-fold AUC: the new stack is only marginally ahead", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "folds.png")


figs = dict(scores=fig_scores(), corr=fig_corr(), weights=fig_weights(), folds=fig_folds())
LBD = HERE.parent / "leaderboard"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor(INK), spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor(C1), spaceBefore=8, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=colors.HexColor(INK2))
BUL = ParagraphStyle("B", parent=P, leftIndent=12, bulletIndent=2)
p = lambda t, st=P: Paragraph(t, st)
bullets = lambda items: [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths=None, hl_rows=()):
    data = [[Paragraph(str(c), ParagraphStyle("t", parent=P, fontSize=8.1, leading=10.3, spaceAfter=0)) for c in r] for r in rows]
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 3 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


cvb = ST[best]["cv_auc"]
gap_m2, gap_m3 = LB["m2"] - 0.961428, LB["m3"] - cvb
noise = "about +/-0.0003"
sel = R["hill_climb_selection"]
dropped = [n for n in NEW if n not in sel]

story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 3 — Five Tree Models Added to the Stack", ParagraphStyle("T", parent=H1, fontSize=20, leading=25)),
         p("Model report · 2026-10-06 · team Mitansh kanani · trained on Kaggle (GPU for XGBoost/CatBoost/teachers, CPU for LightGBM)", SMALL),
         Spacer(1, 0.4 * cm), p("1. Executive summary", H1),
         table([["", "Final Model 2 (3 members)", "Final Model 3 (hill-climb, 5 members)", "Change"],
                ["5-fold CV AUC (stack)", "0.961428", f"<b>{cvb:.6f}</b>", f"<b>{cvb - 0.961428:+.6f}</b>"],
                ["Public leaderboard AUC", f"{LB['m2']:.5f}", f"<b>{LB['m3']:.5f}</b>", f"<b>{LB['m3'] - LB['m2']:+.5f}</b>"],
                ["LB minus CV", f"{gap_m2:+.5f}", f"{gap_m3:+.5f}", f"{gap_m3 - gap_m2:+.5f}"],
                ["Public rank when submitted", f"#{LB['rank_m2']} of {LB['teams_m2']}", f"#{LB['rank_m3_alone']} of {LB['teams_now']} (this score alone, on today's board)", f"{LB['rank_m3_alone'] - LB['rank_m2']:+d} places (worse)"],
                ["Our team's rank (best score)", f"#{LB['rank_m2']}", f"#{LB['rank_team_now']} of {LB['teams_now']} (Model 2's 0.96103 still counts)", f"{LB['rank_team_now'] - LB['rank_m2']:+d} (board grew by 6 teams)"]],
               widths=[3.6 * cm, 3.6 * cm, 6 * cm, 3.8 * cm]), Spacer(1, 6),
         p(f"<b>Outcome in one sentence: Model 3 did not improve the leaderboard.</b> Cross-validation rose by only {cvb - 0.961428:+.6f}, which is about a tenth of the usual "
           f"public-leaderboard noise ({noise}), and the public score came back at {LB['m3']:.5f}, one hundred-thousandth <i>below</i> Model 2's {LB['m2']:.5f}. "
           f"Our best score and therefore our team's best is still Model 2's; our rank slipped from #247 to #{LB['rank_team_now']} only because other teams "
           f"improved (the board grew from 883 to {LB['teams_now']} teams). We stayed far from the top-150 goal (score at rank 150 today: {SC150:.5f}; ours is {LB['m3']:.5f}).")]

story += bullets([f"<b>What we tried:</b> five more tree models (LightGBM, CatBoost, XGBoost with 4096 bins, XGBoost depth 10, an Optuna-tuned XGBoost) on exactly the same features, then a bigger stack.",
                  f"<b>What happened:</b> all five ran fine; each single model is about as good as Model 1 (CV {min(RES[n]['oof_auc'] for n in NEW):.6f} to {max(RES[n]['oof_auc'] for n in NEW):.6f}) but they are almost copies of it (Spearman 0.985 to 0.991 vs XGBoost).",
                  f"<b>Why it did not help:</b> same features + same family means the same mistakes. Section 7 gives the evidence."])

story += [PageBreak(), p("2. Why this model, in plain words", H1),
          p("Models 1 and 2 taught us three things. (1) Features matter more than models: the route-ID features (+0.0016 CV) and the original-data teacher (+0.0006) gave our big jump; "
            "hyper-parameter tuning gave about nothing. (2) A stack only gains when its members make <i>different</i> mistakes: XGBoost plus a neural network (RealMLP) gained +0.00032 CV; "
            "copies of one family barely gain. (3) Cross-validation is a trustworthy guide: public LB has been 0.0003 to 0.0004 below CV every time and the order always matched."),
          p("The best public notebooks stack 13 models, four of them XGBoost, plus LightGBM and CatBoost. Model 3 copied that idea cheaply: add tree-family members, no new neural networks "
            "(they cost the most to debug), and let a logistic regression and a hill-climbing search choose the weights. The hypothesis was that LightGBM and CatBoost "
            "(different tree-growing rules) and an XGBoost with very fine bins would see the data differently enough to add 0.0003 to 0.0005 CV. <b>The hypothesis was only weakly confirmed in CV and not at all on the public board.</b>"),
          p("3. The members", H1)]
rows = [["Member", "Library / key settings", "Why", "CV AUC", "fold sd", "time", "Spearman vs XGB-M1"]]
desc = {"xgb_m1": ("XGBoost, depth 8, lr 0.02", "Model 1 baseline"), "realmlp_pub": ("RealMLP, public recipe, 3 epochs", "neural diversity"),
        "realmlp_fe": ("RealMLP + our features + teacher logits, 6 epochs", "best neural member"),
        "lgb_m3": ("LightGBM CPU, 127 leaves, lr 0.02", "leaf-wise trees"), "cat_m3": ("CatBoost GPU, depth 8, lr 0.05", "symmetric trees + categorical stats"),
        "xgb_bin4096": ("XGBoost max_bin 4096", "split on single routes / ages"), "xgb_d10": ("XGBoost depth 10, mcw 20", "deeper interactions"),
        "xgb_tuned": ("XGBoost depth 9, mcw 55, subsample .92, colsample_bynode .5, lambda 3.55, gamma .26", "public Optuna result")}
for n in OLD + NEW:
    r = RES[n]
    rows.append([NAMES[n], desc[n][0], desc[n][1], f"{r['oof_auc']:.6f}", f"{r['fold_auc_std']:.5f}" if "fold_auc_std" in r else "-",
                 f"{r['seconds'] / 60:.1f} min" if r.get("seconds") else "earlier run", f"{SP.loc['xgb_m1', n]:.4f}"])
story += [table(rows, widths=[2.8 * cm, 5.2 * cm, 3.1 * cm, 1.7 * cm, 1.4 * cm, 1.6 * cm, 1.5 * cm], hl_rows=range(4, 9)),
          Spacer(1, 4), p("No member failed (no <font face='Courier'>error_*.txt</font> files). All tree members use the same features as Model 1 plus both original-data teachers "
                          "(og_xgb, og_realmlp), the route profile, value counts and per-fold nested target encoding; early stopping on the validation fold (400 rounds)."),
          img(figs["scores"], 16.5),
          p("4. Libraries used", H1),
          p(f"LightGBM {R['versions']['lightgbm']}, CatBoost {R['versions']['catboost']}, XGBoost {R['versions']['xgboost']}, pytabkit (RealMLP; the teacher only in this run), "
            f"scikit-learn {R['versions']['sklearn']} (logistic-regression stacker, StratifiedKFold, ROC AUC), pandas {R['versions']['pandas']}, numpy {R['versions']['numpy']}, "
            f"PyTorch {R['versions']['torch']}; Kaggle CLI for pushing the notebook, downloading outputs and submitting; matplotlib and reportlab for this report.")]

story += [PageBreak(), p("5. Stacking", H1),
          p("Each member's out-of-fold probability is turned into a logit; a logistic regression combines them. Its score is itself cross-validated "
            "(StratifiedKFold seed 7), so it is not optimistic. Three stackers were compared:"),
          table([["Stacker", "What it does", "CV AUC"]] + [[k, {"lr_all": "all 8 members, C=1", "lr_all_C0.05": "all 8 members, C=0.05 (stronger regularisation)",
                                                             "hill_climb": "greedy forward selection: " + " → ".join(NAMES[n] for n in sel)}[k], f"{v['cv_auc']:.6f}"] for k, v in ST.items()],
                widths=[3 * cm, 11 * cm, 2.5 * cm], hl_rows=[3]),
          Spacer(1, 4),
          p(f"All three land within 0.000001 of each other, so the stacker choice does not matter: the information in the members is simply what it is. "
            f"The hill-climbing search kept {len(sel)} of 8 members and <b>left out {', '.join(NAMES[n] for n in dropped)}</b> because they add nothing the others do not already provide."),
          img(figs["weights"], 15.5),
          p("The two RealMLPs and XGBoost-M1 carry about 70% of the weight (their predictions differ most from the other trees); the tuned XGBoost and CatBoost share the rest."),
          p("5.1 Correlation between members", H2), img(figs["corr"], 12.5),
          p("Tree members correlate with XGBoost-M1 at 0.985 to 0.991; RealMLP-A at 0.970 and RealMLP-B at 0.979. That is why the neural nets were worth +0.0003 and the tree members only about +0.00003.")]

story += [PageBreak(), p("6. Results in detail", H1),
          table([["Added to the Model 2 stack (XGB-M1 + RealMLP-A + RealMLP-B)", "stack CV AUC", "gain vs 0.961428"]] +
                [[f"+ {NAMES[n]}", f"{add_one[n]:.6f}", f"{add_one[n] - AUC2:+.6f}"] for n in NEW] +
                [[f"+ all five (hill-climb picks {len(sel)} members)", f"{cvb:.6f}", f"{cvb - AUC2:+.6f}"]],
                widths=[10 * cm, 3.2 * cm, 3.2 * cm]),
          Spacer(1, 4),
          p(f"Each new tree member on its own lifts the stack by at most {max(add_one.values()) - AUC2:+.6f}. Together they lift it by {cvb - AUC2:+.6f}. "
            f"(The first row of numbers uses the same cross-validated stacker, recomputed locally from the saved vectors: Model 2 stack = {AUC2:.6f}.)"),
          KeepTogether([p("6.1 Per fold", H2), img(figs["folds"], 16),
                        table([["fold"] + [str(i) for i in range(5)] + ["mean"], ["Model 2 stack"] + [f"{v:.6f}" for v in folds2] + [f"{folds2.mean():.6f}"],
                               ["Model 3 stack"] + [f"{v:.6f}" for v in folds3] + [f"{folds3.mean():.6f}"], ["difference"] + [f"{v:+.6f}" for v in diff] + [f"{diff.mean():+.6f}"]],
                              widths=[3 * cm] + [2.2 * cm] * 6)]),
          p(f"The new stack is ahead in {int((diff > 0).sum())} of 5 folds, by {diff.mean():+.6f} on average (difference standard deviation {diff.std():.6f}). "
            f"So the CV gain is <b>consistent but tiny</b>: real on our 630,000 training rows, but about 0.00003, ten times smaller than the sampling noise of the public leaderboard (which scores only part of the test set). "
            f"A gain that size cannot show up reliably on the public board.")]

story += [PageBreak(), p("7. Submission and leaderboard", H1),
          table([["", "CV AUC", "Public AUC", "LB − CV", "Rank (own score, today's board)"],
                 ["Final Model 1", "0.961107", "0.96084", "-0.00027", f"#{rank_of(0.96084)}"], ["Final Model 2 (stack)", "0.961428", "0.96103", f"{gap_m2:+.5f}", f"#{rank_of(0.96103)}"],
                 ["<b>Final Model 3 (hill-climb)</b>", f"<b>{cvb:.6f}</b>", f"<b>{LB['m3']:.5f}</b>", f"<b>{gap_m3:+.5f}</b>", f"<b>#{LB['rank_m3_alone']}</b>"]],
                widths=[4.5 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 4.4 * cm]),
          Spacer(1, 4),
          p(f"Submitted: <font face='Courier'>Final_Model_3_stack_submission.csv</font> (hill-climb stack), submission message “Final Model 3 | hill_climb stack of 5 members | CV {cvb:.6f}”. "
            f"One submission used for Model 3 (the other two stackers have CV within 0.000001 and the same members, so submitting them would only waste a slot). "
            f"Today's top: #1 {LB['top1']:.5f}, top-10 cutoff {LB['top10']:.5f}, score needed for rank 150: {SC150:.5f}."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("8. Rank change and why", H1),
          p(f"<b>Our rank went down, from #247 of 883 to #{LB['rank_team_now']} of {LB['teams_now']}, and our best public score did not move "
            f"(0.96103 stays our best; Model 3 scored 0.96102).</b> Taken together, the evidence says the new members brought no new information:"),
          ] + bullets([
              f"<b>The CV gain was tiny.</b> {cvb - 0.961428:+.6f} is roughly one tenth of the public-LB noise ({noise}); the public board uses only part of the test rows, and 0.00001 corresponds to a handful of rows' ordering.",
              f"<b>The new members are copies.</b> Spearman vs XGBoost-M1: " + ", ".join(f"{NAMES[n]} {SP.loc['xgb_m1', n]:.3f}" for n in NEW) +
              f". The neural nets that did help are at {SP.loc['xgb_m1', 'realmlp_pub']:.3f} / {SP.loc['xgb_m1', 'realmlp_fe']:.3f}. Same features, same split rules, same mistakes.",
              f"<b>The stack could not use them.</b> Hill climbing dropped {', '.join(NAMES[n] for n in dropped)}; the three stackers are within 0.000001 of each other, which means the extra members add almost nothing beyond CatBoost and the tuned XGBoost.",
              f"<b>LB − CV drifted slightly further from zero</b>: {gap_m2:+.5f} for Model 2, {gap_m3:+.5f} for Model 3. The usual band is -0.0003 to -0.0004; the difference of {gap_m3 - gap_m2:+.5f} is small and consistent with noise, "
              f"but it matches the picture of a CV gain that does not transfer.",
              f"<b>Other teams moved, we did not.</b> The leaderboard grew from 883 to {LB['teams_now']} teams, and {LB['rank_team_now'] - LB['rank_m2']} more teams now sit above 0.96103. That alone explains the rank drop; none of it is caused by a worse model.",
              f"<b>The goal needs a different kind of improvement.</b> Rank 150 needs {SC150:.5f}, which is {SC150 - 0.96103:.5f} above us: roughly 10 times what any tree-member stack has delivered."])

story += [p("9. What went wrong, and the lesson", H1),
          table([["Problem", "Evidence", "Lesson / fix"],
                 ["We added models from the same family", f"Spearman 0.985–0.991 vs XGB-M1; CV gain {cvb - 0.961428:+.6f}", "Do not add more GBDT variants on identical features. Diversity has to come from new <b>information</b> (features, data) or a different learner."],
                 ["Hyper-parameter variants (bins, depth, Optuna) do not change what the model sees", "xgb_bin4096, xgb_d10 get small weights (0.03) in the all-member stack; dropped by hill climbing", "Tuning ≈ 0 again, as in Model 1. Stop tuning."],
                 ["The public board is noisy", "LB − CV changes by 0.00004 between two near-identical stacks", "Never judge a change below ±0.0003 on the public LB; use CV and only submit when CV gain is ≥ 0.0003."],
                 ["The goal was mis-estimated in the plan", f"the plan said 'LB 0.96115 = top 150'; in fact 0.96115 is only rank ~222 and rank 150 needs {SC150:.5f}", "Re-set the target: top 150 needs about +0.0004 over Model 2, not +0.0001. This is a feature/data problem, not a stacking problem."],
                 ["Execution", "all 5 members ran first try; no errors", "The error-capture pattern worked; the notebook and pipeline are reusable."]],
                widths=[4.4 * cm, 5.2 * cm, 7 * cm]),
          p("10. Next steps (Model 4)", H1)] + bullets([
              "<b>New information, not new models:</b> the nearest-original-row label as a feature (Deotte's KDTree 'snap' trick) and similar original-data neighbours: the original dataset was our biggest single gain (+0.0006) and we use it only through two models' predictions.",
              "<b>Pseudo-labelling:</b> add test rows the stack is more than 99.5% sure about and retrain the best XGBoost and RealMLP-B.",
              "<b>More RealMLP-B seeds</b> (cheap now that it works): the neural family is the one that diversified the stack.",
              "<b>Do not spend more submissions on tree-member stacks</b>: we have 0.96103 and each such stack is worth about ±0.00001."])
story += [p("Appendix: files", H1),
          p("final_models/model_3/: IMPLEMENTATION_PLAN.md, build_notebook.py, Final_Model_3_GBDT_Stack.ipynb, kaggle_push/, outputs/ (OOF and test vectors of the 5 new members, results_m3.json, three stack submissions, "
            "og_features.npy), make_report.py, report_figures/. Kaggle kernel: mitanshkanani/s6e10-final-model-3-gbdt-stack (v1). Leaderboard charts: final_models/leaderboard/rank_over_time.svg and submissions_scores.svg.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_3_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 3 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written", HERE / "Final_Model_3_Report.pdf")
