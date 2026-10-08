"""Builds Final_Model_4_Report.pdf from outputs/ (Kaggle run v1). Run: python make_report.py"""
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


# ================= Final Model 4 specific =================
import json
R = json.load(open(OUT / "results_m4.json"))
ST, SRC, SING, CORR = R["stacks"], R["sources"], R["single_auc"], R["corr_to_our_xgb"]
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
LBS = pd.read_csv(sorted((LBD / "snapshots").glob("*.csv"))[-1], encoding="utf-8-sig")
rank_of = lambda s: int((LBS["Score"] > s).sum()) + 1
srt = LBS["Score"].sort_values(ascending=False).values
CUT = {n: float(srt[n - 1]) for n in (1, 10, 29, 50, 100, 150)}
MAIN, EXP = "C2_gp48_ours8_ba_C0.05", "D_all_plus_najiama_C1.0"
LB = dict(m2=0.96103, m4=0.96169, m4c=0.96167)
cv_main, cv_exp = ST[MAIN]["cv"], ST[EXP]["cv"]
G = {g: [k for k in SRC if SRC[k] == g] for g in ("ours", "goodpjw2008", "busyaprime", "najiama")}
W = ST[MAIN]["weights"]
gw = {g: sum(W[k] for k in G[g] if k in W) for g in ("ours", "goodpjw2008", "busyaprime")}
gabs = {g: sum(abs(W[k]) for k in G[g] if k in W) for g in ("ours", "goodpjw2008", "busyaprime")}
fB, fC = np.array(ST["B_gp48_C1.0"]["folds"]), np.array(ST["C_gp48_ours8_C1.0"]["folds"])
fM = np.array(ST[MAIN]["folds"])
GROUPNAME = {"ours": "ours (Models 1-3)", "goodpjw2008": "goodpjw2008", "busyaprime": "busyaprime", "najiama": "najiama (blends)"}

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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 4 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()




def fig_stacks():
    items = [("A\nours 8", "A_ours8_C1.0", MUTED), ("B\ngoodpjw 48", "B_gp48_C1.0", C1), ("C\n48 + ours 8", "C_gp48_ours8_C0.05", C1),
             ("C2\n+ busyaprime 5\n(submitted)", MAIN, C2), ("D\n+ najiama 3", EXP, C3)]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    vals = [ST[k]["cv"] for _, k, _ in items]
    lo = min(vals) - 0.0001
    for i, ((n, k, c), v) in enumerate(zip(items, vals)):
        ax.bar(i, v - lo, bottom=lo, color=c, width=0.6, edgecolor=SURFACE, lw=2)
        ax.text(i, v + 0.000004, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.961462, color=INK2, lw=1, ls="--")
    ax.text(4.45, 0.961462 + 0.000004, "Model 3: 0.961462", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(items)), [n for n, _, _ in items], fontsize=8)
    ax.set_ylim(lo, max(vals) + 0.00004)
    ax.set_ylabel("5-fold CV AUC of the stack")
    ax.set_title("Stack CV by member set (Model 4 submits C2)", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "stacks.png")


def fig_corr():
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for i, g in enumerate(("ours", "goodpjw2008", "busyaprime", "najiama")):
        v = [CORR[k] for k in G[g] if k != "our_xgb_m1"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=14, color=[C1, C2, C3, MUTED][i], alpha=.8, lw=0)
    ax.set_xticks(range(4), [GROUPNAME[g] for g in ("ours", "goodpjw2008", "busyaprime", "najiama")], fontsize=8)
    ax.set_ylabel("Spearman vs our XGBoost (M1)")
    ax.set_title("How different each member is from what we already had", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "corr.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    w = 0.38
    ax.bar(np.arange(5) - w / 2, fB, w, color=MUTED, label="goodpjw2008's 48 alone", edgecolor=SURFACE, lw=1)
    ax.bar(np.arange(5) + w / 2, fM, w, color=C2, label="submitted stack (64 members)", edgecolor=SURFACE, lw=1)
    allv = np.r_[fB, fM]
    ax.set_ylim(allv.min() - 0.0003, allv.max() + 0.0004)
    ax.set_xticks(range(5), [f"fold {i}" for i in range(5)])
    ax.set_ylabel("validation AUC")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax.set_title("Per-fold AUC", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    return save(fig, "folds.png")


figs = dict(stacks=fig_stacks(), corr=fig_corr(), folds=fig_folds())
r_m4, r_m4c = rank_of(LB["m4"]), rank_of(LB["m4c"])
rank_before, teams_before = 249, 889
rank_now_team, teams_now = int(HIST["our_rank"].iloc[-1]), int(HIST["teams"].iloc[-1])
gapM, gapE = LB["m4"] - cv_main, LB["m4c"] - cv_exp
own_gain = ST["C_gp48_ours8_C1.0"]["cv"] - ST["B_gp48_C1.0"]["cv"]

story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 4 — A 64-Member Stack Built on Public Members", ParagraphStyle("T", parent=H1, fontSize=20, leading=25)),
         p("Model report · 2026-10-06 · team Mitansh kanani · CPU-only Kaggle notebook (no model trained in this run)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "Best before (Model 2)", "Model 4 (submitted stack C2)", "Change"],
                ["5-fold CV AUC (stack)", "0.961428", f"<b>{cv_main:.6f}</b>", f"<b>{cv_main - 0.961428:+.6f}</b>"],
                ["Public leaderboard AUC", f"{LB['m2']:.5f}", f"<b>{LB['m4']:.5f}</b>", f"<b>{LB['m4'] - LB['m2']:+.5f}</b>"],
                ["LB minus CV", "-0.00040", f"{gapM:+.5f}", f"{gapM + 0.0004:+.5f}"],
                ["Our team's public rank", f"#{rank_before} of {teams_before}", f"<b>#{rank_now_team} of {teams_now}</b>", f"<b>{rank_before - rank_now_team} places up</b>"],
                ["Gap to top-100 cutoff", f"{CUT[100] - LB['m2']:.5f} below", f"{LB['m4'] - CUT[100]:+.5f} (inside the top 100)", ""]],
               widths=[3.8 * cm, 3.6 * cm, 5.4 * cm, 3.6 * cm]), Spacer(1, 6),
         p(f"<b>Our rank went up from #{rank_before} to #{rank_now_team} (of {teams_now}), a jump of {rank_before - rank_now_team} places, and the goal of the top 100 was reached.</b> "
           f"The public score rose from 0.96103 to <b>0.96169</b> (+0.00066), a clear step after Model 3's no-gain result. The reason is not a better model of ours: it is "
           f"<b>information we did not have</b>. The new stack uses {len(G['goodpjw2008'])} public members from goodpjw2008 and {len(G['busyaprime'])} from busyaprime. "
           f"Our own 8 members, put on top of goodpjw2008's 48, add {own_gain:+.6f} CV, which is nothing (section 5). "
           f"Almost all of the gain is therefore other people's work, credited in section 3; our contribution was finding it, validating it on our own folds, and stacking it correctly.")]

story += [p("2. Why this model", H1),
          p("Model 3 proved that more tree models on the same features do nothing (+0.00003 CV, LB 0.96102). Rank 100 needed LB 0.96160, which was 0.00057 above us, and no "
            "tuning or extra GBDT could close that. The leaders had members built on ideas we did not use: <b>auxiliary-task features</b> (predict each rating from the other 20 columns, then use "
            "the expected value and the likelihood of the real value as features), a second <b>feature view</b>, DeepFM, and foundation models (<b>TabPFN-3.5</b>, <b>TabICL</b>) that read the labelled rows as context "
            "with route declared categorical. Re-building these ourselves would take many GPU hours; but goodpjw2008 and busyaprime <i>published</i> every member's out-of-fold and test predictions "
            "for exactly this purpose, on <b>the same folds we use</b> (StratifiedKFold 5, seed 42). Stacking them with ours is cheap, legitimate and testable."),
          p("<b>Checks that keep this honest.</b> (a) goodpjw2008's 48 alone re-score at CV " + f"{ST['B_gp48_C1.0']['cv']:.6f}" + " on our labels and folds (they report 0.96193), so the files are what they claim. "
            "(b) The stack's CV is cross-validated on our folds, so each row is scored by a logistic regression that never saw its label. (c) Our 8 members alone give " + f"{ST['A_ours8_C1.0']['cv']:.6f}" + ", matching Model 3.")]

story += [p("3. Credits: whose work is in this score", H1),
          table([["Source", "What we used", "Members", "Link / licence"],
                 ["goodpjw2008", "<i>S6E10 | TabPFN + Route Categories | LB 0.96160</i>: out-of-fold and test predictions of the whole stack (XGB, LGB, CatBoost, RealMLP, DeepFM, GLM-margin, TabPFN-3.5, TabICL)", "48", "kaggle.com/code/goodpjw2008/s6e10-tabpfn-route-categories-lb-0-96160 · Apache 2.0"],
                 ["busyaprime", "<i>S6E10 | Route or distance? Both | LB 0.96169</i>: its 5 own members (LightGBM x2, CatBoost, XGBoost, RealMLP; folds with seed 33)", "5", "kaggle.com/code/busyaprime/s6e10-route-or-distance-both-lb-0-96169"],
                 ["najiama", "dataset s6e10-oof: 3 blends (experiment only)", "3", "kaggle.com/datasets/najiama/s6e10-oof"],
                 ["teejmahal20", "the original dataset behind all route-ID and teacher features", "-", "Airline Passenger Satisfaction"],
                 ["Ours", "XGBoost, RealMLP-A, RealMLP-B, LightGBM, CatBoost, 3 XGBoost variants (Models 1-3)", "8", "this project"]],
                widths=[2.4 * cm, 7.3 * cm, 1.4 * cm, 5.3 * cm]), Spacer(1, 4),
          p(f"In the submitted stack's weights the groups carry: goodpjw2008 {gw['goodpjw2008']:+.2f}, busyaprime {gw['busyaprime']:+.2f}, <b>ours {gw['ours']:+.2f}</b> (sum of logistic-regression coefficients). "
            "The stack mostly ignores our members, because the public ones already contain the same information and more.")]

story += [PageBreak(), p("4. The members", H1),
          table([["Group", "n", "best single CV", "median single CV", "Spearman vs our XGBoost (min / mean / max)"]] +
                [[GROUPNAME[g], len(G[g]), f"{max(SING[k] for k in G[g]):.6f}", f"{np.median([SING[k] for k in G[g]]):.6f}",
                  "{:.3f} / {:.3f} / {:.3f}".format(*(lambda v: (min(v), np.mean(v), max(v)))([CORR[k] for k in G[g] if k != 'our_xgb_m1']))] for g in G],
                widths=[3.6 * cm, 1 * cm, 3 * cm, 3.2 * cm, 5.6 * cm]), Spacer(1, 4),
          p("Single members are about as good as ours (best single public member: goodpjw2008's RealMLP on view B with auxiliary features, CV 0.961345 versus our best 0.961147). "
            "What matters is diversity: the public set contains TabPFN and TabICL members, DeepFM and GLM-margin models that correlate at as low as 0.917 with our XGBoost; ours sit at 0.97-0.99. "
            "najiama's blends already score 0.9619 on their own because they are blends of many models, so they are not single members."),
          img(figs["corr"], 15.5),
          p("The largest weights in the submitted stack: " + ", ".join(f"{k} ({v:+.3f})" for k, v in sorted(W.items(), key=lambda x: -abs(x[1]))[:6]) +
            ". Negative weights on near-duplicate RealMLPs are normal for a logistic-regression stack: they subtract the part that two members share."),
          p("5. Stacking results", H1),
          table([["Stack", "Members", "C", "CV AUC", "vs Model 3 (0.961462)"]] +
                [[k.split("_C")[0], {"A": "ours 8", "B": "goodpjw2008 48", "C_": "goodpjw 48 + ours 8", "C2": "+ busyaprime 5", "D": "+ najiama 3"}[("C2" if k.startswith("C2") else "C_" if k.startswith("C_") else k[0])],
                  k.split("_C")[-1], f"{v['cv']:.6f}", f"{v['cv'] - 0.961462:+.6f}"] for k, v in ST.items()],
                widths=[4.6 * cm, 4.2 * cm, 1.4 * cm, 2.5 * cm, 3.8 * cm], hl_rows=[list(ST).index(MAIN) + 1]),
          Spacer(1, 4), img(figs["stacks"], 15.5),
          p(f"<b>Our 8 members add {own_gain:+.6f} on top of goodpjw2008's 48</b> (stack C versus B at C=1; ahead in {int((fC > fB).sum())} of 5 folds): nothing. "
            f"<b>busyaprime's 5 add {ST['C2_gp48_ours8_ba_C1.0']['cv'] - ST['C_gp48_ours8_C1.0']['cv']:+.6f}</b>, the only real gain from adding members, and it comes almost entirely from their RealMLP "
            f"(single largest weight, {W.get('ba_realmlp', 0):+.3f}), the family that diversifies a stack most. Stronger regularisation (C=0.05) changes the CV by about 0.000003 only.")]

story += [PageBreak(), p("5.1 Per fold", H2), img(figs["folds"], 15.5),
          table([["fold"] + [str(i) for i in range(5)] + ["mean"], ["goodpjw 48 alone"] + [f"{v:.6f}" for v in fB] + [f"{fB.mean():.6f}"],
                 ["submitted stack"] + [f"{v:.6f}" for v in fM] + [f"{fM.mean():.6f}"], ["difference"] + [f"{v:+.6f}" for v in fM - fB] + [f"{(fM - fB).mean():+.6f}"]],
                widths=[3.4 * cm] + [2.1 * cm] * 6),
          p(f"The submitted stack is ahead of goodpjw2008's 48 in {int((fM > fB).sum())} of 5 folds by {(fM - fB).mean():+.6f} on average: small but consistent."),
          p("6. Submissions and leaderboard", H1),
          table([["Submission", "Stack", "CV", "Public LB", "LB − CV", "Rank (own score, board at 13:52 UTC)"],
                 ["Final Model 4", "C2, C=0.05 (64 members)", f"{cv_main:.6f}", f"<b>{LB['m4']:.5f}</b>", f"{gapM:+.5f}", f"<b>#{r_m4}</b>"],
                 ["Final Model 4c", "D, + najiama blends", f"{cv_exp:.6f}", f"{LB['m4c']:.5f}", f"{gapE:+.5f}", f"#{r_m4c}"]],
                widths=[2.8 * cm, 4 * cm, 2 * cm, 2 * cm, 1.8 * cm, 3.8 * cm]), Spacer(1, 4),
          p(f"Two submissions used (of the 4 allowed). The planned second submission (C2 versus C) was skipped because the best C stack <i>was</i> C2. The experiment with najiama's blends "
            f"(CV {cv_exp:.6f}, +0.000005 over C2) scored {LB['m4c']:.5f}, 0.00002 <i>below</i> C2: inside the public board's noise, but there is no evidence it helps and its blends' out-of-fold scores may be "
            f"optimistic, so we stopped there. Board on the snapshot: #1 {CUT[1]:.5f}, #10 {CUT[10]:.5f}, #29 {CUT[29]:.5f}, #50 {CUT[50]:.5f}, #100 {CUT[100]:.5f}, #150 {CUT[150]:.5f}."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("7. Rank change and why", H1),
          p(f"<b>Rank improved from #{rank_before} / {teams_before} to #{rank_now_team} / {teams_now}, +{rank_before - rank_now_team} places, and the public score rose by {LB['m4'] - LB['m2']:+.5f}.</b> Why:")] + bullets([
              f"<b>The CV gain was real and large this time.</b> CV rose from 0.961428 to {cv_main:.6f} ({cv_main - 0.961428:+.6f}), about 17 times the Model 3 gain, and the public board followed ({LB['m4'] - LB['m2']:+.5f}). "
              f"LB − CV = {gapM:+.5f}, inside the usual -0.0003 to -0.0004 band, so the CV gain transferred and the stack is not overfitted to our folds.",
              "<b>The members carry new information.</b> Auxiliary-task features and a second feature view give members that correlate at 0.92-0.98 with our XGBoost instead of 0.99, and the foundation models (TabPFN, TabICL) learn from the data in a completely different way. Model 3's members were all copies of Model 1.",
              f"<b>Other teams did not explain our movement.</b> The board grew from {teams_before} to {teams_now} teams, but our score moved far more than that could explain: a score of 0.96103 would now rank #{rank_of(0.96103)}.",
              f"<b>Caveat: it is not our own modelling.</b> Our 8 members contribute {own_gain:+.6f}. Many teams have access to the same public members, and the top-100 spread is only {CUT[29] - CUT[100]:.5f} wide (#29 to #100), so a few thousandths of a point decide positions here. "
              "The public board uses about 20% of the test rows; its noise between two different stacks is about ±0.0001-0.0002, so the order inside the top 100 is partly luck and will reshuffle on the private 80%."])

story += [p("8. What went wrong and what we learned", H1),
          table([["Item", "Evidence", "Lesson"],
                 ["Model 3 wasted a run on same-family members", "+0.00003 CV, LB 0.96102", "Spend effort on <b>new information</b> (features, foundation models), not on more GBDTs."],
                 ["Our own members add nothing to the public set", f"C − B = {own_gain:+.6f}", "To differ from the field we have to build something new (Model 5 ideas below), not re-stack what everybody has."],
                 ["The plan's rank-150 target was wrong (0.96115)", "rank 150 needs 0.9614; 0.96115 is rank ~220", "Always read the target from the live leaderboard (done in Model 3's report)."],
                 ["Public noise", f"C2 vs D differ by 0.00002 on LB while CV differs by 0.000005", "Judge a change below ±0.0002 by CV, not by the public LB; choose final submissions by CV."],
                 ["Execution", "kernel ran first time (about "+f"{R['seconds']/60:.0f}"+" min, CPU), all sanity checks passed, no error files", "Loading shared members with <i>glob</i> + id alignment + a length/NaN assertion worked; busyaprime's .npz keys paired automatically."]],
                widths=[4.6 * cm, 5 * cm, 7 * cm]),
          p("9. Next steps (Model 5)", H1)] + bullets([
              "<b>Build the missing information ourselves</b> so that our members are no longer copies of public ones: auxiliary-task features (predict each rating and Class from the other 20 columns; use expected value and the probability of the true value), then give them to a RealMLP, the family that diversified this stack most.",
              "<b>TabPFN-3.5 with Flight Distance declared categorical</b> (goodpjw2008's best single new member): a GPU run of about 1-2 hours, but a different learner.",
              "<b>Final-submission choice:</b> pick the final 2 by CV, not public rank (the public board is 20% of the test set).",
              "Use the remaining submissions today only for a stack with a CV clearly above 0.96199 (a gain of at least 0.0001)."]
          ) + [p("Appendix: files", H1),
               p("final_models/model_4/: IMPLEMENTATION_PLAN.md, build_notebook.py, Final_Model_4_MegaStack.ipynb, kaggle_push/, outputs/ (results_m4.json, all stack submissions, sub_*.csv, stack_oof_best.npy), make_report.py. "
                 "Kaggle kernel: mitanshkanani/s6e10-final-model-4-megastack. Inputs: our dataset s6e10-final-model-outputs (16 member vectors + folds), najiama/s6e10-oof, and the outputs of the two public kernels.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_4_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 4 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written")
