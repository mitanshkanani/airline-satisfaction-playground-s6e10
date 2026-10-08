"""Builds Final_Model_5_Report.pdf. Run: python make_report.py"""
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 5 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()





# ================= Final Model 5 specific (data) =================
import json
RA = json.load(open(HERE / "stage_a/outputs/results_m5a.json"))
RB = json.load(open(HERE / "stage_b/outputs/results_m5b.json"))
RC = json.load(open(HERE / "stage_c/outputs/results_m5c.json"))
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
LBS = pd.read_csv(sorted((LBD / "snapshots").glob("*.csv"))[-1], encoding="utf-8-sig")
rank_of = lambda s: int((LBS["Score"] > s).sum()) + 1
srt = LBS["Score"].sort_values(ascending=False).values
CUT = {n: float(srt[n - 1]) for n in (1, 10, 29, 50, 100)}
BASE_CV, BASE_LB = 0.961990, 0.96169
SUBS = [("Final Model 5", "C_clean", 0.96168), ("Final Model 5pl", "C_pl", 0.96165)]
ST5 = RC["stacks"]
teams_now, rank_now_team, rank_before, teams_before = int(HIST["teams"].iloc[-1]), int(HIST["our_rank"].iloc[-1]), 29, 920
NAMEB = {"xgb_pl": "XGB tuned + pseudo-labels (B1)", "realmlp_pl": "RealMLP-B + pseudo-labels (B1)", "xgb_tuned_f33": "XGB tuned, folds seed 33 (B2)",
         "realmlp_fe_f33": "RealMLP-B, folds seed 33 (B2)", "realmlp_fe_f2026": "RealMLP-B, folds seed 2026 (B2)"}
PS = RB["pseudo"]

# ---- figures ----
def fig_stackers():
    items = [(k.replace("blend_", "blend\n").replace("_lgb_l2_", "+lgb ").replace("lr_global", "LR").replace("lr_segment", "LR-seg"), v["cv"]) for k, v in RA["results"].items()]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    lo = min(v for _, v in items) - 0.00003
    for i, (n, v) in enumerate(items):
        ax.bar(i, v - lo, bottom=lo, color=C2 if n == "LR" else C1, width=0.62, edgecolor=SURFACE, lw=2)
        ax.text(i, v + 0.000002, f"{v:.6f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(items)), [n for n, _ in items], fontsize=6.5)
    ax.set_ylim(lo, max(v for _, v in items) + 0.00003)
    ax.set_ylabel("stack CV AUC")
    ax.set_title("Stage A: better stackers on the same 64 members (orange = Model 4's)", loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    return save(fig, "stackers.png")

def fig_members():
    names = list(RB["results"])
    vals = [RB["results"][n]["oof_auc"] for n in names]
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    lo = min(vals) - 0.0002
    for i, (n, v) in enumerate(zip(names, vals)):
        ax.bar(i, v - lo, bottom=lo, color=C2 if RB["results"][n]["pseudo"] else C1, width=0.6, edgecolor=SURFACE, lw=2)
        ax.text(i, v + 0.00002, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.96113, color=INK2, lw=1, ls="--"); ax.text(len(names) - 0.5, 0.96113 + 0.00002, "RealMLP-B, Model 2: 0.96113", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(len(names)), [n.replace("_", "\n", 1) for n in names], fontsize=8)
    ax.set_ylim(lo, max(vals) + 0.00015)
    ax.set_ylabel("5-fold OOF AUC")
    ax.set_title("Stage B members (orange = trained with pseudo-labels)", loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    return save(fig, "members.png")

def fig_cvlb():
    rows = [("Model 2", 0.961428, 0.96103), ("Model 3", 0.961462, 0.96102), ("Model 4", 0.961990, 0.96169),
            ("Model 5 clean", ST5["C_clean"]["cv"], 0.96168), ("Model 5 pseudo-label", ST5["C_pl"]["cv"], 0.96165)]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    gap = [lb - cv for _, cv, lb in rows]
    ax.axhspan(-0.0004, -0.0003, color=C3, alpha=0.18, lw=0)
    ax.text(-0.4, -0.00035, "usual band -0.0003 to -0.0004", fontsize=8, color=INK2, va="center")
    ax.bar(range(len(rows)), gap, color=[MUTED, MUTED, MUTED, C1, C2], width=0.55, edgecolor=SURFACE, lw=2)
    for i, g in enumerate(gap):
        ax.text(i, g - 0.00002, f"{g:+.5f}", ha="center", va="top", fontsize=8)
    ax.set_xticks(range(len(rows)), [n for n, _, _ in rows], fontsize=8)
    ax.set_ylim(min(gap) - 0.0002, 0.00003)
    ax.set_ylabel("public LB minus CV")
    ax.set_title("The pseudo-label stack's CV did not transfer to the leaderboard", loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    return save(fig, "cvlb.png")

figs = dict(stackers=fig_stackers(), members=fig_members(), cvlb=fig_cvlb())
cvC, cvP = ST5["C_clean"]["cv"], ST5["C_pl"]["cv"]
gC, gP = SUBS[0][2] - cvC, SUBS[1][2] - cvP

story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 5 — Better Stacker, Pseudo-Label Students, Fold-Seed Members", ParagraphStyle("T", parent=H1, fontSize=19, leading=24)),
         p("Model report · 2026-10-06 · team Mitansh kanani · three Kaggle kernels (CPU stacker, GPU members, CPU final stack)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "Model 4 (best)", "Model 5 clean", "Model 5 pseudo-label"],
                ["5-fold CV AUC", f"{BASE_CV:.6f}", f"{cvC:.6f} ({cvC - BASE_CV:+.6f})", f"{cvP:.6f} ({cvP - BASE_CV:+.6f})"],
                ["Public leaderboard AUC", f"{BASE_LB:.5f}", f"{SUBS[0][2]:.5f} ({SUBS[0][2] - BASE_LB:+.5f})", f"{SUBS[1][2]:.5f} ({SUBS[1][2] - BASE_LB:+.5f})"],
                ["LB minus CV", f"{BASE_LB - BASE_CV:+.5f}", f"{gC:+.5f}", f"{gP:+.5f}"],
                ["Rank of this score on today's board", f"#{rank_of(BASE_LB)}", f"#{rank_of(SUBS[0][2])}", f"#{rank_of(SUBS[1][2])}"],
                ["Our team's rank (best score)", f"#{rank_before} of {teams_before}", f"#{rank_now_team} of {teams_now}", "(same team row)"]],
               widths=[4.6 * cm, 3.4 * cm, 4.2 * cm, 4.4 * cm]), Spacer(1, 6),
         p(f"<b>Model 5 did not improve the leaderboard.</b> Our best public score is still Model 4's {BASE_LB:.5f}, and our team's rank slipped from #{rank_before} of {teams_before} to "
           f"#{rank_now_team} of {teams_now} only because 14 more teams joined and some improved; none of the new submissions beat 0.96169. "
           f"CV went up in both stacks (+0.00002 clean, <b>+0.00014 with pseudo-labels</b>), but the public score went <i>down</i> by 0.00001 and 0.00004. "
           f"The most important finding: the pseudo-label gain is a <b>validation leak</b>, not real skill (section 5)."),
         p("2. Why Model 5, and what we expected", H1),
         p("Model 4 reached #29 by stacking public members. Top 10 needed LB 0.96172, +0.00003 above us: smaller than the public board's noise, so the plan asked for a real CV gain of at least +0.00005 "
           "in every fold. Three independent ideas were tried, each gated by CV: <b>(A)</b> a smarter stacker (weights per passenger segment, a LightGBM level-2 model, blends); "
           "<b>(B1)</b> students trained on train plus confident test pseudo-labels; <b>(B2)</b> our best members retrained on other fold splits, since busyaprime's RealMLP (folds seed 33) earned the largest weight in Model 4 although it was no more accurate than ours."),
         p("3. Stage A — a smarter stacker: nothing to gain", H1), img(figs["stackers"], 16),
         table([["Stacker", "CV AUC", "vs Model 4's stacker", "folds up (of 5)"]] +
               [[k, f"{v['cv']:.6f}", f"{v['cv'] - RA['results']['lr_global']['cv']:+.6f}", str(int((np.array(v['folds']) > np.array(RA['results']['lr_global']['folds'])).sum()))] for k, v in RA["results"].items()],
               widths=[7 * cm, 3 * cm, 3.6 * cm, 3 * cm]), Spacer(1, 4),
         p("The baseline reproduced Model 4 exactly (0.961990). The best alternative, a 70/30 blend with a LightGBM level-2 model, is +0.000008 (5/5 folds), below the +0.00002 gate, so Stage A was <b>not submitted</b>. "
           "The segment-aware LR (weights per travel-type / class / customer-type) and the LightGBM stacker alone were <i>worse</i> than a plain logistic regression. "
           "<b>Lesson:</b> with 64 members and 700,000 rows the plain stacker is already close to the best a stacker can do; the information is in the members, not the combiner.")]

story += [PageBreak(), p("4. Stage B — new members", H1), img(figs["members"], 15.5),
          table([["Member", "CV AUC", "fold sd", "time", "Spearman vs ba_realmlp"]] +
                [[NAMEB[n], f"{v['oof_auc']:.6f}", f"{v['fold_auc_std']:.5f}", f"{v['seconds'] / 60:.0f} min", f"{RC['spearman_vs_ba_realmlp'][('m5b_' + n)]:.3f}"] for n, v in RB["results"].items()],
                widths=[6 * cm, 2.4 * cm, 2 * cm, 2 * cm, 3.8 * cm]), Spacer(1, 4),
          p(f"<b>Pseudo-labels.</b> The most confident 30% at each end of Model 4's test predictions were labelled (thresholds {PS['q_lo']:.3f} / {PS['q_hi']:.3f}; {PS['rows']:,} test rows, {PS['pos_share']:.0%} positive) and added to the "
            f"<i>training part only</i> of each fold. (A fixed 0.995/0.005 rule from the plan would have picked no negatives, because the C=0.05 stack's probabilities only span 0.006 to 0.998.) "
            f"The same quantile rule applied to train is {PS['train_rule_accuracy']:.1%} accurate, so about 3% of the pseudo-labels are wrong."),
          p("<b>Fold-seed members</b> (B2) are as accurate as the originals (0.96108-0.96118) and correlate at 0.97-0.98 with busyaprime's RealMLP. They add little: see the acceptance log in section 5."),
          p("5. Stage C — the final stack and the pseudo-label leak", H1),
          table([["Stack", "CV AUC", "vs Model 4", "members added"]] + [[k, f"{v['cv']:.6f}", f"{v['cv'] - BASE_CV:+.6f}", ", ".join(x.replace("m5b_", "") for x in v.get("members_added", [])) or "-"] for k, v in ST5.items()],
                widths=[3.2 * cm, 2.6 * cm, 2.8 * cm, 8 * cm]), Spacer(1, 4),
          table([["Stack", "Candidate", "gain", "folds up", "decision"]] + [[g["stack"], g["member"].replace("m5b_", ""), f"{g['gain']:+.6f}", f"{g['folds_up']}/5", "ACCEPT" if g["accepted"] else "reject"] for g in RC["greedy_log"]],
                widths=[2.6 * cm, 6 * cm, 2.6 * cm, 2.2 * cm, 3 * cm]), Spacer(1, 4),
          p("The gate (gain ≥ +0.00001 and up in ≥ 4/5 folds) accepted one fold-seed member for the clean stack (+0.000021) and the pseudo-label RealMLP for the pseudo stack (+0.000142, 5/5 folds)."),
          img(figs["cvlb"], 15.5),
          p(f"<b>Why the pseudo-label gain was not real.</b> The pseudo-labels come from the Model 4 stack, which was fitted on <i>all</i> training labels, including the labels of each fold's validation rows. "
            f"The pseudo-labelled test rows therefore carry some information about the validation labels; a student trained on them looks better on that validation fold than it really is. "
            f"The leaderboard (which scores test rows, not validation rows) shows it: LB − CV was {gP:+.5f} for the pseudo stack versus {gC:+.5f} for the clean stack and {BASE_LB - BASE_CV:+.5f} for Model 4 "
            f"(usual band -0.0003 to -0.0004). The fix for a future attempt is nested: generate the pseudo-labels <i>inside each fold</i> from a stack that never saw that fold's labels.")]

story += [PageBreak(), p("6. Submissions and leaderboard", H1),
          table([["Submission", "Stack", "CV", "Public LB", "LB − CV", "Rank of this score"]] +
                [["Final Model 4 (reference)", "64 members", f"{BASE_CV:.6f}", f"{BASE_LB:.5f}", f"{BASE_LB - BASE_CV:+.5f}", f"#{rank_of(BASE_LB)}"]] +
                [[a, b, f"{ST5[b]['cv']:.6f}", f"{c:.5f}", f"{c - ST5[b]['cv']:+.5f}", f"#{rank_of(c)}"] for a, b, c in SUBS],
                widths=[3.6 * cm, 3.2 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm, 3 * cm]), Spacer(1, 4),
          p(f"Two of the three allowed submissions were used (Stage A's stacker failed its gate). Board today: #1 {CUT[1]:.5f}, #10 {CUT[10]:.5f}, #29 {CUT[29]:.5f}, #50 {CUT[50]:.5f}, #100 {CUT[100]:.5f}."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("7. Rank change and why", H1),
          p(f"<b>Our best score did not change (0.96169), and our team rank went from #{rank_before} / {teams_before} to #{rank_now_team} / {teams_now}.</b> Why:")] + bullets([
              f"<b>The honest (clean) gain was too small to see.</b> +{cvC - BASE_CV:.6f} CV is about a tenth of the public noise between two stacks (±0.0001-0.0002). The public score moved {SUBS[0][2] - BASE_LB:+.5f}: the same size, opposite sign, i.e. noise.",
              f"<b>The big CV gain was a leak.</b> The pseudo-label stack's CV rose +{cvP - BASE_CV:.6f} but its LB fell {SUBS[1][2] - BASE_LB:+.5f}; LB − CV widened to {gP:+.5f}. This is the pattern an overfitted validation produces.",
              "<b>More of the same adds nothing.</b> Fold-seed copies of RealMLP-B and XGB are accurate but correlate 0.97-0.98 with members already in the stack; the stacker cannot extract new information from them.",
              f"<b>Other teams moved.</b> The board grew from {teams_before} to {teams_now} teams; ranks 29-50 are separated by only {CUT[29] - CUT[50]:.5f}, so 0.00001 is worth many places. Our score {BASE_LB:.5f} would now rank #{rank_of(BASE_LB)}.",
              "<b>Where the noise leaves us.</b> Between #10 and #100 the board spans about 0.0001; the public board is 20% of the test set, so the private ranking of this group will reshuffle."])

story += [p("8. What went wrong and what we learned", H1),
          table([["Item", "Evidence", "Lesson"],
                 ["Pseudo-labels from a stack fitted on all train labels leak into validation", f"CV +{cvP - BASE_CV:.5f}, LB {SUBS[1][2] - BASE_LB:+.5f}, LB−CV {gP:+.5f}", "If pseudo-labels are used, make them fold-nested; otherwise judge only by LB. Never trust a CV gain that the leaderboard contradicts."],
                 ["A smarter stacker on 64 members", "+0.000008 best, below the gate; segment LR worse", "The combiner is saturated; stop engineering stackers."],
                 ["Fold-seed copies of our own members", "gains +0.000021 and +0.000002 to +0.000004", "Seed/fold diversity helps only a little when the model and features are the same."],
                 ["Fixed pseudo-label thresholds from the plan", "stack probabilities span 0.0058-0.998 (C=0.05)", "Use quantiles of the confidence, verified on data first."],
                 ["Execution", "Stages A, B (GPU, about an hour) and C (a few minutes) all ran first try, no error files", "The per-member try/except and saved-vector pattern held up."]],
                widths=[4.6 * cm, 5.2 * cm, 6.8 * cm]),
          p("9. Next steps", H1)] + bullets([
              "<b>New information, not new copies.</b> The only things that moved the score so far were members built on ideas we did not have (route-ID features, the original-data teacher, public auxiliary-task features and TabPFN). Build our own: auxiliary-task features (predict each rating and Class from the other 20 columns) for a RealMLP, and a TabPFN-3.5 member with Flight Distance declared categorical.",
              "<b>Nested pseudo-labelling</b> if tried again: inside each fold, fit the teacher stack only on that fold's training rows, then label the test rows.",
              "<b>Final submissions:</b> pick the final two by CV and without leaks (Model 4's stack and Model 5's clean stack), not by public rank; the public board is 20% of the test set.",
              "<b>Credits remain:</b> goodpjw2008, busyaprime and teejmahal20 supply the members and data this score rests on."]) + [
          p("Appendix: files", H1),
          p("final_models/model_5/: IMPLEMENTATION_PLAN.md; stage_a (stacker notebook, results_m5a.json, 9 candidate submissions), stage_b (5 member notebooks' vectors, results_m5b.json), stage_c (final stack, results_m5c.json, sub_C_*.csv); make_report.py. "
            "Kernels: mitanshkanani/s6e10-final-model-5a-stacker, -5b-members, -5c-finalstack. Dataset s6e10-final-model-outputs now holds 30 vectors.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_5_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 5 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written")
