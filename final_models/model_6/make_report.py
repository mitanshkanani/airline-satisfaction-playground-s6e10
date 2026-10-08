"""Builds Final_Model_6_Report.pdf. Run: python make_report.py"""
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 6 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()






# ================= Final Model 6 specific =================
import json
RA = json.load(open(HERE / "stage_a/outputs/results_m6a.json"))
RB = json.load(open(HERE / "stage_b/outputs/results_m6b.json"))["results"]
RC = json.load(open(HERE / "stage_c/outputs/results_m6c.json"))["results"]
RD = json.load(open(HERE / "stage_d/outputs/results_m6d.json"))
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
snaps = sorted((LBD / "snapshots").glob("*.csv"))
LBS = pd.read_csv(snaps[-1], encoding="utf-8-sig")
LBY = pd.read_csv([s for s in snaps if "2026-10-06T15-46" in s.name][0], encoding="utf-8-sig")   # board right after the 6A submission
srt = lambda d: d["Score"].sort_values(ascending=False).values
rk = lambda d, s: int((d["Score"] > s).sum()) + 1
S_NOW, S_Y = srt(LBS), srt(LBY)
BEST_LB, M6A_LB = 0.96169, 0.96168
CV4, CV6A = 0.961990, RA["stacks"]["all_C0.02"]["cv"]
M5 = {"xgb_tuned": 0.96117, "realmlp_fe": 0.96113, "cat": 0.961102, "realmlp_pub": 0.960767}
teams_y, teams_now = len(LBY), len(LBS)
rank_team_y, rank_team_now = int(HIST["our_rank"].iloc[-2]), int(HIST["our_rank"].iloc[-1])

def fig_6a():
    items = [("ours + gp48 + ba5\\n(60, Model 4 set)", RA["stacks"]["ours_gp_ba"]["cv"], MUTED)] + \
            [(f"all public + ours\\nC={RA['stacks'][k]['C']} ({RA['stacks'][k]['n']})", RA["stacks"][k]["cv"], C1) for k in ("all_C1", "all_C0.1", "all_C0.02")]
    fig, ax = plt.subplots(figsize=(8.4, 3.4)); lo = min(v for _, v, _ in items) - 0.00003
    for i, (n, v, c) in enumerate(items):
        ax.bar(i, v - lo, bottom=lo, color=c, width=0.6, edgecolor=SURFACE, lw=2); ax.text(i, v + 0.000002, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(items)), [n.replace("\\n", "\n") for n, _, _ in items], fontsize=8); ax.set_ylim(lo, max(v for _, v, _ in items) + 0.00002)
    ax.set_ylabel("nested CV AUC"); ax.set_title("6A: every public library on top of ours (nested CV, meta folds seed 7)", loc="left", fontsize=10.5); ax.grid(axis="x", visible=False)
    return save(fig, "m6a.png")

def fig_loso():
    L = sorted(RA["loso"], key=lambda r: r["delta"]); fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.barh(range(len(L)), [r["delta"] * 1e5 for r in L], color=[C2 if r["delta"] < 0 else MUTED for r in L], height=0.6, edgecolor=SURFACE, lw=2)
    ax.set_yticks(range(len(L)), [f"{r['source']} ({r['members']})" for r in L], fontsize=8); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("change in nested CV when the source is removed (x 1e-5)"); ax.set_title("What each public source is worth (negative = removing it hurts)", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "loso.png")

def fig_members():
    names = [("xgb_tuned_k10", "XGB tuned", M5["xgb_tuned"]), ("cat_k10", "CatBoost", M5["cat"]), ("realmlp_fe_k10_s0", "RealMLP-B", M5["realmlp_fe"]), ("realmlp_pub_k10", "RealMLP public", M5["realmlp_pub"])]
    fig, ax = plt.subplots(figsize=(8.4, 3.3)); w = 0.36
    ax.bar(np.arange(4) - w / 2, [m for _, _, m in names], w, color=MUTED, label="5-fold (Models 2-3)", edgecolor=SURFACE, lw=1)
    ax.bar(np.arange(4) + w / 2, [RB[k]["oof_auc"] for k, _, _ in names], w, color=C2, label="10-fold (6B)", edgecolor=SURFACE, lw=1)
    for i, (k, _, m) in enumerate(names):
        ax.text(i + w / 2, RB[k]["oof_auc"] + 0.000008, f"{RB[k]['oof_auc'] - m:+.5f}", ha="center", fontsize=7.5)
    ax.set_ylim(0.9605, 0.9614); ax.set_xticks(range(4), [n for _, n, _ in names]); ax.set_ylabel("single-model CV AUC"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("10 folds instead of 5: each member gains about +0.0001", loc="left", fontsize=10.5); ax.grid(axis="x", visible=False)
    return save(fig, "tenfold.png")

figs = dict(a=fig_6a(), loso=fig_loso(), m=fig_members())
CVF = RD["stacks"][RD["final"]]["cv"]

story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 6 — Every Public Library, 10-Fold Members, TabM and Retrieval Features", ParagraphStyle("T", parent=H1, fontSize=18, leading=23)),
         p("Model report · 2026-10-06/07 · team Mitansh kanani · four Kaggle kernels (CPU library stack, two GPU member runs, CPU final stack)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "Model 4 (best so far)", "Model 6A (submitted)", "Model 6D (submitted 10-07)"],
                ["Nested / 5-fold CV", f"{CV4:.6f} (folds seed 42)", f"{CV6A:.6f} (nested, seed 7)", f"{CVF:.6f} (nested, seed 7)"],
                ["Public LB", f"{BEST_LB:.5f}", f"{M6A_LB:.5f} ({M6A_LB - BEST_LB:+.5f})", "0.96169 (+0.00000)"],
                ["Rank of that score, board 2026-10-06 15:46", f"#{rk(LBY, BEST_LB)}", f"#{rk(LBY, M6A_LB)}", "-"],
                ["Rank of that score, board 2026-10-07 04:32", f"#{rk(LBS, BEST_LB)}", f"#{rk(LBS, M6A_LB)}", f"#{rk(LBS, 0.96169)}"],
                ["Our team's rank", f"#{rank_team_y} of {teams_y} (yesterday)", f"#{rank_team_now} of {teams_now} (today)", "-"]],
               widths=[5 * cm, 3.8 * cm, 3.9 * cm, 3.9 * cm]), Spacer(1, 6),
         p(f"<b>Model 6 did not raise our public score, and our rank fell from #{rank_team_y} to #{rank_team_now} (of {teams_now}).</b> We stayed at 0.96169; the board did not. "
           f"In one night the top-10 cutoff rose from {S_Y[9]:.5f} to {S_NOW[9]:.5f}, rank 30 from {S_Y[29]:.5f} to {S_NOW[29]:.5f}, and {teams_now - teams_y} teams joined, "
           f"so the same score now sits {rk(LBS, BEST_LB) - rk(LBY, BEST_LB)} places lower. Our model-side result is flat: +{CV6A - RA['stacks']['ours_gp_ba']['cv']:.5f} nested CV from adding 71 public members to our 60, "
           f"then {CVF - CV6A:+.6f} from the new 10-fold / TabM / kNN members. Both are far below the public board's noise (about ±0.0001), so the LB stayed flat."),
         p("2. Why Model 6, and what we expected", H1),
         p("After Model 5 the question was how to get a <i>real</i> gain. A public study (kratosyan) had shown that stacking all public OOF libraries reaches CV 0.96205 but LB 0.96167, and that the only things worth about +0.0001 each were "
           "10-fold members (each model sees 90% of the rows) and foundation-model members. Model 6 therefore (6A) stacked ours with every public library, (6B) retrained our best members on 10 folds, "
           "(6C) added new learners (TabM, a retrieval-feature XGBoost; TabR failed) and (6D) combined everything with a CV gate. The expectation was +0.0001 to +0.0002 CV, enough for the top 10."),
         p("3. Credits", H1),
         p("Most of 6A's members are other people's public work: <b>kratosyan</b> (the loader and the leave-one-source-out method), <b>goodpjw2008</b> (48 members incl. TabPFN/TabICL), <b>busyaprime</b>, <b>megayak</b>, <b>dariushafshar</b>, "
           "<b>arhancanli12</b>, <b>sachith7</b> (22 members, 10 on 10 folds), <b>hemingweb</b> and <b>samanyu1808</b> (TabPFN outputs), <b>mitudru</b>, <b>wangxintong111</b>, <b>thisray</b>, and <b>teejmahal20</b> (original data). "
           "TabM and TabR are by Gorishniy et al.; pytabkit by Holzmueller et al. najiama's blends were excluded (blends of other members).")]

story += [PageBreak(), p("4. Stage 6A: ours + every public library", H1), img(figs["a"], 15.5),
          p(f"{RA['members']} members loaded from {len(RA['sources'])} sources with no load failures; {RA['kept']} kept after dropping blends (single AUC above 0.9618: none) and duplicates (Spearman above 0.9995). "
            f"The 60-member Model 4 set scores {RA['stacks']['ours_gp_ba']['cv']:.6f} under the same nested protocol; all 131 give {CV6A:.6f} (+{CV6A - RA['stacks']['ours_gp_ba']['cv']:.6f}). "
            f"The stronger regularisation (C=0.02) is best by 0.000008. Public score of this stack: {M6A_LB:.5f}, which is {M6A_LB - BEST_LB:+.5f} against Model 4. kratosyan found the same: 124 members, CV 0.96205, LB 0.96167."),
          img(figs["loso"], 15.5),
          p("No source was worth dropping (every leave-one-out delta is within about 4e-5). The sources that matter most are goodpjw2008 and busyaprime, then sachith7; our own 8 are worth 0.00001. "
            "The stack's weight by source: " + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(RA["weight_by_source"].items(), key=lambda x: -abs(x[1]))[:6]) + ".")]

story += [PageBreak(), p("5. Stages 6B and 6C: the new members", H1), img(figs["m"], 15.5),
          table([["Member", "CV AUC", "time", "Spearman vs our XGB"]] +
                [[k, f"{v['oof_auc']:.6f}", f"{v['seconds'] / 60:.0f} min", f"{RD['spearman_vs_our_xgb']['m6_' + k]:.3f}"] for k, v in {**RB, **{kk: vv for kk, vv in RC.items() if 'oof_auc' in vv}}.items()],
                widths=[5.5 * cm, 3 * cm, 3 * cm, 4 * cm]), Spacer(1, 4),
          p("<b>10 folds work as a single-model lever:</b> every member rises by about +0.0001 to +0.00015 (RealMLP-B 0.96113 → 0.96125, tuned XGB 0.96117 → 0.96128). "
            "<b>The kNN member is our best single tree model</b> (0.961294): in-route nearest labelled neighbours, built inside each fold, add information the trees do not have. "
            "<b>TabM is weak</b> (0.960098; the fold-0 screen gave the same AUC for 8 and 16 epochs, so the epoch cap was ignored) and took 2.6 hours. "
            "<b>TabR failed</b> because the <i>skorch</i> package was missing on the Kaggle image; the plan said to skip it in that case."),
          p("6. Stage 6D: does any of it help the stack?", H1),
          table([["Candidate", "single CV", "gain on stack", "folds up", "decision"]] + [[g["member"].replace("m6_", ""), f"{g['single']:.6f}", f"{g['gain']:+.6f}", f"{g['folds_up']}/5", "ACCEPT" if g["accepted"] else "reject"] for g in RD["greedy"]],
                widths=[5 * cm, 3 * cm, 3 * cm, 2.4 * cm, 3 * cm]), Spacer(1, 4),
          p(f"Only the kNN XGBoost passed the gate (+0.000013, 4/5 folds). Adding all 10-fold members changes nothing (lever B: {RD['stacks']['lever_b']['cv'] - RD['base_cv']:+.6f}); the kNN and TabM members together give {RD['stacks']['lever_c']['cv'] - RD['base_cv']:+.6f}. "
            f"Final stack {CVF:.6f} versus base {RD['base_cv']:.6f}: <b>{CVF - RD['base_cv']:+.6f}</b>. The plan required +0.00003 over the submitted 6A stack to spend a second submission, so 6D was first held back. At the user's request it was then submitted once on 2026-10-07: <b>public LB 0.96169, identical to Model 4</b> (and +0.00001 over 6A), i.e. the +0.000013 CV gain is invisible on the public board, as expected."),
          p("<b>Why the 10-fold members did not help the stack although they are better alone:</b> the stack already contains 131 members whose 5-fold versions carry the same information; a 10-fold RealMLP-B is a slightly better copy of one of them, "
            "and a copy adds only the small difference in accuracy (+0.0001 single) divided across a stack where it already has near-duplicates (Spearman 0.978 with our XGBoost, 0.988 for the XGB copy).")]

story += [PageBreak(), p("7. Submissions and leaderboard", H1),
          table([["Submission", "Stack", "CV", "Public LB", "Rank of this score (2026-10-06 15:46 / 10-07 04:32)"],
                 ["Final Model 4", "64 members", f"{CV4:.6f}", f"{BEST_LB:.5f}", f"#{rk(LBY, BEST_LB)} / #{rk(LBS, BEST_LB)}"],
                 ["Final Model 6A", "131 members, C=0.02", f"{CV6A:.6f}", f"{M6A_LB:.5f}", f"#{rk(LBY, M6A_LB)} / #{rk(LBS, M6A_LB)}"],
                 ["Final Model 6D", "132 members (6A + kNN XGB)", f"{CVF:.6f}", "0.96169", f"- / #{rk(LBS, 0.96169)}"]], widths=[3.2 * cm, 3.6 * cm, 2.4 * cm, 2.2 * cm, 5.6 * cm]),
          Spacer(1, 4), p(f"Two Model 6 submissions were used (6A on 10-06, 6D on 10-07; 4 allowed). Board 2026-10-07 04:32: #1 {S_NOW[0]:.5f}, #5 {S_NOW[4]:.5f}, #10 {S_NOW[9]:.5f}, #30 {S_NOW[29]:.5f}, #60 {S_NOW[59]:.5f}, #100 {S_NOW[99]:.5f}."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("8. Rank change and why", H1),
          p(f"<b>Our team rank went from #{rank_team_y} / {teams_y} to #{rank_team_now} / {teams_now} with an unchanged best score of 0.96169.</b> The reasons, with numbers:")] + bullets([
              f"<b>The board moved, not us.</b> Between the two snapshots the #10 cutoff rose {S_NOW[9] - S_Y[9]:+.5f}, #30 {S_NOW[29] - S_Y[29]:+.5f}, #50 {S_NOW[49] - S_Y[49]:+.5f}. The same 0.96169 was rank {rk(LBY, BEST_LB)} yesterday and is rank {rk(LBS, BEST_LB)} today.",
              f"<b>{teams_now - teams_y} more teams</b> joined; in the crowded 0.9616-0.9618 band a few thousandths of a point decide dozens of places ({int((LBS['Score'] >= 0.96169).sum())} teams now score 0.96169 or more).",
              f"<b>Our model-side gain was too small.</b> Nested CV +{CV6A - RA['stacks']['ours_gp_ba']['cv']:.5f} (6A) and {CVF - CV6A:+.6f} (6D) against a public-board noise of about ±0.0001. 6A scored {M6A_LB - BEST_LB:+.5f}: noise.",
              "<b>Everyone is using the same public members.</b> Teams that stack the public libraries reach the same 0.9616-0.9617 plateau; the ones now above us (0.96176-0.96183) must have something the public libraries do not contain, or are luckier on the public 20%.",
              "<b>Public vs private.</b> The public board scores only ~20% of the test rows; the private 80% decides the final ranking and will reshuffle this crowd. Judging by CV, our nested-CV stacks (0.96205-0.96207) are among the strongest."])

story += [p("9. What went wrong, and lessons", H1),
          table([["Item", "Evidence", "Lesson"],
                 ["Adding more public members to ours", f"+{CV6A - RA['stacks']['ours_gp_ba']['cv']:.5f} CV, LB {M6A_LB - BEST_LB:+.5f}", "The public-library ceiling is real (also reported by kratosyan): about CV 0.96205 / LB 0.96167."],
                 ["10-fold members do not help a saturated stack", f"lever B {RD['stacks']['lever_b']['cv'] - RD['base_cv']:+.6f}", "They are better alone (+0.0001) but near-duplicates inside the stack."],
                 ["TabM", "0.9601 after 2.6 hours; epoch cap ignored", "Not worth the GPU time; if retried, set early-stopping/epochs through the correct pytabkit parameters and screen a smaller subset."],
                 ["TabR", "error: no module named skorch", "Install `skorch` first (pip) if a retrieval network is tried again."],
                 ["The board is a moving target", f"#{rank_team_y} → #{rank_team_now} with an unchanged score", "Do not read rank changes between days as model quality; compare CV and score, and keep submissions for CV gains of 0.0001 or more."],
                 ["Execution", "all four kernels ran; no code errors besides TabR's missing package", "Per-member try/except and 'save as soon as done' kept the GPU runs safe."]], widths=[4.4 * cm, 5 * cm, 7.2 * cm]),
          p("10. Next steps", H1)] + bullets([
              "<b>Only new information moves the needle.</b> Our own members add 0.00001 to a public stack; the retrieval (kNN) feature was the only new signal that passed the gate. Build more signals of that kind: kNN with different spaces, neighbours from the <i>original dataset</i> rows, auxiliary-task features (predict each rating from the other columns, nested).",
              "<b>Own foundation-model member:</b> TabPFN-3.5 / TabICL on 10 folds with Flight Distance declared categorical (the other +0.0001 lever kratosyan measured); this needs an internet-enabled GPU session and the model weights.",
              "<b>Final submissions:</b> choose the two final submissions by nested/leak-free CV (6D final and 6A / Model 4 as safety), not by today's public rank. The private board is 80% of the test set.",
              "<b>Submission budget:</b> a new submission is worth it only for a CV gain of at least +0.0001; below that the public board cannot tell the difference."]) + [
          p("Appendix: files", H1),
          p("final_models/model_6/: IMPLEMENTATION_PLAN.md, common_cells.py, stage_a (library stack, results_m6a.json, member_list_6a.json), stage_b (10-fold members), stage_c (TabM / kNN), stage_d (final stack, sub_6D_*.csv, results_m6d.json), make_report.py. "
            "Kernels: mitanshkanani/s6e10-final-model-6a-library, -6b-tenfold, -6c-tabm, -6d-finalstack.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_6_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 6 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written")
