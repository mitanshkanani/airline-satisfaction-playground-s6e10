"""Builds Final_Model_7_Report.pdf. Run: python make_report.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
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
    c.drawString(2 * cm, 1.1 * cm, "Playground S6E10 · Final Model 7 report")
    c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"page {d.page}")
    c.restoreState()


# ================= data =================
RA = json.load(open(HERE / "stage_a/outputs/results_m7a.json"))
R = RA["results"]
MEM = pd.read_csv(HERE / "stage_a/outputs/members_m7a.csv")
B_FILE = HERE / "stage_b/outputs/results_m7b.json"
RB = json.load(open(B_FILE))["results"] if B_FILE.exists() else None
A2_FILE = HERE / "stage_a_v2/outputs/results_m7a.json"
RA2 = json.load(open(A2_FILE)) if A2_FILE.exists() else None
LBD = HERE.parent / "leaderboard"
HIST = pd.read_csv(LBD / "history.csv")
snaps = sorted((LBD / "snapshots").glob("*.csv"))
LBS = pd.read_csv(snaps[-1], encoding="utf-8-sig")
S_NOW = LBS["Score"].sort_values(ascending=False).values
rk = lambda s: int((LBS["Score"] > s).sum()) + 1
CV6D, LB6D = 0.962068, 0.96169
LB_BLEND, LB_LR = 0.96180, 0.96182
import sys
LB_A2 = sys.argv[1] if len(sys.argv) > 1 else "pending"   # public LB of the 7A2 submission
CV_BLEND, CV_LR = R["choice"]["best_cv"], R["choice"]["lr_cv"]
BEST_C = R["lr_best"]["C"]
rank_before, rank_now, teams_now = 67, int(HIST["our_rank"].iloc[-1]), len(LBS)

# ================= figures =================
def fig_grid():
    Cs = sorted(float(k[4:]) for k in R if k.startswith("lr_C"))
    v = [R[f"lr_C{c:g}" if f"lr_C{c:g}" in R else f"lr_C{c}"]["cv"] for c in Cs]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    ax.plot(Cs, v, "-o", color=C1, lw=2, ms=5, label="LR stack (220 members)")
    ax.axhline(CV6D, color=MUTED, ls="--", lw=1.2, label=f"Model 6D stack {CV6D:.6f}")
    ax.axhline(CV_BLEND, color=C2, ls=":", lw=1.4, label=f"LR + 0.2 XGB-ctx blend {CV_BLEND:.6f}")
    ax.set_xscale("log"); ax.set_xlabel("C (inverse L2 strength, log scale)"); ax.set_ylabel("nested CV AUC")
    ax.set_title("7A: one strong L2 penalty (C = 0.003) is best with 220 correlated members", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return save(fig, "cgrid.png")


def fig_loso():
    L = sorted(RA["loso"].items(), key=lambda kv: kv[1])
    cnt = MEM["source"].value_counts().to_dict()
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.barh(range(len(L)), [v * 1e5 for _, v in L], color=[C2 if v < 0 else MUTED for _, v in L], height=0.6, edgecolor=SURFACE, lw=2)
    ax.set_yticks(range(len(L)), [f"{k} ({cnt.get(k, 0)})" for k, _ in L], fontsize=8); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("change in nested CV when the source is removed (x 1e-5)")
    ax.set_title("What each source is worth (negative = removing it hurts)", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "loso.png")


def fig_tfm():
    t = MEM[MEM["source"] == "cdeotte tfm"].sort_values("oof_auc")
    best_other = MEM[MEM["source"] != "cdeotte tfm"]["oof_auc"].max()
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.barh(range(len(t)), t["oof_auc"], color=C3, height=0.6, edgecolor=SURFACE, lw=2)
    for i, (a, c) in enumerate(zip(t["oof_auc"], t["lr_coef"])):
        ax.text(a + 0.00005, i, f"{a:.5f}  (LR weight {c:+.2f})", va="center", fontsize=7.5)
    ax.axvline(best_other, color=C2, ls="--", lw=1.2); ax.text(best_other, len(t) - 0.4, f" best other member {best_other:.5f}", color=C2, fontsize=7.5)
    ax.set_yticks(range(len(t)), t["member"].str.replace("tfm_", ""), fontsize=8)
    ax.set_xlim(t["oof_auc"].min() - 0.0005, best_other + 0.0012); ax.set_xlabel("single-model OOF AUC")
    ax.set_title("Chris Deotte's foundation-model members: weaker alone, but different", loc="left", fontsize=10.5); ax.grid(axis="y", visible=False)
    return save(fig, "tfm.png")


figs = dict(g=fig_grid(), l=fig_loso(), t=fig_tfm())
top = MEM.reindex(MEM["lr_coef"].abs().sort_values(ascending=False).index).head(12)

# ================= story =================
story = [Spacer(1, 1 * cm), p("Playground Series S6E10 · Predicting Airline Satisfaction", SMALL),
         p("Final Model 7 — Whole-Board Stack with Tabular Foundation Models (and Original-Row Neighbours)", ParagraphStyle("T", parent=H1, fontSize=18, leading=23)),
         p("Model report · 2026-10-07 · team Mitansh kanani · Kaggle kernels s6e10-final-model-7a-wholeboard (GPU) and -7b-ogneighbours (GPU)", SMALL), Spacer(1, 0.4 * cm),
         p("1. Executive summary", H1),
         table([["", "Model 6D (before)", "7A blend (submitted)", "7A pure LR (submitted)"],
                ["Members", "132", f"{RA['n_members']}", f"{RA['n_members']}"],
                ["Nested CV (meta folds seed 7)", f"{CV6D:.6f}", f"{CV_BLEND:.6f} ({CV_BLEND - CV6D:+.6f})", f"{CV_LR:.6f} ({CV_LR - CV6D:+.6f})"],
                ["Public LB", f"{LB6D:.5f}", f"{LB_BLEND:.5f} ({LB_BLEND - LB6D:+.5f})", f"<b>{LB_LR:.5f} ({LB_LR - LB6D:+.5f})</b>"],
                ["Team rank", f"#{rank_before}", "-", f"<b>#{rank_now} of {teams_now}</b>"]],
               widths=[4.6 * cm, 3.6 * cm, 4.2 * cm, 4.2 * cm], hl_rows=(3, 4)), Spacer(1, 6),
         p(f"<b>Model 7A took us from #{rank_before} to #{rank_now} of {teams_now} on the public board</b> (best 0.96182; #1 is {S_NOW[0]:.5f}, #2 {S_NOW[1]:.5f}). "
           f"The gain is real on CV too: nested CV +{CV_LR - CV6D:.5f} over Model 6D, which is the largest step since Model 4. It came from information we had never used: "
           "Chris Deotte's nine tabular foundation-model (TFM) members, and eight newer public libraries, stacked with a strongly regularised logistic regression."),
         p("2. How we found it: what the teams above us did", H1),
         table([["Public notebook", "What is new", "Result"],
                ["Chris Deotte, Stacking TFMs with Public OOF", "dataset of 9 TFMs (TabPFN-3.5, TabICL-2, Mitra-2, LimiX-2, TabFM, KumoRFM small/large, Exaone, Causilo) + tuned XGB/RealMLP, folds seed 42; stacked with the 124-member public set", "LB 0.96176"],
                ["Matterhorn3838", "Deotte's notebook as is", "LB 0.96177"],
                ["Prabhav Semwal, Secrets to Satisfaction", "199 members (124 + new libraries + TFMs), LR C=0.003, 0.8 LR + 0.2 LightGBM stacker", "nested CV 0.96218, LB 0.96179"],
                ["Aman Atar, Whole-Board Stack", "124 + TFMs + 6 own 'forge' members, C grid", "about 0.96177"],
                ["Orange blend", "0.9 x Deotte + 0.1 x own model", "0.96174"]], widths=[4.6 * cm, 9.2 * cm, 3 * cm]),
         Spacer(1, 4),
         p("The lesson of the scan: the whole top 20 uses one recipe, a stack of every public out-of-fold (OOF) library. Our Model 6 already did that, but on the older library set; "
           "the jump to 0.9617x came from two things we lacked: the TFM members (published 2026-10-06 16:38) and the newer libraries. Model 7A adds both to our own members."),
         p("3. Credits", H1),
         p("Almost every member is other people's public work: <b>Chris Deotte</b> (124-pair snapshot, 9 TFM members), <b>Prabhav Semwal</b> (loaders for the newer libraries and the strong-L2 + GBDT-stacker idea), "
           "<b>kratosyan</b>, <b>Aman Atar</b>, <b>goodpjw2008</b>, <b>sachith7</b>, <b>megayak</b>, <b>dariushafshar</b>, <b>arhancanli12</b>, <b>najiama</b>, <b>hemingweb</b>, <b>samanyu1808</b>, <b>mitudru</b>, "
           "<b>wangxintong111</b>, <b>thisray</b>, <b>busyaprime</b>, <b>abdullahsafwan333</b>, <b>sadamtorres</b>, <b>hermengardo</b>, <b>denpugovkin</b>, <b>yekenot</b>, <b>kagankoral</b>; original data by <b>teejmahal20</b>.")]

story += [PageBreak(), p("4. Stage 7A: the whole-board stack", H1),
          p("<b>Method.</b> (1) Load every OOF/test pair (each loader in try/except; only the not-yet-run 7B source was absent). (2) Probabilities become clipped logits. "
            f"(3) Sanity: drop members with OOF AUC below 0.90 or test logits correlating below 0.90 with the median member (wrong row order): {len(RA['dropped'])} dropped "
            f"({', '.join(RA['dropped'])}, najiama's blends, whose test file is on another scale). (4) De-duplicate: OOF correlation above 0.99999 removes the weaker copy: {len(RA['duplicates'])} removed "
            f"(the live goodpjw2008 library is identical to the 124 snapshot). (5) Stackers, all scored by nested CV on meta folds seed 7, so no row is scored by a stacker that saw it."),
          table([["Source", "members"]] + [[k, v] for k, v in RA["sources"].items()], widths=[6 * cm, 3 * cm]), Spacer(1, 4),
          img(figs["g"], 15.5),
          p(f"With {RA['n_members']} highly correlated inputs, the default C=1 over-fits slightly; C={BEST_C} is best ({CV_LR:.6f}, +{CV_LR - R['lr_C1.0']['cv']:.6f} over C=1), the same finding as Prabhav's. "
            f"The XGBoost meta-learner alone is weaker ({R['xgb_meta']['cv']:.6f}; with 7 raw context columns {R['xgb_meta_ctx']['cv']:.6f}), but blended at 0.2 with the LR it adds +{CV_BLEND - CV_LR:.6f}. "
            "That blend was the CV choice; the pure LR was submitted as the second shot because the difference is far below the public board's noise.")]

story += [PageBreak(), p("5. Which members carry the stack", H1), img(figs["l"], 15.5),
          p("Leave-one-source-out: the TFM members are the most valuable source (removing all 11 costs 0.00004), then abdullahsafwan333's 15-fold TabPFN members, then the 124 snapshot. "
            "Our own 18 members add 0.000007. Several sources are worth exactly nothing (sadamtorres' 38 GBDTs, forge, kratosyan 10-fold): their information is already in the stack, as Model 6 found for 10-fold copies."),
          img(figs["t"], 15.5),
          p("The foundation models are not better alone than the best GBDT/RealMLP members, but they make different errors (they are pretrained on synthetic tasks rather than fitted to this data), and a stack rewards difference."),
          table([["Top members by |LR weight|", "source", "single AUC", "LR weight"]] + [[r.member, r.source, f"{r.oof_auc:.5f}", f"{r.lr_coef:+.3f}"] for r in top.itertuples()],
                widths=[6.5 * cm, 3.5 * cm, 2.6 * cm, 2.6 * cm])]

story += [PageBreak(), p("6. Stage 7B: original-row neighbours (new information)", H1),
          p("<b>Idea.</b> The synthetic rows were generated from the 129,880 original survey rows, and Flight Distance was copied from them (a route ID). Inside a route, the original row a synthetic row came from "
            "should share many exact column values with it, and its clean label is information no public member uses directly. Features (label-free with respect to the competition, so no nesting needed): "
            "route size and satisfied rate in the original data; labels of the 1/5/20 nearest original rows on the route and the distance to the nearest; the most exactly-equal columns (of 20) with any original row on the route and the label of those rows; "
            "the 10 nearest original rows anywhere. Members: tuned XGBoost (10 folds) and RealMLP-B (5 folds) with these features.")]
if RB:
    D = RB.get("diagnostics", {})
    sa = D.get("single_auc", {})
    mt = pd.DataFrame([(int(k), v[0], v[1]) for k, v in D["match_table"].items()], columns=["m", "rows", "rate"]).sort_values("m")
    mt = mt[mt["rows"] >= 50]
    fig, ax = plt.subplots(figsize=(8.4, 3.2)); ax2 = ax.twinx()
    ax.bar(mt["m"], mt["rows"] / 1000, color=MUTED, width=0.7, edgecolor=SURFACE); ax2.plot(mt["m"], mt["rate"], "-o", color=C2, ms=4)
    ax.set_xlabel("most exactly-equal columns (of 20) with any original row on the same route"); ax.set_ylabel("train rows (thousands)"); ax2.set_ylabel("satisfied rate", color=C2)
    ax2.grid(False); ax2.spines[["top"]].set_visible(False)
    ax.set_title("Synthetic rows are NOT copies of original rows: most share only 12-15 of 20 values", loc="left", fontsize=10.5)
    story += [img(save(fig, "match.png"), 15.5)]
    feat_rows = [[k, f"{v:.5f}"] for k, v in sa.items()]
    mem = {k: v for k, v in RB.items() if isinstance(v, dict) and "oof_auc" in v}
    story += [table([["Feature (or teacher)", "single AUC on train"]] + feat_rows, widths=[6 * cm, 4 * cm]), Spacer(1, 4),
              table([["Member", "CV AUC", "same member without the features", "minutes"]] +
                    [["xgb_ogknn_k10", f"{mem['xgb_ogknn_k10']['oof_auc']:.6f}", "0.96128 (xgb_tuned_k10, Model 6B)", f"{mem['xgb_ogknn_k10']['seconds'] / 60:.0f}"],
                     ["realmlp_ogknn", f"{mem['realmlp_ogknn']['oof_auc']:.6f}", "0.96113 (realmlp_fe, Model 2)", f"{mem['realmlp_ogknn']['seconds'] / 60:.0f}"]],
                    widths=[4 * cm, 3 * cm, 6.5 * cm, 2.5 * cm]), Spacer(1, 4),
              p("<b>Result: the idea did not work, and the data shows why.</b> If synthetic rows were noisy copies of original rows, many would share 18-20 of 20 values with one original row on their route. "
                f"Instead only {sum(v[0] for k, v in D['match_table'].items() if int(k) >= 19)} of 699,635 train rows reach 19-20; the bulk shares 12-15. The generator mixes values across rows, so there is no single 'parent row' whose label can be borrowed. "
                "The best neighbour feature (label mean of the 10 nearest original rows anywhere, AUC 0.947) is weaker than the existing original-data teacher model (0.955), which already summarises the same information smoothly. "
                "The members with the features equal the members without them (XGB 0.961288 vs 0.96128; RealMLP 0.96110 vs 0.96113).")]
    if RA2:
        c2 = RA2["results"]["choice"]
        story += [p(f"<b>7A v2 (7A + the two 7B members, {RA2['n_members']} members):</b> best nested CV {c2['best_cv']:.6f} ({c2['best_cv'] - CV_BLEND:+.6f} vs 7A), pure LR {c2['lr_cv']:.6f} ({c2['lr_cv'] - CV_LR:+.6f}); "
                    f"removing the 7B source changes the stack by {RA2['loso'].get('m7b', 0):+.7f}. Submitted once anyway (rule: always submit), public LB {LB_A2}. Conclusion: no gain; 7A remains our model.")]
else:
    story += [p("<b>Status at the time of this report: the 7B kernel is still running.</b> Its features, members and their effect on the stack will be added in the next version of this report.")]

story += [PageBreak(), p("7. Submissions and leaderboard", H1),
          table([["Submission", "Stack", "Nested CV", "Public LB", "Rank of this score now"],
                 ["Final Model 6D (before)", "132 members", f"{CV6D:.6f}", f"{LB6D:.5f}", f"#{rk(LB6D)}"],
                 ["Final Model 7A", f"{RA['n_members']} members, LR C={BEST_C} + 0.2 XGB-ctx", f"{CV_BLEND:.6f}", f"{LB_BLEND:.5f}", f"#{rk(LB_BLEND)}"],
                 ["Final Model 7A-LR", f"{RA['n_members']} members, LR C={BEST_C}", f"{CV_LR:.6f}", f"<b>{LB_LR:.5f}</b>", f"<b>#{rk(LB_LR)}</b>"]] +
                ([["Final Model 7A2", f"{RA2['n_members']} members (7A + 7B), blend", f"{RA2['results']['choice']['best_cv']:.6f}", f"{LB_A2}", f"#{rk(float(LB_A2))}" if LB_A2 != "pending" else "-"]] if RA2 else []),
                widths=[3.4 * cm, 5.4 * cm, 2.4 * cm, 2.2 * cm, 3.4 * cm], hl_rows=(3,)),
          Spacer(1, 4),
          p(f"Board at the last snapshot: #1 {S_NOW[0]:.5f}, #3 {S_NOW[2]:.5f}, #10 {S_NOW[9]:.5f}, #20 {S_NOW[19]:.5f}, #50 {S_NOW[49]:.5f}; {teams_now} teams. "
            "The two submissions differ by 0.00002 on the public board in the opposite order of their CV: that is the public 20% noise (about ±0.0001), not a real difference."),
          img(LBD / "rank_over_time.png", 16.5), img(LBD / "submissions_scores.png", 16.5)]

story += [PageBreak(), p("8. Why it worked, and what could still go wrong", H1)] + bullets([
              "<b>New information, not new tuning.</b> Models 3-6 added copies of information already in the stack (more GBDTs, 10-fold copies, a smarter stacker): each worth 0.00001. 7A added members of a new model family (foundation models), worth +0.0001.",
              f"<b>Regularisation matters with many correlated members:</b> C={BEST_C} beats C=1 by {CV_LR - R['lr_C1.0']['cv']:+.6f}.",
              "<b>Leak checks held:</b> all members are out-of-fold; pseudo-label members (which leaked in Model 5) were excluded; the stack score is nested; LB - CV = " + f"{LB_LR - CV_LR:+.5f}" + ", the same gap as every earlier model, so the gain is not a leak.",
              "<b>Risk: the public board is only ~20% of the test rows.</b> Many teams now share the same recipe; the private 80% will reshuffle the 0.96178-0.96184 crowd. Our stack's nested CV (0.96217-0.96218) equals the best public stacks, so we should stay near the top, but #3 is not guaranteed on private.",
              "<b>Risk: the board keeps moving.</b> Yesterday a +49-team night cost us 35 places. Today's lead over #20 is only 0.00004."]) + [
          p("9. Next steps", H1)] + bullets([
              "Original-row neighbours are now tested and rejected (7A2: no gain). Do not spend more GPU time on copies of the original-data signal; the teacher model already carries it.",
              "Watch for new public OOF libraries (especially TFM members); each new family has been worth more than any of our own tuning.",
              "Final selection (2 submissions) by nested CV: the 7A blend and the 7A pure LR (or their v2) are the candidates."]) + [
          p("Appendix: files", H1),
          p("final_models/model_7/: IMPLEMENTATION_PLAN.md, stage_a (build_notebook.py, outputs: results_m7a.json, members_m7a.csv, submission_best.csv, submission_lr.csv, stack OOF/test), "
            "stage_b (original-row neighbour members), make_report.py. Kernels: mitanshkanani/s6e10-final-model-7a-wholeboard, -7b-ogneighbours.")]

doc = SimpleDocTemplate(str(HERE / "Final_Model_7_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Final Model 7 report", author="Mitansh kanani")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF written")
