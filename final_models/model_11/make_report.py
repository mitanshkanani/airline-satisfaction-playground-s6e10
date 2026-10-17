"""Builds Final_Model_11_Report.pdf. Run: python make_report.py <public LB of the Model 11 submission>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTD = HERE / "outputs"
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



LB = float(sys.argv[1]) if len(sys.argv) > 1 else float("nan")
R = json.load(open(OUTD / "results_m11.json"))
res, loso = R["results"], R["loso"]
MEM = pd.read_csv(OUTD / "members_m11.csv")

# fig 1: C grid
Cs = [k for k in res if k.startswith("lr_C")]
fig, ax = plt.subplots(figsize=(7, 3.2))
xs = [float(k[4:]) for k in Cs]; ys = [res[k]["cv"] for k in Cs]
ax.plot(xs, ys, "o-", color=C1); ax.set_xscale("log"); ax.set_xlabel("LR regularisation C"); ax.set_ylabel("nested CV AUC")
ax.axhline(0.962182, color=C2, ls="--", lw=1); ax.text(xs[0], 0.962185, "Model 8B best (0.962182)", color=C2, fontsize=8)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.5f")); ax.set_title("C grid: one spike at C=0.1", fontsize=10)
f1 = save(fig, "m11_cgrid.png")

# fig 2: LOSO
ls = sorted(loso.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh([k for k, _ in ls], [v * 1e4 for _, v in ls], color=[C3 if k in ("goodpjw extra", "golem library", "kagankoral ablation", "koumeimaki", "dmitriy allcat") else C1 for k, _ in ls])
ax.set_xlabel("CV change when the source is removed (x1e-4); green = new public libraries"); ax.invert_yaxis()
f2 = save(fig, "m11_loso.png")

# fig 3: CV vs LB history
hist = [("Model 7A LR", 0.962174, 0.96182), ("Model 8B", 0.962182, 0.96179), ("Model 9", 0.962165, 0.96179), ("Model 11", res["choice"]["best_cv"], LB)]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(range(4), [h[1] - h[2] for h in hist], color=[MUTED, MUTED, MUTED, C2]); ax.set_xticks(range(4)); ax.set_xticklabels([h[0] for h in hist])
ax.set_ylabel("CV minus public LB"); ax.set_title("Model 11's gap is larger: its CV was optimistic", fontsize=10)
f3 = save(fig, "m11_gap.png")

doc = SimpleDocTemplate(str(HERE / "Final_Model_11_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
S = [p("Final Model 11 - Mega stack with the new public libraries", H1),
     p(f"<b>Result:</b> nested CV {res['choice']['best_cv']:.6f} (LR C=0.1 + 0.1 XGB-ctx), public LB <b>{LB:.5f}</b> - our new best "
       f"(previous 0.96182). Team rank #166 of 2106 on 2026-10-17 (was #301). Top 3 needs 0.96234; #1 is 0.96284."),
     p("Why this model", H1),
     p("We paused for 9 days (no GPU quota). During that time about 70 new public out-of-fold members on the shared "
       "StratifiedKFold(5, seed 42) split were released, and the board moved: 79 teams now sit at exactly 0.96190 by copying public stacks. "
       "Model 11 re-runs our whole-board logistic-regression stack with every new library added. No new model was trained, so it costs only ~20 GPU minutes."),
     p("What was added", H1),
     table([["Source", "Members kept", "What it is"],
            ["goodpjw2008 extra members", "18", "CatBoost CTR, GLM-margin XGB, RealMLP/TabM with aux-task features, TabPFN ne4, their own 245-member stack"],
            ["kagankoral ablation", "17", "CatBoost/LGB/XGB/RealMLP on raw / encoded views, 5 and 10 fold"],
            ["golem library (dariushafshar)", "7", "TabPFN-3.5 + aux-ev GBDT/RealMLP, 10-fold members (14 others were duplicates)"],
            ["koumeimaki", "7", "full-context TabPFN, TabICL c250k, TabM, RealMLP, GBDTs"],
            ["dmitriykolmikov", "1", "all-categorical CatBoost"]], widths=[4.5 * cm, 2.3 * cm, 10.5 * cm]),
     p(f"Lost: goodpjw2008's route-categories kernel and denpugovkin's kernel were deleted by their authors, and najiama's blends were removed. "
       f"After de-duplication (45 near-copies) the stack has {R['n_members']} members."),
     p("Results", H1), Image(str(f1), width=16 * cm, height=7.3 * cm),
     p("The C grid is flat around 0.96220 except for one jump at C=0.1 (0.962333). A single spike on one meta split is a warning sign: "
       "the leave-one-source-out runs (same C) all land at 0.96213-0.96231, i.e. removing <i>any</i> source drops CV by ~0.00015, which is not "
       "plausible for 20 independent sources. The real gain of the new libraries is closer to +0.00003 (C=0.001: 0.962207 vs 8B 0.962173)."),
     Image(str(f2), width=16 * cm, height=11.4 * cm), PageBreak(),
     p("What went right and what went wrong", H1),
     Image(str(f3), width=16 * cm, height=7.3 * cm),
     *bullets([f"Right: the new libraries moved the public score from 0.96182 to {LB:.5f} (+0.00005) and rank #301 -> #166.",
               "Wrong: the C=0.1 pick was luck of one meta split, so CV over-promised (LB-CV -0.00047 instead of the usual -0.00035).",
               "The stack is saturated: the strongest member is goodpjw's own 245-member stack (AUC 0.962224 alone) and the LR gives it a large "
               "negative weight, a sign of collinear stack-of-stack members.",
               "Top-3 teams (0.9623-0.9628) are 0.0005-0.001 ahead; nothing in public discussions explains that gap."]),
     p("Next (Model 12)", H1),
     p("Re-stack the same 272 members robustly: choose C on 3 different meta splits, drop stack-of-stack members, greedy source selection "
       "judged on held-out splits, add our 10A TabPFN route-local member, and submit several near-equal variants."),
     ]
doc.build(S)
print("PDF written")
