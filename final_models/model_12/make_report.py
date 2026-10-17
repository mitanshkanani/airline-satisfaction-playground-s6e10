"""Builds Final_Model_12_Report.pdf. Run: python make_report.py <public LB of the Model 9 submission>"""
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



R = json.load(open(OUTD / "results_m12.json"))
rows = [(k, v) for k, v in R.items() if isinstance(v, dict) and "mean" in v]
fig, ax = plt.subplots(figsize=(7, 4.6))
rows.sort(key=lambda kv: kv[1]["mean"])
ax.barh([k for k, _ in rows], [(v["mean"] - 0.96217) * 1e5 for _, v in rows], color=[C2 if "greedy" in k else C1 for k, _ in rows])
ax.set_xlabel("mean nested CV over 3 meta splits, minus 0.96217 (x1e-5)")
f1 = save(fig, "m12_variants.png")
subs = [("Model 11 (C=0.1 + XGB)", 0.962337, 0.96187), ("Model 12 greedy C=0.003", 0.962225, 0.96182), ("Model 12 rank-avg top3", 0.962231, 0.96185)]
doc = SimpleDocTemplate(str(HERE / "Final_Model_12_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
S = [p("Final Model 12 - Robust re-stack of the Model 11 members", H1),
     p("<b>Result:</b> two submissions, public LB 0.96182 (greedy) and 0.96185 (rank-average). Both are <b>below Model 11's 0.96187</b>; "
       "best public score unchanged."),
     p("Why", H1),
     p("Model 11 chose C=0.1 from one meta split (CV 0.962337), but its public gap was larger than usual. Model 12 re-scores every choice on "
       "3 meta-fold splits (seeds 7, 11, 23), tries dropping the stack-of-stack members, and runs greedy source selection picked on seed 7 and "
       "judged on seeds 11/23. Inputs: Model 11's saved 272-member logit matrix, so no reloading and only 45 GPU minutes."),
     Image(str(f1), width=16 * cm, height=10.5 * cm),
     p("Findings", H1),
     *bullets(["Confirmed: Model 11's C=0.1 score was a fluke. On 3 splits C=0.1 gives 0.962190, not 0.962337. Honest level of the 272-member stack: ~0.96221.",
               "Greedy selection kept 10 of 20 sources (cdeotte124, abdullah, cdeotte TFM, goodpjw extra, kagankoral ablation, koumeimaki, hermengardo, amanatar, kagankoral, sachith7): 0.962225, the best honest CV, +0.00005 over Model 8B.",
               "Dropping the two stack-of-stack members helps slightly (+0.00001)."]),
     table([["Submission", "CV", "Public LB"]] + [[a, f"{b:.6f}", f"{c:.5f}"] for a, b, c in subs], widths=[7 * cm, 4 * cm, 4 * cm]),
     p("What went wrong", H1),
     p("Nothing broke. The honest CV gains are 0.00001-0.00005, below public-board noise (sd ~0.00008), so the public order is luck: "
       "Model 11's public 0.96187 does not mean it is better on the private 80%. For the final 2 picks, the greedy (CV 0.962225) and the "
       "rank-average (0.962231) are the safer choices by honest CV. Reaching top 3 (0.96234) needs new information, not another stacker."),
     ]
doc.build(S); print("PDF written")
